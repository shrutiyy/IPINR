#!/usr/bin/env python
# training/stage2_train.py
"""
Stage-2 tumor-preserving fine-tuning (MR → CT)
Now includes:
 - Explicit Neo-Hookean (NH) loss
 - Multi-scale sparse PINN sampling
 - Clear NCC formulation (1 - NCC for loss)
 - Smarter regularization weighting
"""

import os
import glob
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.iirpnet_masked import IIRPNetMasked
from datasets.tumor_dataset_masked import TumorRegistrationDataset
from losses.ncc_loss import NCCLoss
from losses.smooth_loss import gradient_loss_L2
from losses.dice_loss import dice_loss
from losses.vp_loss import vp_loss
from losses.neo_hookean_loss import neo_hookean_energy
from losses.sparse_sampling import sparse_mask_sampling
from utils.warp import warp3d

# -------------------- PHASE DEFINITIONS -------------------- #
PHASES = [
    {
        "name": "warmup",
        "epochs": 5,
        "lr": 6e-5,
        "freeze_except": ["enc2", "dec2", "flow"],
        "W_NCC": 4.0,
        "W_SMOOTH": 0.002,
        "W_VP": 0.0,
        "W_NH": 0.0,
        "W_PINN": 0.0,
        "W_DC": 1.0,
        "ramp_epochs": 1,
    },
    {
        "name": "main",
        "epochs": 60,
        "lr": 3e-5,
        "freeze_except": ["enc1", "enc2", "dec1", "dec2", "dec3", "flow"],
        "W_NCC": 4.0,
        "W_SMOOTH": 0.002,
        "W_VP": 2.0,
        "W_NH": 1.0,
        "W_PINN": 1.0,
        "W_DC": 0.5,
        "ramp_epochs": 15,
    },
]


# -------------------- UTILITY FUNCS -------------------- #
def compute_jacobian_determinant(flow):
    if flow.ndim != 5 or flow.shape[1] != 3:
        raise ValueError("flow must be (B,3,D,H,W)")
    dz = (flow[:, :, 2:, :, :] - flow[:, :, :-2, :, :]) / 2
    dy = (flow[:, :, :, 2:, :] - flow[:, :, :, :-2, :]) / 2
    dx = (flow[:, :, :, :, 2:] - flow[:, :, :, :, :-2]) / 2
    dz = torch.nn.functional.pad(dz, (0, 0, 0, 0, 1, 1))
    dy = torch.nn.functional.pad(dy, (0, 0, 1, 1, 0, 0))
    dx = torch.nn.functional.pad(dx, (1, 1, 0, 0, 0, 0))
    J11, J12, J13 = dx[:, 0], dy[:, 0], dz[:, 0]
    J21, J22, J23 = dx[:, 1], dy[:, 1], dz[:, 1]
    J31, J32, J33 = dx[:, 2], dy[:, 2], dz[:, 2]
    return (
        (1 + J11) * ((1 + J22) * (1 + J33) - J23 * J32)
        - J12 * (J21 * (1 + J33) - J23 * J31)
        + J13 * (J21 * J32 - (1 + J22) * J31)
    )


def sample_energy_at_idxs(energy, idxs):
    """Extract mean energy over mask or coordinates."""
    if energy.ndim == 5 and energy.shape[1] == 1:
        energy = energy.squeeze(1)
    B, D, H, W = energy.shape
    device = energy.device

    # boolean mask
    if isinstance(idxs, torch.Tensor) and idxs.shape == energy.shape:
        mask = idxs.float().to(device)
        sums = (energy * mask).view(B, -1).sum(dim=1)
        counts = mask.view(B, -1).sum(dim=1).clamp(min=1.0)
        per_batch = sums / counts
        return per_batch, per_batch.mean()

    # coords B x N x 3
    if isinstance(idxs, torch.Tensor) and idxs.ndim == 3 and idxs.shape[-1] == 3:
        coords = idxs.long().to(device)
        per_batch_list = []
        for b in range(B):
            c = coords[b]
            if c.numel() == 0:
                per_batch_list.append(torch.tensor(0.0, device=device))
                continue
            z = c[:, 0].clamp(0, D - 1)
            y = c[:, 1].clamp(0, H - 1)
            x = c[:, 2].clamp(0, W - 1)
            vals = energy[b, z, y, x]
            per_batch_list.append(vals.mean())
        per_batch = torch.stack(per_batch_list, dim=0)
        return per_batch, per_batch.mean()

    per_batch = energy.view(B, -1).mean(dim=1)
    return per_batch, per_batch.mean()


def find_latest_stage1_ckpt(search_dir="checkpoints/stage1"):
    pths = sorted(glob.glob(os.path.join(search_dir, "stage1_ep*.pth")))
    return pths[-1] if pths else None


# -------------------- TRAINING -------------------- #
def main():
    root = "./brain_Dataset_matched"
    bs, nw = 2, 4
    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = TumorRegistrationDataset(
        root, load_mask=True,
        modalities=["mr", "ct"],  # MR → CT
        target_size=[96, 96, 96]
    )
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True)

    model = IIRPNetMasked(in_channels=3).to(device)

    # Load partial Stage1 weights
    ckpt_path = find_latest_stage1_ckpt()
    if not ckpt_path:
        raise FileNotFoundError("No Stage1 checkpoint found under checkpoints/stage1/")
    print("✅ Loading Stage1 checkpoint:", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    pre = ckpt.get("model", ckpt)
    sd = model.state_dict()
    compatible = {k: v for k, v in pre.items() if k in sd and sd[k].shape == v.shape}
    sd.update(compatible)
    model.load_state_dict(sd, strict=False)

    ncc_fn = NCCLoss(win=9)
    weight_decay = 1e-6
    global_epoch = 0

    for phase in PHASES:
        pname = phase["name"]
        epochs = int(phase["epochs"])
        lr = float(phase["lr"])
        print(f"\n=== {pname.upper()} — epochs={epochs} lr={lr} ===")

        # Unfreeze selected layers
        for name, p in model.named_parameters():
            p.requires_grad = False
        for name, p in model.named_parameters():
            if any(name.startswith(k) or f".{k}" in name for k in phase.get("freeze_except", [])):
                p.requires_grad = True

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5, verbose=True)

        for e in range(1, epochs + 1):
            global_epoch += 1
            model.train()
            stats = {'ncc': 0., 'sm': 0., 'vp': 0., 'nh': 0., 'pn': 0., 'dc': 0.}
            cnt = 0

            epoch_frac = min(1.0, float(e) / float(phase.get("ramp_epochs", max(1, epochs))))
            vp_scale = 0.01 + 0.99 * epoch_frac
            pinn_scale = epoch_frac

            for bidx, batch in enumerate(loader, 1):
                if len(batch) == 5:
                    mov, fix, mask, fix_mask, subj = batch
                elif len(batch) == 4:
                    mov, fix, mask, subj = batch
                    fix_mask = mask
                else:
                    mov, fix, mask = batch
                    fix_mask = mask
                    subj = None

                mov, fix, mask = mov.to(device), fix.to(device), mask.to(device)

                opt.zero_grad()
                flow = model(mov, fix, mask)
                warped = warp3d(mov, flow)
                warped_mask_nearest = warp3d(mask, flow, mode='nearest')

                # === LOSSES ===
                ncc_loss, ncc_mean = ncc_fn(warped, fix)
                # ncc_loss = 1.0 - ncc_mean  # explicit formulation
                sm_v = gradient_loss_L2(flow, mask)
                vp_v = vp_loss(flow, mask)

                dc_l, dc_v = dice_loss(warped_mask_nearest, mask)

                # Neo-Hookean energy
                nh_energy = neo_hookean_energy(flow)
                nh_mean = nh_energy.mean()

                # Multi-scale sparse PINN sampling
                pinn_levels = [flow, torch.nn.functional.avg_pool3d(flow, 2),
                               torch.nn.functional.avg_pool3d(flow, 4)]
                pinn_loss_total = 0.0
                for fl in pinn_levels:
                    try:
                        idx = sparse_mask_sampling(fl, mask, num_points=2048)
                    except Exception:
                        idx = (mask.detach().squeeze(1) > 0.5).to(device)
                    energy_scaled = neo_hookean_energy(fl)
                    per_batch_vals, _ = sample_energy_at_idxs(energy_scaled, idx)
                    pinn_loss_total += per_batch_vals.abs().mean()
                pinn_loss_total /= len(pinn_levels)

                total = (
                    phase["W_NCC"] * ncc_loss +
                    phase["W_SMOOTH"] * sm_v +
                    phase["W_VP"] * (vp_scale * vp_v) +
                    phase["W_NH"] * nh_mean +
                    phase["W_PINN"] * (pinn_scale * pinn_loss_total) +
                    phase["W_DC"] * dc_l
                )

                if torch.isnan(total) or torch.isinf(total):
                    tqdm.write(f"⚠️ Skipped NaN/Inf batch")
                    continue

                total.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                opt.step()

                stats['ncc'] += ncc_mean.item()
                stats['sm'] += sm_v.item()
                stats['vp'] += vp_v.item()
                stats['nh'] += nh_mean.item()
                stats['pn'] += pinn_loss_total.item()
                stats['dc'] += dc_v.item()
                cnt += 1

                if bidx <= 3:
                    with torch.no_grad():
                        mean_flow = float(flow.abs().mean().item())
                        Jdet = compute_jacobian_determinant(flow)
                        pct_negJ = float((Jdet <= 0).float().mean().item() * 100)
                    tqdm.write(
                        f"DBG {pname} ep={e}/{epochs} b={bidx} "
                        f"flow={mean_flow:.4f} negJ={pct_negJ:.2f}% "
                        f"ncc={ncc_mean.item():.3f} dice={dc_v.item():.3f} "
                        f"nh={nh_mean.item():.4f} sm={sm_v.item():.3e}"
                    )

            if cnt > 0:
                avg_ncc = stats['ncc'] / cnt
                sched.step(1.0 - avg_ncc)
                tqdm.write(
                    f"[{pname}] Ep {e}/{epochs} gEp={global_epoch} — "
                    f"ncc={avg_ncc:.3f} sm={stats['sm']/cnt:.3e} "
                    f"vp={stats['vp']/cnt:.3f} nh={stats['nh']/cnt:.4f} "
                    f"pn={stats['pn']/cnt:.3f} dc={stats['dc']/cnt:.3f}"
                )

            torch.save({
                'epoch': global_epoch,
                'model': model.state_dict(),
                'opt': opt.state_dict(),
            }, os.path.join(ckpt_dir, f"stage2_ep{global_epoch:03d}.pth"))

    print("✅ Stage 2 retraining finished.")


if __name__ == "__main__":
    main()
