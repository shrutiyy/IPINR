import os
import yaml
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.tumor_dataset import TumorRegistrationDataset
from models.iirpnet import IIRPNet
from losses.ncc_loss import NCCLoss
from losses.smooth_loss import gradient_loss_L2
from utils.warp import warp3d


def main():
    # -------------------------------
    # Load config
    # -------------------------------
    cfg = yaml.safe_load(open("config.yaml", "r"))
    d = cfg["data"]
    s1 = cfg["stage1"]
    t = cfg["training"]

    device = torch.device(t["device"])
    os.makedirs(s1["ckpt_dir"], exist_ok=True)

    # -------------------------------
    # Dataset & Loader
    # -------------------------------
    ds = TumorRegistrationDataset(
        d["brain_dir"],
        modalities=tuple(d["modalities"]),
        target_size=tuple(d["target_size"])
    )
    dl = DataLoader(
        ds,
        batch_size=int(t["batch_size"]),
        shuffle=True,
        num_workers=int(t["num_workers"]),
        drop_last=True
    )
    print(f"✅ Loaded {len(ds)} subjects")

    # -------------------------------
    # Model / Loss / Optimizer / Scheduler
    # -------------------------------
    model = IIRPNet(
        in_channels=2,
        base_ch=int(s1.get("base_ch", 32)),
        max_disp=float(s1.get("max_disp", 1.0))
    ).to(device)

    ncc_module = NCCLoss(win=int(s1.get("ncc_win", 9))).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=float(s1.get("lr", 1e-4)),   # use config LR or fallback to 1e-4
        weight_decay=float(s1.get("weight_decay", 1e-5))
    )
    grad_clip_value = 5.0   # set to None to disable

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=int(s1["epochs"]),
        eta_min=float(s1.get("min_lr", 1e-6))
    )

    # -------------------------------
    # Training Loop
    # -------------------------------
    for ep in range(1, int(s1["epochs"]) + 1):
        model.train()
        sum_cc, sum_sm = 0.0, 0.0

        # Smoothness decay control — slower, with min floor
        λ0 = float(s1["lambda_smooth"])
        λ_smo = max(λ0 * (0.98 ** ep), λ0 * 0.2)

        pbar = tqdm(dl, desc=f"Stage1 Ep {ep}/{s1['epochs']}")
        for mov, fix, _ in pbar:
            mov, fix = mov.to(device), fix.to(device)

            flow = model(mov, fix)
            warped = warp3d(mov, flow)

            # ncc_module returns (ncc_loss, ncc_mean)
            ncc_loss, ncc_mean = ncc_module(warped, fix)
            smo = gradient_loss_L2(flow)
            loss = ncc_loss + λ_smo * smo

            optimizer.zero_grad()
            loss.backward()

            # gradient clipping (optional)
            if grad_clip_value:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_value)

            optimizer.step()

            # accumulate per-batch diagnostics (use loss items)
            sum_cc += ncc_loss.item()
            sum_sm += smo.item()

        # -------------------------------
        # Diagnostics (per epoch)
        # -------------------------------
        with torch.no_grad():
            grads = [p.grad.abs().mean().item() for p in model.parameters() if p.grad is not None]
            if grads:
                print(
                    f"[GradStats] epoch={ep} "
                    f"mean_grad={sum(grads)/len(grads):.2e}, "
                    f"max_grad={max(grads):.2e}, "
                    f"min_grad={min(grads):.2e}"
                )
            else:
                print(f"[GradStats] epoch={ep} ⚠️ No gradients computed!")

        scheduler.step()
        N = len(dl)
        print(f"Epoch {ep}/{s1['epochs']}  mean_ncc_loss={sum_cc/N:.6f}  avg_smooth={sum_sm/N:.6f}")

        # Average parameter update magnitude (sanity)
        with torch.no_grad():
            total_update, param_count = 0.0, 0
            for p in model.parameters():
                if p.grad is not None:
                    total_update += p.grad.abs().mean().item()
                    param_count += 1
            if param_count > 0:
                avg_update = total_update / param_count
                print(f"[UpdateMag] epoch={ep} avg_grad_update={avg_update:.2e}")
            else:
                print(f"[UpdateMag] epoch={ep} ⚠️ No gradients found!")

        # -------------------------------
        # Save checkpoint
        # -------------------------------
        torch.save(
            model.state_dict(),
            os.path.join(s1["ckpt_dir"], f"stage1_ep{ep:03d}.pth")
        )


if __name__ == "__main__":
    main()
