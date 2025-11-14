# training/debug_inspect_stage2.py
import torch, glob, os
from torch.utils.data import DataLoader
from models.iirpnet_masked import IIRPNetMasked
from datasets.tumor_dataset_masked import TumorRegistrationDataset
from utils.warp import warp3d, compute_raw_jacobian
from losses.ncc_loss import NCCLoss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ds = TumorRegistrationDataset('./brain_Dataset_matched', load_mask=True, modalities=['ct','mr'], target_size=[96,96,96])
dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
model = IIRPNetMasked().to(device)
ckpt_list = sorted(glob.glob('checkpoints/stage1/stage1_ep*.pth'))
if not ckpt_list:
    raise SystemExit("no stage1 ckpt")
ck = torch.load(ckpt_list[-1], map_location='cpu')
pre = ck.get('model', ck)
sd = model.state_dict()
sd.update({k:v for k,v in pre.items() if k in sd and sd[k].shape==v.shape})
model.load_state_dict(sd)
model.eval()

batch = next(iter(dl))
mov, fix, mask, subj = batch
mov = mov.to(device); fix = fix.to(device); mask = mask.to(device)
with torch.no_grad():
    flow = model(mov, fix, mask)            # (B,3,D,H,W)
    warped = warp3d(mov, flow)              # (B,C,D,H,W)
    warped_mask_nearest = warp3d(mask, flow, mode='nearest')
    warped_mask_bilinear = warp3d(mask, flow, mode='bilinear')
    # compute dice metric (assumes dice_loss returns loss, metric)
    from losses.dice_loss import dice_loss
    dc_loss, dc_metric_nn = dice_loss(warped_mask_nearest, mask)
    dc_loss_bi, dc_metric_bi = dice_loss(warped_mask_bilinear, mask)
    # flow stats
    fm = flow.abs().mean().item()
    fmax = flow.abs().max().item()
    fstd = flow.view(flow.shape[0], -1).std(dim=1).mean().item()
    # jacobian
    try:
        J = compute_raw_jacobian(flow)   # (B,D,H,W)
        pct_neg = float((J < 0).float().mean().item())*100
    except Exception as e:
        J = None
        pct_neg = None

print("Subject ids:", subj)
print("mov/fix/mask shapes:", mov.shape, fix.shape, mask.shape)
print("flow stats: mean_abs=", fm, " max_abs=", fmax, " std=", fstd)
print("Dice (nearest) metric:", float(dc_metric_nn), " Dice (bilinear):", float(dc_metric_bi))
print("Dice loss (nearest):", float(dc_loss), " Dice loss (bilinear):", float(dc_loss_bi))
print("Pct negative jacobian:", pct_neg)
print("unique values in warped_mask_nearest:", torch.unique(warped_mask_nearest).cpu().numpy())
print("unique values in warped_mask_bilinear (sample slice):", warped_mask_bilinear[0,0,warped_mask_bilinear.shape[2]//2].unique().cpu().numpy())
# save small npy for visual check
import numpy as np
np.save(f"debug_one_batch.npz", {
    'mov': mov.cpu().numpy(),
    'fix': fix.cpu().numpy(),
    'mask': mask.cpu().numpy(),
    'warped': warped.cpu().numpy(),
    'warped_mask_nn': warped_mask_nearest.cpu().numpy(),
})
print("Saved debug_one_batch.npz")
