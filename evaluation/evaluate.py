#!/usr/bin/env python
# evaluation/evaluate.py

import os
import yaml
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from datasets.tumor_dataset_masked import TumorRegistrationDataset
from models.iirpnet import IIRPNet
from models.iirpnet_masked import IIRPNetMasked
from utils.warp import warp3d, compute_raw_jacobian
from evaluation.metrics import (
    dice_score, precision_score, hausdorff95,
    stsr_metric, jacobian_stats
)


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def find_latest_ckpt(path, pattern="stage"):
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")
    files = sorted(
        [os.path.join(path, f) for f in os.listdir(path)
         if pattern in f and f.endswith(".pth")]
    )
    if not files:
        raise FileNotFoundError(f"No checkpoint matching '{pattern}' in {path}")
    return files[-1]


def safe_load_state(model, state_dict):
    model_dict = model.state_dict()
    filtered = {k: v for k, v in state_dict.items()
                if k in model_dict and model_dict[k].shape == v.shape}
    skipped = [k for k in state_dict.keys() if k not in filtered]
    print(f"⚠️  Skipped incompatible params: {len(skipped)} layers")
    model_dict.update(filtered)
    model.load_state_dict(model_dict, strict=False)
    return model


def main():
    cfg = load_config()
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}\n")

    dataset = TumorRegistrationDataset(
        root=cfg["data"]["brain_dir"],
        modalities=('mr', 'ct'),
        target_size=tuple(cfg["data"]["target_size"]),
        load_mask=True
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True
    )

    # Stage 1
    ckpt1 = find_latest_ckpt(cfg["stage1"]["ckpt_dir"], "stage1_ep")
    net1 = IIRPNet(
        in_channels=2,
        base_ch=cfg["stage1"]["base_ch"],
        max_disp=cfg["stage1"]["max_disp"]
    ).to(device)
    sd1 = torch.load(ckpt1, map_location=device)
    net1.load_state_dict(sd1.get("model", sd1), strict=False)
    net1.eval()
    print(f"✅ Loaded Stage1 checkpoint: {ckpt1}")

    # Stage 2
    ckpt2 = find_latest_ckpt(cfg["stage2"]["ckpt_dir"], "stage2_ep")
    net2 = IIRPNetMasked().to(device)
    sd2 = torch.load(ckpt2, map_location=device)
    net2 = safe_load_state(net2, sd2.get("model", sd2))
    net2.eval()
    print(f"✅ Loaded Stage2 checkpoint: {ckpt2}\n")

    metrics = {k: [] for k in
               ["dice", "prec", "hd95", "stsr", "jac_mean", "jac_std", "jac_neg%"]}

    pbar = tqdm(loader, desc="Evaluating", unit="batch")
    with torch.no_grad():
        for batch in pbar:
            if len(batch) == 5:
                mov, fix, mov_mask, fix_mask, subj = batch
            elif len(batch) == 4:
                mov, fix, mov_mask, subj = batch
                fix_mask = mov_mask
            elif len(batch) == 3:
                mov, fix, mov_mask = batch
                fix_mask = mov_mask
                subj = ["unknown"] * mov.shape[0]
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            mov, fix, mov_mask, fix_mask = [x.to(device) for x in (mov, fix, mov_mask, fix_mask)]

            flow_stage1 = net1(mov, fix)
            flow_stage2 = net2(mov, fix, mov_mask, flow_stage1)

            warped_mask = warp3d(mov_mask, flow_stage2, mode="nearest") > 0.5
            jac_det = compute_raw_jacobian(flow_stage2).cpu().numpy()

            for i in range(warped_mask.shape[0]):
                pred = warped_mask[i, 0].cpu().numpy().astype(np.uint8)
                gt = fix_mask[i, 0].cpu().numpy().astype(np.uint8)
                jv = jac_det[i]
                metrics["dice"].append(dice_score(pred, gt))
                metrics["prec"].append(precision_score(pred, gt))
                metrics["hd95"].append(hausdorff95(pred, gt))
                metrics["stsr"].append(stsr_metric(jv, gt))
                meanJ, stdJ, negJ = jacobian_stats(jv)
                metrics["jac_mean"].append(meanJ)
                metrics["jac_std"].append(stdJ)
                metrics["jac_neg%"].append(negJ)

            pbar.set_postfix({
                "Dice": f"{np.nanmean(metrics['dice']):.3f}",
                "Prec": f"{np.nanmean(metrics['prec']):.3f}"
            })

    dice_m, prec_m, hd95_m, stsr_m = map(np.nanmean,
        (metrics["dice"], metrics["prec"], metrics["hd95"], metrics["stsr"]))
    jmean_m, jstd_m, jneg_m = map(np.nanmean,
        (metrics["jac_mean"], metrics["jac_std"], metrics["jac_neg%"]))

    print(
        f"\n✅ EVAL → Dice={dice_m:.4f}  Prec={prec_m:.4f}  "
        f"HD95={hd95_m:.2f}  STSR={stsr_m:.4f}  "
        f"JacMean={jmean_m:.4f}  JacStd={jstd_m:.4f}  JacNeg%={jneg_m:.2f}%"
    )

    out_path = os.path.join(cfg["stage2"]["ckpt_dir"], "eval_summary.txt")
    with open(out_path, "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {np.nanmean(v):.6f}\n")
    print(f"Metrics saved → {out_path}")


if __name__ == "__main__":
    main()
