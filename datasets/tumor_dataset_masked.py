import os
import torch
import nibabel as nib
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset


class TumorRegistrationDataset(Dataset):
    """Tumor-preserving MR→CT registration dataset."""

    def __init__(self, root, load_mask=True, modalities=('mr', 'ct'),
                 target_size=(96, 96, 96)):
        self.root = root
        self.load_mask = load_mask
        self.modalities = modalities
        self.target_size = tuple(target_size)

        self.subjects = sorted([
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
        ])
        if not self.subjects:
            raise RuntimeError(f"No subjects found in {root}")

    def __len__(self):
        return len(self.subjects)

    def normalize_ct(self, vol):
        vol = np.clip(vol, -100, 400)
        low, high = np.percentile(vol, (1, 99))
        vol = np.clip(vol, low, high)
        vol = (vol - low) / (high - low + 1e-8)
        return vol

    def normalize_mr(self, vol):
        vol = (vol - np.mean(vol)) / (np.std(vol) + 1e-8)
        low, high = np.percentile(vol, (1, 99))
        vol = np.clip(vol, low, high)
        vol = (vol - low) / (high - low + 1e-8)
        return vol

    def __getitem__(self, idx):
        subj = self.subjects[idx]
        subj_dir = os.path.join(self.root, subj)

        mov_np = nib.load(os.path.join(subj_dir, f"{self.modalities[0]}.nii.gz")).get_fdata().astype(np.float32)
        fix_np = nib.load(os.path.join(subj_dir, f"{self.modalities[1]}.nii.gz")).get_fdata().astype(np.float32)

        if self.load_mask:
            mov_mask_np = nib.load(os.path.join(subj_dir, "mask.nii.gz")).get_fdata().astype(np.float32)
            fix_mask_np = mov_mask_np.copy()
        else:
            mov_mask_np = np.zeros_like(mov_np)
            fix_mask_np = np.zeros_like(fix_np)

        mov_np = self.normalize_mr(mov_np)
        fix_np = self.normalize_ct(fix_np)

        mov = torch.from_numpy(mov_np)[None]
        fix = torch.from_numpy(fix_np)[None]
        mov_mask = torch.from_numpy(mov_mask_np)[None]
        fix_mask = torch.from_numpy(fix_mask_np)[None]

        mov = F.interpolate(mov.unsqueeze(0), size=self.target_size,
                            mode='trilinear', align_corners=False).squeeze(0)
        fix = F.interpolate(fix.unsqueeze(0), size=self.target_size,
                            mode='trilinear', align_corners=False).squeeze(0)
        mov_mask = F.interpolate(mov_mask.unsqueeze(0), size=self.target_size,
                                 mode='nearest').squeeze(0)
        fix_mask = F.interpolate(fix_mask.unsqueeze(0), size=self.target_size,
                                 mode='nearest').squeeze(0)

        return mov, fix, mov_mask, fix_mask, subj
