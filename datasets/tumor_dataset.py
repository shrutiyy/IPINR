import os
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

class TumorRegistrationDataset(Dataset):
    def __init__(self, root, modalities=('ct','mr'), target_size=(96,96,96)):
        self.root = root
        self.modalities = modalities
        self.target_size = target_size
        self.subjs = sorted(
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
        )
        if not self.subjs:
            raise RuntimeError(f"No valid subjects found in {root}")

    def __len__(self):
        return len(self.subjs)

    def __getitem__(self, idx):
        subj = self.subjs[idx]
        folder = os.path.join(self.root, subj)

        mov = self._load_nifti(
            os.path.join(folder, f"{self.modalities[0]}.nii.gz"))
        fix = self._load_nifti(
            os.path.join(folder, f"{self.modalities[1]}.nii.gz"))

        return mov, fix, subj

    def _load_nifti(self, path):
        arr = nib.load(path).get_fdata().astype(np.float32)
        # zero‑mean, unit‑variance
        arr = (arr - arr.mean()) / (arr.std() + 1e-8)
        t = torch.from_numpy(arr[None])  # (1, D, H, W)
        return self._center_crop_or_pad(t)

    def _center_crop_or_pad(self, t):
        _, D, H, W = t.shape
        TD, TH, TW = self.target_size

        pd = max(TD - D, 0); ph = max(TH - H, 0); pw = max(TW - W, 0)
        t = F.pad(t, [
            pw//2, pw-pw//2,
            ph//2, ph-ph//2,
            pd//2, pd-pd//2
        ])
        _, Dn, Hn, Wn = t.shape
        sd = (Dn - TD)//2; sh = (Hn - TH)//2; sw = (Wn - TW)//2

        return t[:, sd:sd+TD, sh:sh+TH, sw:sw+TW]

class TumorRegistrationWithMaskDataset(TumorRegistrationDataset):
    def __getitem__(self, idx):
        subj = self.subjs[idx]
        folder = os.path.join(self.root, subj)

        mov = self._load_nifti(os.path.join(folder, f"{self.modalities[0]}.nii.gz"))
        fix = self._load_nifti(os.path.join(folder, f"{self.modalities[1]}.nii.gz"))
        mask = self._load_nifti(os.path.join(folder, "mask.nii.gz"))

        return mov, fix, mask, subj