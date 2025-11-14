import os
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
import torch

class Stage1Dataset(Dataset):
    def __init__(self,
                 brain_root: str,
                 split: str,
                 modalities: list,
                 target_size: tuple):
        """
        brain_root: path to your CT+MR folder (e.g. "./brain_Dataset")
        split:      currently unused, but you can put 'train'/'val' subfolders under brain_root
        modalities: ["ct","mr"]
        target_size:(z,y,x) e.g. (96,96,96)
        """
        base = os.path.join(brain_root, split) if os.path.isdir(os.path.join(brain_root, split)) else brain_root
        self.case_ids = sorted([
            d for d in os.listdir(base)
            if os.path.isdir(os.path.join(base, d))
        ])
        if not self.case_ids:
            raise RuntimeError(f"No CT/MR cases found under {base}")
        self.brain_root  = base
        self.modalities  = modalities
        self.target_size = tuple(target_size)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, idx):
        case = self.case_ids[idx]
        vols = []
        for mod in self.modalities:
            fn = os.path.join(self.brain_root, case, f"{mod}.nii.gz")
            img = nib.load(fn).get_fdata().astype(np.float32)
            img = self._resize_to_target(img, self.target_size)
            vols.append(img)
        # stack → (C=2, Z,Y,X)
        vol = np.stack(vols, 0)
        return torch.from_numpy(vol)

    @staticmethod
    def _resize_to_target(vol, target):
        tz, ty, tx = target
        z,y,x = vol.shape
        cz = max((z-tz)//2, 0)
        cy = max((y-ty)//2, 0)
        cx = max((x-tx)//2, 0)
        vol = vol[cz:cz+tz, cy:cy+ty, cx:cx+tx]
        pad_z = max(0, tz - vol.shape[0])
        pad_y = max(0, ty - vol.shape[1])
        pad_x = max(0, tx - vol.shape[2])
        if pad_z or pad_y or pad_x:
            p = (pad_z//2, pad_z-pad_z//2,
                 pad_y//2, pad_y-pad_y//2,
                 pad_x//2, pad_x-pad_x//2)
            vol = np.pad(vol,
                         ((p[0],p[1]),(p[2],p[3]),(p[4],p[5])),
                         mode="constant")
        return vol
