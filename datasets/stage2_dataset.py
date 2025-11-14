import os
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
import torch

class Stage2Dataset(Dataset):
    def __init__(self,
                 brain_root: str,
                 brats_root: str,
                 split: str,
                 modalities: list,
                 target_size: tuple):
        """
        Now requires both CT/MR *and* BraTS masks.
        """
        # brain side
        base = os.path.join(brain_root, split) if os.path.isdir(os.path.join(brain_root, split)) else brain_root
        brain_cases = set(os.listdir(base))
        # brats side
        bbase = os.path.join(brats_root, split) if os.path.isdir(os.path.join(brats_root, split)) else brats_root
        # peel any wrapper
        while True:
            subs = [d for d in os.listdir(bbase) if os.path.isdir(os.path.join(bbase, d))]
            if len(subs)==1 and subs[0] not in brain_cases:
                bbase = os.path.join(bbase, subs[0])
            else:
                break
        brats_cases = set(os.listdir(bbase))
        # intersect
        self.case_ids = sorted(brain_cases & brats_cases)
        if not self.case_ids:
            raise RuntimeError(f"No matching cases in\n  CT/MR: {base}\n  BraTS: {bbase}")
        self.brain_root  = base
        self.brats_root  = bbase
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
        moving = np.stack(vols, 0)
        # segmentation
        seg_fn = os.path.join(self.brats_root, case, f"{case}_seg.nii.gz")
        if not os.path.isfile(seg_fn):
            raise RuntimeError(f"No seg file: {seg_fn}")
        mask = nib.load(seg_fn).get_fdata().astype(np.float32)
        mask = self._resize_to_target(mask, self.target_size)
        return (torch.from_numpy(moving),
                torch.from_numpy(mask)[None])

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
