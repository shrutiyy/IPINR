import os
import glob
import nibabel as nib
import numpy as np
from utils.preprocess_utils import (
    resample_to_size,
    normalize_ct,
    normalize_mr,
)
from segmentation.braTS_unet import predict_tumor_mask

# Your two raw sources
RAW_DIRS = {
    'brats':    'data/BraTS2020/MICCAI_BraTS2020_TrainingData',
    'brain':    'data/brain_dataset'
}
OUT_DIR = 'data/processed'    # will contain CT, MR, body_mask, tumor_mask at 96³

TARGET_SIZE = (96,96,96)

def preprocess_brats():
    for case_dir in glob.glob(os.path.join(RAW_DIRS['brats'], 'BraTS20_Training_*')):
        case_id = os.path.basename(case_dir)
        flair = nib.load(os.path.join(case_dir, f"{case_id}_flair.nii"))
        t1ce  = nib.load(os.path.join(case_dir, f"{case_id}_t1ce.nii"))
        seg   = nib.load(os.path.join(case_dir, f"{case_id}_seg.nii"))
        # MR stack: flair, t1ce, etc.  (we’ll just pick t1ce for registration)
        mr_data = normalize_mr(resample_to_size(t1ce.get_fdata(), TARGET_SIZE))
        mask    = resample_to_size((seg.get_fdata()>0).astype(np.uint8), TARGET_SIZE)

        out_sub = os.path.join(OUT_DIR, 'brats', case_id)
        os.makedirs(out_sub, exist_ok=True)
        nib.save(nib.Nifti1Image(mr_data,   flair.affine),
                 os.path.join(out_sub, 'mr_t1ce.nii.gz'))
        nib.save(nib.Nifti1Image(mask,      seg.affine),
                 os.path.join(out_sub, 'tumor_mask.nii.gz'))

def preprocess_brain():
    for case_dir in glob.glob(os.path.join(RAW_DIRS['brain'], '*')):
        if not os.path.isdir(case_dir) or case_dir.endswith('overview'):
            continue
        case_id = os.path.basename(case_dir)
        ct_nii = nib.load(os.path.join(case_dir, 'ct.nii.gz'))
        mr_nii = nib.load(os.path.join(case_dir, 'mr.nii.gz'))
        body   = nib.load(os.path.join(case_dir, 'body_mask.nii.gz'))

        # resample & normalize
        ct_data = normalize_ct(resample_to_size(ct_nii.get_fdata(), TARGET_SIZE))
        mr_data = normalize_mr(resample_to_size(mr_nii.get_fdata(), TARGET_SIZE))
        body_mask = resample_to_size((body.get_fdata()>0).astype(np.uint8), TARGET_SIZE)

        # tumor mask via BraTS-trained UNet
        tumor_mask = predict_tumor_mask(mr_data)  # returns binary 96³ array

        out_sub = os.path.join(OUT_DIR, 'brain', case_id)
        os.makedirs(out_sub, exist_ok=True)
        nib.save(nib.Nifti1Image(ct_data,   ct_nii.affine),
                 os.path.join(out_sub, 'ct.nii.gz'))
        nib.save(nib.Nifti1Image(mr_data,   mr_nii.affine),
                 os.path.join(out_sub, 'mr.nii.gz'))
        nib.save(nib.Nifti1Image(body_mask, body.affine),
                 os.path.join(out_sub, 'body_mask.nii.gz'))
        nib.save(nib.Nifti1Image(tumor_mask, body.affine),
                 os.path.join(out_sub, 'tumor_mask.nii.gz'))

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("→ Preprocessing BraTS data …")
    preprocess_brats()
    print("→ Preprocessing Brain CT↔MRI data …")
    preprocess_brain()
    print("✅ Done. Processed data in", OUT_DIR)

if __name__ == "__main__":
    main()
