import numpy as np
import torch
import scipy.ndimage as ndimage

def resize_volume(img, target_shape, order=1):
    factors = [t / s for s, t in zip(img.shape, target_shape)]
    return ndimage.zoom(img, zoom=factors, order=order)

def preprocess(ct, mr, seg, target_shape=(96, 96, 96)):
    # Clip intensity values to standard range if needed
    ct = np.clip(ct, -1024, 1024)
    mr = np.clip(mr, 0, 3000)

    # Normalize intensities
    ct = (ct - np.mean(ct)) / (np.std(ct) + 1e-5)
    mr = (mr - np.mean(mr)) / (np.std(mr) + 1e-5)

    # Resize images and label
    ct_resized = resize_volume(ct, target_shape, order=1)
    mr_resized = resize_volume(mr, target_shape, order=1)
    seg_resized = resize_volume(seg, target_shape, order=0)  # Nearest neighbor for masks

    return ct_resized.astype(np.float32), mr_resized.astype(np.float32), seg_resized.astype(np.uint8)
