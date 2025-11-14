import numpy as np
from scipy.ndimage import zoom

def resample_to_size(img: np.ndarray, size: tuple):
    factors = [n / o for n,o in zip(size, img.shape)]
    return zoom(img, factors, order=1)

def normalize_ct(img: np.ndarray):
    clipped = np.clip(img, -1000, 1000)
    return (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-8)

def normalize_mr(img: np.ndarray):
    m, s = img.mean(), img.std()
    return (img - m) / (s + 1e-8)
