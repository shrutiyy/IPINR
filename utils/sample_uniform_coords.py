# utils/sample_uniform_coords.py

import torch

def sample_uniform_coords(flow_shape, N=1024, device='cpu'):
    """
    Uniformly sample N coordinates within the volume.
    Returns normalized coords in [-1,1].
    """
    B, C, D, H, W = flow_shape
    # sample in voxel space then normalize
    zs = torch.rand(B, N, device=device) * (D - 1)
    ys = torch.rand(B, N, device=device) * (H - 1)
    xs = torch.rand(B, N, device=device) * (W - 1)

    # to [-1,1]
    zs = (zs / (D - 1)) * 2 - 1
    ys = (ys / (H - 1)) * 2 - 1
    xs = (xs / (W - 1)) * 2 - 1

    return torch.stack((xs, ys, zs), dim=-1)  # (B,N,3)
