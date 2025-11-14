# losses/sparse_sampling.py
import torch

def sparse_mask_sampling(flow, mask=None, num_points=4096, focus=0.7):
    """
    Sample sparse voxels weighted by deformation magnitude and optional tumor mask.
    Returns indices for selecting voxels.
    """
    B, C, D, H, W = flow.shape
    flow_mag = flow.pow(2).sum(1)           # deformation magnitude
    prob = flow_mag / (flow_mag.max() + 1e-8)
    if mask is not None:
        prob = (1 - focus)*prob + focus*mask.squeeze(1)
    prob = prob.view(B, -1)
    idx = torch.multinomial(prob, num_points, replacement=False)
    return idx
