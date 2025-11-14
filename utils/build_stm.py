import torch

def build_stm(J, mask, σ=5.0, thresh=1.0):
    """
    J: (B,D,H,W) jacobian det
    mask: (B,1,D,H,W) binary organ mask
    Returns (B,1,D,H,W) soft tumor mask
    """
    Jm = J.unsqueeze(1)
    raw = torch.clamp((Jm - 1.0), min=-thresh, max=thresh)
    stm = torch.sigmoid(σ * raw) * mask
    return stm
