# losses/loss_function.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.warp_jacobian import compute_jacobian

class SafeNCCLoss(nn.Module):
    def __init__(self, win=9, eps=1e-3):
        super().__init__()
        self.win = win
        self.eps = eps
        self.pad = win // 2
        self.register_buffer("filt", torch.ones(1,1,win,win,win))

    def forward(self, I, J):
        B,C,D,H,W = I.shape
        filt = self.filt

        I2, J2, IJ = I*I, J*J, I*J
        sum_I  = F.conv3d(I,  filt, padding=self.pad)
        sum_J  = F.conv3d(J,  filt, padding=self.pad)
        sum_I2 = F.conv3d(I2, filt, padding=self.pad)
        sum_J2 = F.conv3d(J2, filt, padding=self.pad)
        sum_IJ = F.conv3d(IJ, filt, padding=self.pad)

        win_size = self.win**3
        uI = sum_I / (win_size + self.eps)
        uJ = sum_J / (win_size + self.eps)

        cross = sum_IJ - uI*sum_J - uJ*sum_I + uI*uJ*win_size
        varI  = sum_I2 - 2*uI*sum_I + uI*uI*win_size
        varJ  = sum_J2 - 2*uJ*sum_J + uJ*uJ*win_size

        varI = torch.clamp(varI, min=self.eps)
        varJ = torch.clamp(varJ, min=self.eps)

        denom = torch.sqrt(varI * varJ) + self.eps
        cc = cross / denom

        cc = torch.clamp(cc, -1.0, 1.0)
        cc = torch.nan_to_num(cc, nan=0.0, posinf=1.0, neginf=-1.0)

        return 1.0 - cc.mean()

def gradient_smoothness(flow):
    dx = torch.abs(flow[:,:,1:] - flow[:,:,:-1]).mean()
    dy = torch.abs(flow[:,:,:,1:] - flow[:,:,:,:-1]).mean()
    dz = torch.abs(flow[:,:,:,:,1:] - flow[:,:,:,:,:-1]).mean()
    return dx + dy + dz

def volume_preserving_loss(flow, mask):
    J = torch.clamp(compute_jacobian(flow), min=1e-3, max=10.0)
    m = mask.squeeze(1)
    diff = (J - 1.0)**2 * m
    denom = torch.clamp(m.sum(dim=[1,2,3]), min=1.0)
    return (diff.sum(dim=[1,2,3]) / denom).mean()

def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred_f   = pred.float()
    target_f = target.float()

    dims = [i for i in range(1, pred.ndim)]  # sum over all but batch
    inter = (pred_f * target_f).sum(dim=dims)
    union = pred_f.sum(dim=dims) + target_f.sum(dim=dims) + eps

    return 1.0 - ((2 * inter + eps) / union).mean()
