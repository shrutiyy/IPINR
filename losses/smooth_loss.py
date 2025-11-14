import torch
import torch.nn.functional as F

def gradient_loss_L2(flow, mask=None):
    """
    Compute L2 gradient (smoothness) loss for 3D displacement field.
    flow: (B,3,D,H,W)
    mask: optional (B,1,D,H,W) binary mask to emphasize regions
    """
    dz = flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]
    dy = flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]
    dx = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]

    # Make all have same spatial shape
    min_d = min(dz.shape[2], dy.shape[2], dx.shape[2])
    min_h = min(dz.shape[3], dy.shape[3], dx.shape[3])
    min_w = min(dz.shape[4], dy.shape[4], dx.shape[4])
    dz = dz[:, :, :min_d, :min_h, :min_w]
    dy = dy[:, :, :min_d, :min_h, :min_w]
    dx = dx[:, :, :min_d, :min_h, :min_w]

    grad_mag = (dz**2 + dy**2 + dx**2)

    if mask is not None:
        # crop mask to match grad_mag shape
        m = mask[:, :, :min_d, :min_h, :min_w]
        grad_mag = grad_mag * (1.0 + 4.0 * m)  # emphasize tumor region

    return grad_mag.mean()
