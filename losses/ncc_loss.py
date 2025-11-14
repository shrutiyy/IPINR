import torch
import torch.nn as nn
import torch.nn.functional as F

class NCCLoss(nn.Module):
    def __init__(self, win=9, eps=1e-5):
        super().__init__()
        self.win = win
        self.eps = eps

    def forward(self, I, J):
        ndims = len(I.shape) - 2
        conv_fn = getattr(F, f'conv{ndims}d')

        sum_filt = torch.ones((1, 1, *([self.win] * ndims)), device=I.device)

        pad_no = self.win // 2
        stride = 1
        padding = pad_no

        I2 = I * I
        J2 = J * J
        IJ = I * J

        sum_I = conv_fn(I, sum_filt, stride=stride, padding=padding)
        sum_J = conv_fn(J, sum_filt, stride=stride, padding=padding)
        sum_I2 = conv_fn(I2, sum_filt, stride=stride, padding=padding)
        sum_J2 = conv_fn(J2, sum_filt, stride=stride, padding=padding)
        sum_IJ = conv_fn(IJ, sum_filt, stride=stride, padding=padding)

        win_size = self.win ** ndims
        u_I = sum_I / win_size
        u_J = sum_J / win_size

        cross = sum_IJ - u_J * sum_I - u_I * sum_J + u_I * u_J * win_size
        I_var = sum_I2 - 2 * u_I * sum_I + u_I * u_I * win_size
        J_var = sum_J2 - 2 * u_J * sum_J + u_J * u_J * win_size

        ncc = cross * cross / (I_var * J_var + self.eps)
        ncc = torch.clamp(ncc, 0, 1)
        return 1. - ncc.mean(), ncc.mean()
