# losses/pinn_loss.py

import torch
import torch.nn.functional as F

def pinn_loss_elastic(flow, mu=0.01, lam=0.01):
    B, C, D, H, W = flow.shape

    dz = flow[:,:,1:,:,:] - flow[:,:,:-1,:,:]
    dy = flow[:,:,:,1:,:] - flow[:,:,:,:-1,:]
    dx = flow[:,:,:,:,1:] - flow[:,:,:,:,:-1]

    dz = F.pad(dz, (0,0,0,0,1,0))
    dy = F.pad(dy, (0,0,1,0,0,0))
    dx = F.pad(dx, (1,0,0,0,0,0))

    # grad norm² per voxel
    grad2 = dz.pow(2) + dy.pow(2) + dx.pow(2)  # (B,3,D,H,W)
    grad2 = grad2.sum(1)  # (B,D,H,W)

    # divergence
    div = dz[:,0] + dy[:,1] + dx[:,2]  # (B,D,H,W)

    # Elastic energy
    energy = mu * grad2 + 0.5 * lam * div.pow(2)

    if torch.isnan(energy).any():
        print("⚠️ NaN in energy!")

    return energy.mean(), energy.mean().detach()

