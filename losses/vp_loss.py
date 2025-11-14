# losses/vp_loss.py
import torch
import torch.nn.functional as F

def vp_loss(flow, mask, eps=1e-6):
    """
    Volume-preserving: |det(I+∇u)-1|² inside mask
    """
    B,_,D,H,W = flow.shape
    # finite diffs
    dz = flow[:,:,1:,:,:] - flow[:,:,:-1,:,:]
    dy = flow[:,:,:,1:,:] - flow[:,:,:,:-1,:]
    dx = flow[:,:,:,:,1:] - flow[:,:,:,:,:-1]

    dz = F.pad(dz,(0,0,0,0,1,0))
    dy = F.pad(dy,(0,0,1,0,0,0))
    dx = F.pad(dx,(1,0,0,0,0,0))

    du, dv, dw = dx[:,0], dy[:,1], dz[:,2]
    jac = 1 + du + dv + dw  # approx

    m = mask.squeeze(1)
    err = (jac-1).pow(2)*m
    return err.sum()/ (m.sum()+eps)
