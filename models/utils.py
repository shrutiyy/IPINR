import torch
import torch.nn.functional as F

def compute_jacobian(flow):
    """
    Numerically approximate spatial gradients of a 3D flow field.
    flow: (B,3,Z,Y,X)
    returns: (B,3,Z,Y,X)
    """
    dz = flow[:,:,2:,:,:] - flow[:,:,:-2,:,:]
    dy = flow[:,:,:,2:,:] - flow[:,:,:,:-2,:]
    dx = flow[:,:,:,:,2:] - flow[:,:,:,:,:-2]
    # pad back to original shape
    dz = F.pad(dz, (0,0,0,0,1,1))
    dy = F.pad(dy, (0,0,1,1,0,0))
    dx = F.pad(dx, (1,1,0,0,0,0))
    return torch.stack([dx,dy,dz], dim=1)
