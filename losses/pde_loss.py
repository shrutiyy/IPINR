import torch.nn.functional as F

def pde_loss(pinn, mov, fix):
    # sample a grid of coords
    B,Z,Y,X = mov.shape
    coords = pinn.sample_coords(B, N=1024)  # (B,N,3)
    u = pinn(mov)                          # (B,N,3)
    # PDE residual ~ ∇·u = 0
    grads = torch.autograd.grad(u.sum(), coords, create_graph=True)[0]
    return torch.mean((grads.sum(-1))**2)
