# losses/neo_hookean_loss.py
import torch
import torch.nn.functional as F

EPS = 1e-8

def _jacobian_determinant_from_flow(flow):
    """
    flow: (B,3,D,H,W)
    returns: (B,D,H,W) Jacobian determinant of mapping x->x+flow
    """
    u = flow[:, 0]   # (B,D,H,W)
    v = flow[:, 1]
    w = flow[:, 2]

    Df = lambda f, axis: torch.roll(f, shifts=-1, dims=axis) - f

    Jxx = 1.0 + Df(u, 1); Jxy =     Df(u, 2); Jxz =     Df(u, 3)
    Jyx =     Df(v, 1); Jyy = 1.0 + Df(v, 2); Jyz =     Df(v, 3)
    Jzx =     Df(w, 1); Jzy =     Df(w, 2); Jzz = 1.0 + Df(w, 3)

    det = (
        Jxx * (Jyy * Jzz - Jyz * Jzy)
      - Jxy * (Jyx * Jzz - Jyz * Jzx)
      + Jxz * (Jyx * Jzy - Jyy * Jzx)
    )
    return det

def neg_jacobian_penalty(J, eps=1e-6):
    """
    Returns scalar penalty (mean over voxels) that grows when J <= 0 or J is tiny.
    """
    # penalty: strong when J <= 0, milder for J small
    neg_mask = (J <= 0.0).float()
    neg_count = neg_mask.mean()   # fraction of voxels with J<=0
    small_pen = torch.relu(0.5 - J).mean()   # penalize J < 0.5 moderately
    return neg_count + small_pen

def neo_hookean_energy(flow, mu=1.0, lam=1.0, shift_ref=True):
    """
    Per-voxel Neo-Hookean energy density.
    Returns: (B,D,H,W) tensor
    NOTE: energy is differentiable.
    """
    J = _jacobian_determinant_from_flow(flow)           # (B,D,H,W)
    # stable positive argument for log
    J_safe = J.abs().clamp(min=EPS)

    # I1 proxy: sum of squared displacements (cheap)
    I1 = (flow ** 2).sum(dim=1)  # (B,D,H,W)

    # common Neo-Hookean energy: (mu/2)*(I1 - 3 - 2 ln J) + (lambda/2)*(ln J)^2
    lnJ = torch.log(J_safe)
    energy = 0.5 * mu * (I1 - 3.0 - 2.0 * lnJ) + 0.5 * lam * (lnJ ** 2)

    if shift_ref:
        # compute reference energy at zero displacement: I1=0, lnJ=0 -> energy_ref = 0.5*mu*(0-3-0) + 0 = -1.5*mu
        energy_ref = -1.5 * float(mu)
        energy = energy - energy_ref  # shift so energy=0 at rest

    return energy  # (B,D,H,W)

def neo_hookean_loss(flow, mu=1.0, lam=1.0, jneg_weight=100.0):
    """
    Scalar loss: mean shifted energy + penalty for negative Jacobians.
    jneg_weight: how strongly to punish invalid J
    """
    energy = neo_hookean_energy(flow, mu=mu, lam=lam, shift_ref=True)  # (B,D,H,W)
    e_mean = energy.view(energy.shape[0], -1).mean(dim=1).mean()  # scalar
    J = _jacobian_determinant_from_flow(flow)
    jneg = neg_jacobian_penalty(J)
    return e_mean + jneg_weight * jneg
