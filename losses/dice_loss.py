# losses/dice_loss.py  (replace file)
import torch
import torch.nn.functional as F

def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    """
    pred: (B,1,D,H,W) predicted mask (continuous probabilities)
    target: (B,1,D,H,W) ground truth binary mask (0/1)
    Returns: (loss, dice_score)
    """
    pred_f = pred.float()
    target_f = target.float()
    # Do NOT threshold pred — assume model outputs continuous values (e.g., from warp)
    # Optionally add a sigmoid if pred isn't in [0,1]
    if pred_f.max() > 1.0 or pred_f.min() < 0.0:
        pred_f = torch.sigmoid(pred_f)

    dims = [1,2,3,4]
    inter = (pred_f * target_f).sum(dim=dims)
    union = pred_f.sum(dim=dims) + target_f.sum(dim=dims)
    dice = ((2.0 * inter + eps) / (union + eps))
    # Return mean loss and mean score
    return 1.0 - dice.mean(), dice.mean()
