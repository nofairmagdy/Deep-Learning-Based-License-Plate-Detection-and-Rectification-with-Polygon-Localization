import torch
import torch.nn.functional as F
from decoding import BASE_GRID


def probability_loss(logits: torch.Tensor,
                     target: torch.Tensor,
                     class_weight: torch.Tensor | None = None) -> torch.Tensor:
    """
    logits: (N, C, H, W) raw logits from the model
    target: either
        - class indices (N, H, W), dtype long
        - one-hot / soft targets (N, C, H, W) -> will be argmax'd to indices
        - occasionally (N, 1, H, W) -> will be squeezed on channel dim only
    """
    assert logits.dim() == 4, f"Expected logits (N,C,H,W), got {tuple(logits.shape)}"
    N, C, H, W = logits.shape

    # Convert possible one-hot / soft labels to indices
    if target.dim() == 4 and target.shape[1] == C:
        # (N, C, H, W) -> (N, H, W)
        target = target.argmax(dim=1)

    # Allow (N, 1, H, W) -> (N, H, W) ONLY
    if target.dim() == 4 and target.shape[1] == 1:
        target = target[:, 0]

    # Enforce final shape (N, H, W)
    assert target.shape == (N, H, W), \
        f"Target must be (N,H,W) = {(N,H,W)}, got {tuple(target.shape)}"

    # Ensure dtype/device
    target = target.to(dtype=torch.long, device=logits.device)

    # Optional class weighting
    if class_weight is not None:
        class_weight = class_weight.to(device=logits.device, dtype=logits.dtype)

    return F.cross_entropy(logits, target, weight=class_weight, reduction='mean')


def loc_loss(affine_pred, y_true_corners, obj_mask):
    B,_,Hf,Wf = affine_pred.shape
    if y_true_corners.dim() == 4:
        y_true_corners = y_true_corners.view(B, 4, 2, Hf, Wf)

    ax = affine_pred[:,0:3].clone()  # [v3 v4 v7]
    ay = affine_pred[:,3:6].clone()  # [v5 v6 v8]

    ax[:, 0].clamp_(min=0.0)  # clamp v3 only
    ay[:, 1].clamp_(min=0.0)  # clamp v6 only

    # ✅ Only clamp ax and by, not bx/ay
#    ax[:,0].clamp_(min=0.)   # ax >= 0
#    ay[:,1].clamp_(min=0.)   # by >= 0


    base = BASE_GRID.to(affine_pred.device).type_as(affine_pred)
    x_preds = (base * ax.unsqueeze(1)).sum(dim=2)
    y_preds = (base * ay.unsqueeze(1)).sum(dim=2)
    preds   = torch.stack([x_preds, y_preds], dim=2)  # (B,4,2,Hf,Wf)

    mask = obj_mask.unsqueeze(1).unsqueeze(2)
    loss = F.smooth_l1_loss(preds * mask, y_true_corners * mask, reduction='sum', beta=1.0)
    return loss / obj_mask.sum().clamp(min=1.0)

def total_loss(yp_prob, yp_aff, y_true_cls, y_true_corners, obj_mask, w_cls=0.5, w_loc=0.5):
    lp = probability_loss(yp_prob, y_true_cls)
    ll = loc_loss(yp_aff, y_true_corners, obj_mask)
    return w_cls * lp + w_loc * ll, lp, ll
