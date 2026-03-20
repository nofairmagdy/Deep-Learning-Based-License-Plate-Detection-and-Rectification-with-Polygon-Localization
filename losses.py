import torch
import torch.nn.functional as F
from decoding import BASE_GRID



#this function use the propabilities as output from the model not logits (raw scores)
#def probability_loss(y_pred, y_true, eps: float=1e-6):
#    p = y_pred[:,0]  # plate prob
#    t = y_true[:,0]  # plate mask
#    loss_obj = -(t * torch.log(p + eps)).sum()
#    loss_bg  = -((1 - t) * torch.log(1 - p + eps)).sum()
#    return 0.5 * (loss_obj + loss_bg) / p.numel()


#Logits = raw, unbounded scores from the model.
#Probabilities = after softmax, clean numbers 0..1.
# I choosed to use f.cross_entropy which is It performs log_softmax internally in a numerically safe way 
# because it combines the log_softmax and negative Likelihood loss in one singe function so it is more numerically stabel.


# this function use the logits as output from zje model not probabilities(softmax is not applied yet)
# i use F.cross_entropy which is = log_softmax + negative log-likelihood, in one safe operation.
#def probability_loss(logits, y_true):
#    """
#    logits: (B, 2, Hf, Wf) raw scores from the model (NO softmax)
#    y_true: (B, 2, Hf, Wf) one-hot targets [plate, bg]
#    """
#    # Convert one-hot targets to class indices: 0 = plate, 1 = background
#    target = y_true.argmax(dim=1).long()  # (B, Hf, Wf)
#    # Stable CE on logits (does log-softmax internally)
#    return F.cross_entropy(logits, target, reduction='mean')


# =========================================================================================
# probability_loss
# -----------------------------------------------------------------------------------------
# NEW: Class-weighted CrossEntropy on LOGITS (raw scores), not on probabilities.
# WHY THIS IS BETTER:
# 1) Your grid has extreme class imbalance: one (or very few) 'plate' cells vs. many 'background'.
#    Unweighted CE lets the model "win" by predicting background everywhere → F1 stays ~0.
#    We compute per-batch class weights so the rare 'plate' cells matter much more.
# 2) We pass LOGITS directly (no softmax here). PyTorch's CE does the stable softmax+log internally,
#    avoiding numerical issues. Keep softmax only for METRICS/DECODING, not for training loss.
# =========================================================================================
# def probability_loss(
#     logits: torch.Tensor,           # (B, 2, Hf, Wf) raw scores from the model
#     y_true_onehot: torch.Tensor,    # (B, 2, Hf, Wf) one-hot target maps
#     plate_index: int = 0,           # which class index represents 'plate' (you probed plate=0)
#     max_weight: float = 100.0       # cap to avoid extreme weights exploding the loss
# ) -> torch.Tensor:
#     """
#     Returns a scalar classification loss.
#     """

#     # Convert one-hot → class indices per cell: (B, Hf, Wf) in {0,1}
#     target = y_true_onehot.argmax(dim=1).long()

#     # Count how many plate vs. background cells we have in this batch
#     plate_count = (target == plate_index).sum().clamp_min(1)
#     bg_index = 1 - plate_index
#     bg_count   = (target == bg_index).sum().clamp_min(1)

#     # Weight plate higher ~ (#background / #plate) so the model can't ignore the rare positives
#     w_plate = (bg_count.float() / plate_count.float()).clamp(1.0, max_weight)
#     w_bg    = torch.tensor(1.0, device=logits.device, dtype=logits.dtype)

#     # Build the class-weight vector (in [plate, bg] order depending on 'plate_index')
#     weight = torch.zeros(2, device=logits.device, dtype=logits.dtype)
#     weight[plate_index] = w_plate
#     weight[bg_index]    = w_bg

#     # Cross-entropy on LOGITS (not probabilities). This is numerically stable and standard.
#     # This directly combats the "predict background everywhere" failure mode on imbalanced grids.
#     loss = F.cross_entropy(logits, target, weight=weight, reduction='mean')
#     return loss


# OPTIONAL: If class-weighted CE still struggles, you can switch to focal loss or combine both.
# Focal loss focuses learning on hard (misclassified) cells and de-emphasizes easy ones.
# Keep commented unless you want to try it.
#
# def probability_loss_focal(
#     logits: torch.Tensor, y_true_onehot: torch.Tensor, gamma: float = 2.0
# ) -> torch.Tensor:
#     target = y_true_onehot.argmax(dim=1).long()
#     ce = F.cross_entropy(logits, target, reduction='none')        # (B,Hf,Wf)
#     with torch.no_grad():
#         pt = torch.softmax(logits, dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
#         pt = pt.clamp_(1e-6, 1-1e-6)
#     loss = ((1 - pt) ** gamma) * ce
#     return loss.mean()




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


#this loc_loss function (masked_huber) which is explained in the comming lines) has a problem with the affine parameters or corners mismatching

# =========================================================================================
# loc_loss (a.k.a. localization loss)
# -----------------------------------------------------------------------------------------   
# NEW: Masked Huber (SmoothL1) REGRESSION computed ONLY at true-positive cells.
# WHY THIS IS BETTER:
# 1) The model predicts affine/corner params for EVERY cell, but only the true-positive cell
#    (where the plate actually is) has a meaningful target. If you regress on the argmax cell
#    or on all cells, you compare nonsense → huge errors → loss "explodes".
#    We multiply errors by obj_mask so only positives contribute.
# 2) Huber (SmoothL1) is robust: small errors get a quadratic penalty (precise), large errors
#    get linear penalty (doesn't blow up), which stabilizes early training.
# =========================================================================================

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

#def loc_loss(affine_pred: torch.Tensor,
#             y_true_corners: torch.Tensor,
#             obj_mask: torch.Tensor) -> torch.Tensor:
#    """
#    Classical WPOD behavior:
#      - Decode 6 affine params -> 4 corners (v = 0.5)
#      - Clamp ax >= 0 and by >= 0
#      - Masked L1 on 8 corner channels
#      - RETURN per-sample SUM vector: shape (B,)

#    """
#    B, C6, Hf, Wf = affine_pred.shape
#    assert C6 == 6, f"affine_pred must have 6 channels, got {C6}"

#    device = affine_pred.device
#    dtype  = affine_pred.dtype

    # Targets: (B,4,2,Hf,Wf) -> (B,8,Hf,Wf)
#    if y_true_corners.dim() == 4:
#        y_true_corners = y_true_corners.view(B, 4, 2, Hf, Wf)
#    pts_true = y_true_corners.reshape(B, 8, Hf, Wf)

    # Old clamping convention: ax, by non-negative
#    ax = torch.clamp(affine_pred[:, 0, ...], min=0.)
#    bx = affine_pred[:, 1, ...]
#    cx = affine_pred[:, 2, ...]
#    ay = affine_pred[:, 3, ...]
#    by = torch.clamp(affine_pred[:, 4, ...], min=0.)
#    cy = affine_pred[:, 5, ...]
#    affinex = torch.stack([ax, bx, cx], dim=1)  # (B,3,Hf,Wf)
#    affiney = torch.stack([ay, by, cy], dim=1)  # (B,3,Hf,Wf)

    # Base grid with v=0.5 (exactly like the classic code)
#    v = 0.5
#    base = torch.tensor(
#        [-v, -v, 1.,   v, -v, 1.,   v,  v, 1.,   -v,  v, 1.],
#        device=device, dtype=dtype
#    ).repeat(B, Hf, Wf, 1).permute(0, 3, 1, 2)  # (B,12,Hf,Wf)

    # Decode four corners -> concat into 8 channels (x1,y1,x2,y2,x3,y3,x4,y4)
#    pts_pred = torch.zeros((B, 0, Hf, Wf), device=device, dtype=dtype)
#    for i in range(0, 12, 3):
#        row  = base[:, i:i+3, ...]              # (B,3,Hf,Wf)
#        ptsx = torch.sum(affinex * row, dim=1)  # (B,Hf,Wf)
#        ptsy = torch.sum(affiney * row, dim=1)  # (B,Hf,Wf)
#        pts_xy = torch.stack([ptsx, ptsy], dim=1)  # (B,2,Hf,Wf)
#        pts_pred = torch.cat([pts_pred, pts_xy], dim=1)  # -> (B,8,Hf,Wf)

    # Mask only positive cells, then L1 and SUM per sample
#    flags = obj_mask.view(B, 1, Hf, Wf).to(device=device, dtype=dtype)
#    diff  = torch.abs((pts_true * flags) - (pts_pred * flags))  # (B,8,Hf,Wf)
#    per_sample = diff.view(B, -1).sum(dim=1)                    # (B,)
#    return per_sample.mean()

#def total_loss(yp_logits, yp_aff, y_true_cls, y_true_corners, obj_mask, w_cls=0.5, w_loc=0.5):
#    # classification: keep your current CE-on-logits
#    lp = probability_loss(yp_logits, y_true_cls)              # scalar (mean)
    # localization: old-style vector -> mean to scalar here
#    ll= loc_loss(yp_aff, y_true_corners, obj_mask)       # (B,)
#    ll = ll_vec.mean()
#    return w_cls * lp + w_loc * ll, lp, ll




# import torch
# import torch.nn.functional as F

# from config import (
#     STRIDE,
#     CORNER_LOSS_SCALE,
#     FOCAL_GAMMA,
#     FOCAL_ALPHA,
# )

# # We only need decode_affine_to_corners if your head predicts affine (6 channels)
# # that is converted to per-cell 4x2 corner offsets in CELL units by this function.
# from decoding import decode_affine_to_corners


# def focal_ce_loss_2logits(
#     logits_2c: torch.Tensor,         # [B, 2, H, W]
#     target_01: torch.Tensor,         # [B, H, W] {0,1}
#     alpha: float = FOCAL_ALPHA,
#     gamma: float = FOCAL_GAMMA,
# ) -> torch.Tensor:
#     """
#     Focal loss on 2-class logits (softmax). Works like CE but reweights hard samples.
#     """
#     # CE per-pixel (no reduction)
#     ce = F.cross_entropy(logits_2c, target_01.long(), reduction="none")  # [B,H,W]
#     pt = torch.exp(-ce)  # pt = prob of the target class

#     # alpha-balance: alpha for positives, 1-alpha for negatives
#     alpha_t = torch.where(target_01 == 1,
#                           torch.as_tensor(alpha, device=logits_2c.device, dtype=logits_2c.dtype),
#                           torch.as_tensor(1.0 - alpha, device=logits_2c.device, dtype=logits_2c.dtype))

#     loss = alpha_t * (1.0 - pt) ** gamma * ce
#     return loss.mean()


# def corner_l1_loss_per_image(
#     pred_affine: torch.Tensor,     # [B, 6, H, W] (raw, NOT tanh-limited)
#     y_true_corners: torch.Tensor,  # [B, 4, 2, H, W] (in CELL units)
#     obj_mask: torch.Tensor,        # [B, H, W]  (1 for positive anchor/cell)
#     stride: int = STRIDE,
# ) -> torch.Tensor:
#     """
#     Compute |pred-corners - target-corners| on positive cells only.
#     Normalize per image by number of positives.
#     Scale by CORNER_LOSS_SCALE.
#     """
#     # Decode affine -> corners (in CELL units). This function must match how targets are built.
#     pred_corners = decode_affine_to_corners(pred_affine, stride=stride)  # [B,4,2,H,W]

#     # Expand mask to corner/coord dims
#     mask = (obj_mask > 0.5).unsqueeze(1).unsqueeze(1)  # [B,1,1,H,W]
#     if mask.sum() == 0:
#         return pred_corners.sum() * 0.0  # zero loss, proper grad graph

#     diff = (pred_corners - y_true_corners) * mask
#     l1 = diff.abs().sum(dim=(1, 2, 3, 4))  # per-image sum

#     # positives per image (avoid div by 0)
#     num_pos = mask.sum(dim=(1, 2, 3, 4)).clamp_min(1).to(l1.dtype)
#     per_img = l1 / num_pos

#     return CORNER_LOSS_SCALE * per_img.mean()


# class WPODLoss(torch.nn.Module):
#     """
#     Combines:
#       - focal loss on objectness (2-class softmax)
#       - L1 corner loss on positives (scaled & per-image normalized)
#     """
#     def __init__(self, stride: int = STRIDE):
#         super().__init__()
#         self.stride = stride

#     def forward(self, outputs, targets):
#         """
#         outputs: (obj_logits, affine_pred)
#           obj_logits  [B,2,H,W]
#           affine_pred [B,6,H,W]

#         targets dict with:
#           'y_true_cls':      [B,2,H,W]  one-hot, background/foreground
#           'y_true_corners':  [B,4,2,H,W] in CELL units
#           'obj_mask':        [B,H,W] 1 at positive cell(s)
#         """
#         obj_logits, affine_pred = outputs

#         y_true_cls = targets["y_true_cls"]          # one-hot
#         y_true_corners = targets["y_true_corners"]
#         obj_mask = targets["obj_mask"]

#         # convert one-hot [B,2,H,W] -> indices [B,H,W] in {0,1}
#         target_idx = y_true_cls.argmax(dim=1)

#         loss_obj = focal_ce_loss_2logits(obj_logits, target_idx)
#         loss_corners = corner_l1_loss_per_image(affine_pred, y_true_corners, obj_mask, stride=self.stride)

#         total = loss_obj + loss_corners
#         return {
#             "total": total,
#             "loss_obj": loss_obj.detach(),
#             "loss_corners": loss_corners.detach(),
#         }
