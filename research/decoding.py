import torch

BASE_GRID = torch.tensor([
    [-0.5, -0.5, 1.0],  # TL
    [ 0.5, -0.5, 1.0],  # TR
    [ 0.5,  0.5, 1.0],  # BR
    [-0.5,  0.5, 1.0],  # BL
], dtype=torch.float32).view(4,3,1,1)

# @torch.no_grad()
# def decode_affine_to_corners(aff_pred, cls_pred, stride: int, clamp_scale: bool=True):
#    B,_,Hf,Wf = aff_pred.shape
#    base = BASE_GRID.to(aff_pred.device).type_as(aff_pred).view(4,3)
#    corners = []
#    for b in range(B):
#        scores = cls_pred[b,0].flatten()
#        idx    = int(scores.argmax())
#        i, j   = divmod(idx, Wf)
#        ap     = aff_pred[b,:,i,j]
#        ax,bx,cx,ay,by,cy = ap.unbind(0)
#        if clamp_scale:
#            ax = ax.clamp(min=0)
#            ay = ay.clamp(min=0)
#        row_x  = torch.stack([ax,bx,cx])
#        row_y  = torch.stack([ay,by,cy])
#        dx = base @ row_x
#        dy = base @ row_y
#        cx_img, cy_img = (j + 0.5) * stride, (i + 0.5) * stride
#        pts = torch.stack([
#            cx_img + dx * stride,
#            cy_img + dy * stride
#        ], dim=1)
#        corners.append(pts)
#    return torch.stack(corners, dim=0)  # (B,4,2)

@torch.no_grad()
def decode_affine_to_corners(
    aff_pred: torch.Tensor,
    cls_prob: torch.Tensor,
    stride: int,
    plate_ch: int = 0,
    clamp_scale: bool = True,
):
    """
    aff_pred: (B, 6, Hf, Wf) or (B, 8, Hf, Wf) depending on your model (you use 6: ax,bx,cx,ay,by,cy)
    cls_prob: probabilities for classes. Accepts:
              - (B, 2, Hf, Wf): [plate, bg] or [bg, plate] — select with plate_ch
              - (B, 1, Hf, Wf): already a 1-channel plate confidence map
    stride  : downsample stride between feature map and image
    plate_ch: which channel is 'plate' when cls_prob has 2 channels (default 0)
    """

    # --- make sure we have a single-channel plate map ---
    if cls_prob.shape[1] == 2:
        # pick the requested plate channel and keep dims as (B,1,Hf,Wf)
        cls_prob = cls_prob[:, plate_ch:plate_ch+1, :, :]
    elif cls_prob.shape[1] != 1:
        raise ValueError(f"cls_prob must have 1 or 2 channels, got {cls_prob.shape}")

    B, _, Hf, Wf = aff_pred.shape
    base = BASE_GRID.to(aff_pred.device).type_as(aff_pred).view(4, 3)
    corners = []

    for b in range(B):
        # pick the most confident cell from the (single) plate map
        scores = cls_prob[b, 0].flatten()
        idx = int(scores.argmax())
        i, j = divmod(idx, Wf)

        ap = aff_pred[b, :, i, j]
        ax, bx, cx, ay, by, cy = ap.unbind(0)

        if clamp_scale:
            ax = ax.clamp(min=0)
        #    ay = ay.clamp(min=0)
            by = by.clamp(min=0)

        row_x = torch.stack([ax, bx, cx])
        row_y = torch.stack([ay, by, cy])

        dx = base @ row_x
        dy = base @ row_y

        cx_img, cy_img = (j + 0.5) * stride, (i + 0.5) * stride
        pts = torch.stack([
            cx_img + dx * stride,
            cy_img + dy * stride
        ], dim=1)  # (4,2)

        corners.append(pts)

    return torch.stack(corners, dim=0)  # (B,4,2)