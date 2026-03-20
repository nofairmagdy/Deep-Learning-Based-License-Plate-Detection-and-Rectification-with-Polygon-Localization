import torch

BASE_GRID = torch.tensor([
    [-0.5, -0.5, 1.0],  # TL
    [ 0.5, -0.5, 1.0],  # TR
    [ 0.5,  0.5, 1.0],  # BR
    [-0.5,  0.5, 1.0],  # BL
], dtype=torch.float32).view(4, 3, 1, 1)


@torch.no_grad()
def decode_affine_to_corners(
    aff_pred: torch.Tensor,
    cls_prob: torch.Tensor,
    stride: int,
    plate_ch: int = 0,
    clamp_scale: bool = True,
    topk: int = 1,
):
    """
    Decode top-k candidate cells per image into quadrilateral corners.

    Args:
        aff_pred: (B, 6, Hf, Wf)
        cls_prob: (B, 2, Hf, Wf) or (B, 1, Hf, Wf)
        stride: feature stride
        plate_ch: channel index of 'plate' if cls_prob has 2 channels
        clamp_scale: whether to clamp scale terms
        topk: number of candidate cells to decode per image

    Returns:
        corners: (B, K, 4, 2)
        scores:  (B, K)
        cell_ij: (B, K, 2)  each entry = [i, j]
    """

    if cls_prob.shape[1] == 2:
        cls_prob = cls_prob[:, plate_ch:plate_ch + 1, :, :]
    elif cls_prob.shape[1] != 1:
        raise ValueError(f"cls_prob must have 1 or 2 channels, got {cls_prob.shape}")

    B, _, Hf, Wf = aff_pred.shape
    K = min(topk, Hf * Wf)

    base = BASE_GRID.to(aff_pred.device).type_as(aff_pred).view(4, 3)

    all_corners = []
    all_scores = []
    all_cells = []

    for b in range(B):
        score_map = cls_prob[b, 0]                 # (Hf, Wf)
        scores_flat = score_map.reshape(-1)        # (Hf*Wf,)

        topk_scores, topk_idx = torch.topk(scores_flat, k=K, dim=0, largest=True, sorted=True)

        corners_b = []
        cells_b = []

        for idx in topk_idx:
            idx = int(idx.item())
            i, j = divmod(idx, Wf)

            ap = aff_pred[b, :, i, j]
            ax, bx, cx, ay, by, cy = ap.unbind(0)

            if clamp_scale:
                # Match your current clamping convention
                ax = ax.clamp(min=0)
                ay = ay.clamp(min=0)

            row_x = torch.stack([ax, bx, cx])
            row_y = torch.stack([ay, by, cy])

            dx = base @ row_x
            dy = base @ row_y

            cx_img = (j + 0.5) * stride
            cy_img = (i + 0.5) * stride

            pts = torch.stack([
                cx_img + dx * stride,
                cy_img + dy * stride
            ], dim=1)  # (4,2)

            corners_b.append(pts)
            cells_b.append(torch.tensor([i, j], device=aff_pred.device, dtype=torch.long))

        all_corners.append(torch.stack(corners_b, dim=0))      # (K,4,2)
        all_scores.append(topk_scores)                         # (K,)
        all_cells.append(torch.stack(cells_b, dim=0))          # (K,2)

    corners = torch.stack(all_corners, dim=0)  # (B,K,4,2)
    scores = torch.stack(all_scores, dim=0)    # (B,K)
    cell_ij = torch.stack(all_cells, dim=0)    # (B,K,2)

    return corners, scores, cell_ij