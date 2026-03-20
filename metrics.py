import cv2
import numpy as np
from shapely.geometry import Polygon

def _to_xy4(pts):
    """
    Accept (4,2) or (2,4) -> return (4,2) float32.
    """
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape == (2, 4):
        pts = pts.T
    assert pts.shape == (4, 2), f"expected (4,2) or (2,4), got {pts.shape}"
    return pts

def _as_contour(pts_xy4):
    """
    (4,2) -> (4,1,2) float32 for OpenCV contour APIs.
    """
    return np.ascontiguousarray(pts_xy4.reshape(-1, 1, 2).astype(np.float32))

def _convexify(pts_xy4):
    """
    Ensure the 4 points form a proper convex polygon (fix 'scrambled order').
    - If your points are already in TL,TR,BR,BL order, this keeps them convex.
    - If they are crossed or shuffled, convexHull reorders them to a valid convex contour.
    """
    cnt = _as_contour(_to_xy4(pts_xy4))
    hull = cv2.convexHull(cnt, returnPoints=True)        # (M,1,2), M<=4
    hull = hull.reshape(-1, 2).astype(np.float32)        # (M,2)
    # If hull returns fewer than 4 points due to collinearity, IoU will still be well-defined.
    return _as_contour(hull)                              # (M,1,2)

def iou_polygon_cv2(pred_pts, gt_pts) -> float:
    """
    IoU between two convex polygons using cv2.intersectConvexConvex.
    pred_pts, gt_pts: (4,2) or (2,4) arrays (TL,TR,BR,BL order preferred).
    We 'convexify' to guard against scrambled order.
    """
    p = _convexify(pred_pts)
    g = _convexify(gt_pts)

    area_p = abs(cv2.contourArea(p))
    area_g = abs(cv2.contourArea(g))
    if area_p <= 0 or area_g <= 0:
        return 0.0

    inter_area, _ = cv2.intersectConvexConvex(p, g)
    if inter_area is None:
        inter_area = 0.0

    union = area_p + area_g - inter_area
    return float(inter_area / union) if union > 0 else 0.0

def jaccard_centroid_coefficient_cv2(pred_pts, gt_pts, sigma: float = 10.0) -> float:
    """
    JCC = IoU * exp(-||centroid_pred - centroid_gt||^2 / (2*sigma^2))
    Identical concept as your Shapely-based version, just without Shapely.
    """
    # use the same convexified points for centroid computation
    p = _to_xy4(pred_pts)
    g = _to_xy4(gt_pts)
    iou = iou_polygon_cv2(p, g)

    pc = np.mean(p, axis=0)
    gc = np.mean(g, axis=0)
    d  = np.linalg.norm(pc - gc)
    return float(iou * np.exp(-(d*d) / (2.0 * sigma * sigma)))