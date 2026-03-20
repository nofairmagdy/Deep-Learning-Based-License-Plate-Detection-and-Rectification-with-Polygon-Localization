import os
import argparse
import random
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler

# Datasets / model
from dataset_json import WPODJsonDataset
from dataset_txt import WPODTxtDataset
from model import WPODNet
#from model_fpn_str8 import WPODNet
#from model_fpn_str16 import WPODNet

# Config (DIM is your input size; STRIDE is 16 unless you changed it)
from config import STRIDE, INPUT_DIM, PLATE_CH, shrink_alpha

# Loss (focal + scaled/normalized corner loss)
from losses import total_loss, probability_loss, loc_loss

# Decoding / metrics
from decoding import decode_affine_to_corners, BASE_GRID
from metrics import iou_polygon_cv2, jaccard_centroid_coefficient_cv2


def average_precision_from_pr(scores, tp_flags, num_gt: int):
    """Compute AP from confidence scores and TP/FP flags (single class)."""
    if num_gt <= 0:
        return 0.0
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    tp_flags = np.asarray(tp_flags, dtype=np.int32).reshape(-1)
    if scores.size == 0:
        return 0.0

    order = np.argsort(-scores)
    tp = tp_flags[order]
    fp = 1 - tp

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / (num_gt + 1e-8)
    precision = tp_cum / (tp_cum + fp_cum + 1e-8)

    # precision envelope
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap



# ---------------- EMA helper ----------------
class ModelEMA:
    """
    Exponential Moving Average of model parameters.
    - update() after each optimizer step
    - store()/copy_to()/restore() to evaluate with EMA weights
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = [p.detach().clone().float() for p in model.parameters() if p.requires_grad]
        self.collected = None

    @torch.no_grad()
    def update(self, model: nn.Module):
        if self.decay <= 0.0:
            return
        msd = [p for p in model.parameters() if p.requires_grad]
        for s, p in zip(self.shadow, msd):
            s.mul_(self.decay).add_(p.detach().float(), alpha=1.0 - self.decay)

    def store(self, model: nn.Module):
        self.collected = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        msd = [p for p in model.parameters() if p.requires_grad]
        for p, s in zip(msd, self.shadow):
            p.copy_(s.to(dtype=p.dtype, device=p.device))

    @torch.no_grad()
    def restore(self, model: nn.Module):
        if self.collected is None:
            return
        msd = [p for p in model.parameters() if p.requires_grad]
        for p, c in zip(msd, self.collected):
            p.copy_(c.to(dtype=p.dtype, device=p.device))
        self.collected = None


def seed_worker(worker_id: int):
    base_seed = 42
    random.seed(base_seed + worker_id)
    np.random.seed(base_seed + worker_id)


# ---------------- Data loaders (single root + split) ----------------
def build_loaders(args):
    """
    Create train/val loaders from a single dataset root.
    In tiny mode (--tiny N) we keep the first N indices; with --sameval we use the SAME
    subset for validation to make overfitting obvious.
    """
    if args.dataset == 'json':
        if not args.ann_dir:
            raise SystemExit('Please provide --ann_dir for dataset=json')
        full_aug   = WPODJsonDataset(args.images, args.ann_dir,
                                     augment=args.augment, dim=args.dim, stride=STRIDE,
                                     shrink_alpha=args.shrink_alpha, centroid_fallback=args.centroid_fallback)
        full_noaug = WPODJsonDataset(args.images, args.ann_dir,
                                     augment=False,      dim=args.dim, stride=STRIDE,
                                     shrink_alpha=args.shrink_alpha, centroid_fallback=args.centroid_fallback)
    else:
        full_aug   = WPODTxtDataset(args.images,
                                    augment=args.augment, dim=args.dim, stride=STRIDE,
                                    shrink_alpha=args.shrink_alpha, centroid_fallback=args.centroid_fallback)
        full_noaug = WPODTxtDataset(args.images,
                                    augment=False,        dim=args.dim, stride=STRIDE,
                                    shrink_alpha=args.shrink_alpha, centroid_fallback=args.centroid_fallback)

    N = len(full_aug)
    idxs = list(range(N))
    if args.tiny and args.tiny > 0:
        idxs = idxs[:args.tiny]

    random.shuffle(idxs)
    split = max(1, int(args.split * len(idxs)))
    train_idx = idxs[:split]
    val_idx   = idxs[split:]
    if args.sameval:
        val_idx = train_idx.copy()

    common = dict(batch_size=args.batch_size, pin_memory=True, num_workers=args.workers)
    if args.workers > 0:
        common.update(dict(prefetch_factor=4, persistent_workers=True, worker_init_fn=seed_worker))
    else:
        common.update(dict(persistent_workers=False))

    train_loader = DataLoader(Subset(full_aug, train_idx), shuffle=True,  **common)
    val_loader   = DataLoader(Subset(full_noaug, val_idx), shuffle=False, **common)
    return train_loader, val_loader


# ---------------- Checkpoint helpers ----------------
def _save_full_ckpt(path, epoch, model, optimizer, scheduler, scaler, ema, best_val, epochs_no_imp, args):
    state = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "ema_shadow": (ema.shadow if ema is not None else None),
        "ema_decay": (ema.decay if ema is not None else None),
        "best_val": float(best_val),
        "epochs_no_imp": int(epochs_no_imp),
        "args": vars(args),
    }
    torch.save(state, path)


def _load_full_ckpt_for_resume(path, model, optimizer, scheduler, scaler, ema, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if ema is not None and ckpt.get("ema_shadow") is not None:
        ema.shadow = [t.clone().float().to(device) for t in ckpt["ema_shadow"]]
        if ckpt.get("ema_decay") is not None:
            ema.decay = float(ckpt["ema_decay"])
    start_epoch   = int(ckpt.get("epoch", 0)) + 1
    best_val      = float(ckpt.get("best_val", float("inf")))
    epochs_no_imp = int(ckpt.get("epochs_no_imp", 0))
    return start_epoch, best_val, epochs_no_imp


def freeze_layers_by_prefix(model, prefix_list):
    """Freeze all layers that start with any prefix in prefix_list."""
    for name, param in model.named_parameters():
        if any(name.startswith(p) for p in prefix_list):
            param.requires_grad = False

def freeze_until_layer(model, target_prefix):
    """Freeze all layers UNTIL we reach target prefix."""
    freezing = True
    for name, param in model.named_parameters():
        if name.startswith(target_prefix):
            freezing = False
        param.requires_grad = False if freezing else True

def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


# ---------------- Main ----------------
def main():
    torch.backends.cudnn.benchmark = True
    # TF32 accel on Ampere+ (safe speedup for convnets)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    parser = argparse.ArgumentParser()
#    parser.add_argument('--images', required=False, default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\thi-dataset\filter\THI_new_trainingset")
#    parser.add_argument('--ann_dir', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\thi-dataset\filter\THI_new_trainingset_annotations")
    parser.add_argument('--images', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\CCPD\ccpd_base")
    parser.add_argument('--ann_dir', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\ccpd_annotations_base")    
    parser.add_argument('--dataset', choices=['json', 'txt'], default='json', help='Which dataset loader to use')
    parser.add_argument('--plate-ch', type=int, default=PLATE_CH, help='Index of plate class channel in logits')

    # plotting / scheduler
    parser.add_argument('--plot-curves', action='store_true', help='Save PNG loss curves (train/val)')
    parser.add_argument('--plot-dir', type=str, default='plots/THI_plots/ccpd_base_scratch_str16_lr0.0001', help='Directory to save curves')
    parser.add_argument('--plot-metrics', action='store_true', help='Also plot IoU/F1/JCC if available')
    parser.add_argument('--sched', choices=['cosine','plateau'], default='plateau', help='LR scheduler type')
    parser.add_argument('--warmup-epochs', type=int, default=3, help='Linear LR warmup epochs (cosine)')
    parser.add_argument('--eta-min', type=float, default=1e-6, help='Min LR for cosine')

    # core training
    parser.add_argument('--dim', type=int, default=INPUT_DIM)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr2', type=float, default=5e-5, help='Learning rate after unfreezing (phase 2)')
    parser.add_argument('--split', type=float, default=0.8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--patience', type=int, default=4, help='Early stopping patience on val loss')

    # EMA
    parser.add_argument('--ema-decay', type=float, default=0.999, help='EMA decay (0=off, 0.999 recommended)')
    parser.add_argument('--no-ema', action='store_true', help='Disable EMA tracking/evaluation')

    # I/O & resume
    parser.add_argument('--out', default='nofair_iwpod/checkpoints_refactored/New_ckp_dim208_st16_new_thi_split_test_folder/ckp_ccpd')
    parser.add_argument('--pretrained', default=r"")
    # ---- Transfer Learning Options ----
    parser.add_argument('--freeze-backbone', action='store_true',
                        help='Freeze first WPOD-Net backbone layers: backbone.0, backbone.1, backbone.2, backbone.3')
    parser.add_argument('--freeze-until', type=str, default='',
                        help='Freeze all layers until a layer name prefix is matched')
    parser.add_argument('--unfreeze-epoch', type=int, default=-1,
                        help='Epoch number at which to unfreeze all layers (for 2-phase fine-tuning)')
    parser.add_argument('--freeze-list', nargs='*', default=[],
                        help='Freeze layers by name list e.g. --freeze-list conv1 conv2')

    parser.add_argument('--resume', default='', help='path to FULL checkpoint to resume (last_full.pth)')

    # dataset extras
    parser.add_argument('--shrink-alpha', type=float, default=1, help='Polygon shrink factor (<=1); 1=no shrink')
    parser.add_argument('--centroid-fallback', action='store_true')

    # validation cadence & metrics
    parser.add_argument('--fast-val', action='store_true', help='Skip IoU/JCC to speed up validation')
    parser.add_argument('--metrics-every', type=int, default=1, help='Compute IoU/JCC every N validations')
    parser.add_argument('--val-every', type=int, default=1, help='Run validation every K epochs')

    # debug helpers
    parser.add_argument('--tiny', type=int, default=0, help='If >0, use only first N items (tiny overfit)')
    parser.add_argument('--sameval', action='store_true', help='Use exactly the same subset for validation')


    # paper-aligned detection metrics (validation)
    parser.add_argument('--det-thresh', type=float, default=0.5,
                        help='Detection score threshold on max plate probability per image.')
    parser.add_argument('--iou-thresh', type=float, default=0.5,
                        help='IoU threshold to count a detection as True Positive.')
    parser.add_argument('--save-best-by', type=str, default='loss',
                        choices=['loss', 'f1_iou50', 'hybrid'],
                        help='Criterion for saving the best checkpoint.')
    parser.add_argument('--hybrid-max-loss-gap', type=float, default=0.02,
                        help='Hybrid gate: allow saving by F1 only if val_loss <= best_val*(1+gap).')

    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    writer = SummaryWriter(log_dir=os.path.join('runs', 'wpodnet_refactor'))

    # ---------------- Dataloaders ----------------
    train_loader, val_loader = build_loaders(args)

    # ---------------- Model ----------------
    model = WPODNet().to(device, memory_format=torch.channels_last)
    if args.pretrained and os.path.exists(args.pretrained):
        state = torch.load(args.pretrained, map_location=device)
        model.load_state_dict(state.get('model_state_dict', state))
        print(f'Loaded weights from {args.pretrained}')


    # ------------------------
    # APPLY FREEZING OPTIONS
    # ------------------------

    # Option A: freeze backbone conv1–conv3
    if args.freeze_backbone:
        print("[INFO] Freezing backbone early layers: backbone.0, backbone.1, backbone.2, backbone.3")
        freeze_layers_by_prefix(model, ["backbone.0", "backbone.1", "backbone.2", "backbone.3"])


    # Option B: freeze until prefix
    if args.freeze_until:
        print(f"[INFO] Freezing all layers until: {args.freeze_until}")
        freeze_until_layer(model, args.freeze_until)

    # Option C: freeze custom list
    if args.freeze_list:
        print(f"[INFO] Freezing layers: {args.freeze_list}")
        freeze_layers_by_prefix(model, args.freeze_list)



    # ---------------- Optimizer / Scheduler / AMP ----------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0)

    if args.sched == 'plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)
    else:
        warmup_epochs = max(0, int(args.warmup_epochs))
        cosine_epochs = max(1, args.epochs - warmup_epochs)
        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs) if warmup_epochs > 0 else None
        cosine = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=args.eta_min)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]) if warmup else cosine

    scaler = GradScaler()

    # ---------------- EMA ----------------
    ema = None
    if not args.no_ema and args.ema_decay > 0.0:
        ema = ModelEMA(model, decay=args.ema_decay)

    # ---------------- Paths ----------------
    best_model_path = os.path.join(
        args.out,
        f"wpodnet_ccpd_base_st16_lr_{args.lr}_dim{args.dim}_{args.sched}{'_ema' if ((not args.no_ema) and args.ema_decay > 0) else ''}.pth") 
    last_full_path  = os.path.join(args.out, "last_full_ccpd_base_st16 (iou_0.5)_(0.8_val)_1e-4_.pth")
    interrupt_path  = os.path.join(args.out, "interrupt_full_ccpd_base_st16 (iou_0.5)_(0.8_val)_1e-4_.pth")

    # ---------------- Resume (full state) ----------------
    start_epoch   = 1
    best_val = float('inf')
    best_det_f1 = -1.0  # best validation IoU@0.5 F1 (paper-aligned)
    epochs_no_imp = 0
    train_losses, val_losses = [], []

    metric_history = {"iou": [], "jcc": [], "f1": [], "precision": [], "recall": [], "mse": [], "det_precision": [], "det_recall": [], "det_f1": [], "map50": [], "miou_matched": [], "match_rate": []}


    if args.resume and os.path.exists(args.resume):
        start_epoch, best_val, epochs_no_imp = _load_full_ckpt_for_resume(
            args.resume, model, optimizer, scheduler, scaler, ema, device
        )
        print(f"[RESUME] Loaded state from {args.resume} → start_epoch={start_epoch}, best_val={best_val:.6f}, no_imp={epochs_no_imp}")

    # ---------------- Training loop ----------------
    try:
        for epoch in range(start_epoch, args.epochs + 1):
           
        # ---- Two-phase unfreezing ----
            if args.unfreeze_epoch > 0 and epoch == args.unfreeze_epoch:
                print(f"[INFO] Unfreezing all layers at epoch {epoch}")
                unfreeze_all(model)


                # ----- Switch to the smaller LR for phase 2 -----
                for param_group in optimizer.param_groups:
                    param_group['lr'] = args.lr2

                print(f"[INFO] LR changed to {args.lr2} for phase 2 training")
            # 3) REINITIALIZE EMA to avoid shape mismatch
                # This is critical because model parameters have changed.
                # ----------------------------------------------
                if ema is not None:
                    ema = ModelEMA(model, decay=args.ema_decay)
                    print("[INFO] EMA reinitialized after unfreeze")

            # ===== TRAIN =====
            model.train()
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]", unit="batch")
            running = 0.0

            for batch in train_pbar:
                images = batch['image'].to(device, non_blocking=True, memory_format=torch.channels_last).float()
                y_true_cls     = batch['y_true_cls'].to(device, non_blocking=True)
                y_true_corners = batch['y_true_corners'].to(device, non_blocking=True)
                obj_mask       = batch['obj_mask'].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with autocast(device_type=device.type):
                    logits, affines = model(images)
                    loss, lp, ll = total_loss(logits, affines, y_true_cls, y_true_corners, obj_mask)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)

                running += float(loss.item())
                train_pbar.set_postfix(loss=float(loss.item()), lp=float(lp.item()), ll=float(ll.item()))

            avg_train = running / max(1, len(train_loader))
            train_losses.append(avg_train)
            writer.add_scalar('Loss/Train', avg_train, epoch)

            # ===== VAL =====
            do_val = (epoch % args.val_every == 0)
            if not do_val:
                print(f"[Epoch {epoch}] train={avg_train:.4f} (val skipped)")
                # still roll a resume checkpoint
                _save_full_ckpt(last_full_path, epoch, model, optimizer, scheduler, scaler, ema, best_val, epochs_no_imp, args)
                # cosine needs stepping each epoch; plateau steps on val
                if not isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step()
                continue

            model.eval()
            using_ema = (ema is not None)
            if using_ema:
                ema.store(model)
                ema.copy_to(model)

            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]  ", unit="batch")
            v_running = 0.0
            sum_iou = sum_jcc = 0.0
            count = 0
            tp = fp = fn = 0
            mse_sum = 0.0
            mse_count = 0

            # ---- Paper-aligned detection accumulators (IoU@0.5, AP/mAP@0.5) ----
            det_tp = det_fp = det_fn = 0
            det_iou_sum = 0.0
            det_match_count = 0
            det_total = 0
            ap_scores = []
            ap_tp_flags = []
            

            with torch.no_grad():
                for batch in val_pbar:
                    images = batch['image'].to(device, non_blocking=True, memory_format=torch.channels_last).float()
                    y_true_cls     = batch['y_true_cls'].to(device, non_blocking=True)
                    y_true_corners = batch['y_true_corners'].to(device, non_blocking=True)
                    obj_mask       = batch['obj_mask'].to(device, non_blocking=True)
                    gt_corners     = batch.get('keypoints', None)

                    with autocast(device_type=device.type):
                        logits, affines = model(images)
                        lp = probability_loss(logits, y_true_cls)
                        ll = loc_loss(affines, y_true_corners, obj_mask)
                        vloss = 0.5 * lp + 0.5 * ll

                    # --- Mean Squared Error (MSE) on decoded corners (positive cells only) ---
                        B, C6, Hf, Wf = affines.shape
                        base = BASE_GRID.to(affines.device).type_as(affines)
                        ax = affines[:, 0:3].clone()
                        ay = affines[:, 3:6].clone()
                        ax[:, :2].clamp_(min=0.0)
                        ay[:, :2].clamp_(min=0.0)

                        x_preds = (base * ax.unsqueeze(1)).sum(dim=2)   # (B,4,Hf,Wf)
                        y_preds = (base * ay.unsqueeze(1)).sum(dim=2)   # (B,4,Hf,Wf)
                        preds   = torch.stack([x_preds, y_preds], dim=2)  # (B,4,2,Hf,Wf)

                        mask = obj_mask.unsqueeze(1).unsqueeze(2)       # (B,1,1,Hf,Wf)
                        if mask.sum() > 0:
                            mse_batch = F.mse_loss(
                                preds * mask,
                                y_true_corners * mask,
                                reduction="sum"
                            )
                            mse_sum += float(mse_batch.item())
                            mse_count += int(mask.sum().item())


                    v_running += float(vloss.item())
                    val_pbar.set_postfix(loss=float(vloss.item()), lp=float(lp.item()), ll=float(ll.item()))

                    # ---- F1 (on plate class) ----
                    probs   = torch.softmax(logits, dim=1)
                    plate_p = probs[:, args.plate_ch, :, :]
                    preds   = (plate_p > 0.5).int()
                    targets_idx = y_true_cls[:, args.plate_ch, :, :].int()
                    tp += int(((preds == 1) & (targets_idx == 1)).sum())
                    fp += int(((preds == 1) & (targets_idx == 0)).sum())
                    fn += int(((preds == 0) & (targets_idx == 1)).sum())
                    # --- Confusion Matrix ---
                    TN = (targets_idx.numel() - (tp + fp + fn))   # background predicted correct

                    cm = np.array([
                        [tp, fp],
                        [fn, TN]
                    ], dtype=np.int32)


                    # ---- IoU/JCC (optional) ----
                    do_poly_metrics = (not args.fast_val) and (epoch % args.metrics_every == 0) and (gt_corners is not None)
                    if do_poly_metrics:
                        corners_pred = decode_affine_to_corners(affines, probs, STRIDE, plate_ch=args.plate_ch)
                        for cp, cg in zip(corners_pred.cpu().numpy(), gt_corners.numpy()):
                            sum_iou += iou_polygon_cv2(cp, cg)
                            sum_jcc += jaccard_centroid_coefficient_cv2(cp, cg)
                            count += 1

                    # ---- Paper-aligned detection metrics (IoU@0.5, mAP@0.5) ----
                    # One GT per image is assumed. We decode exactly one polygon per image.
                    if gt_corners is not None:
                        corners_pred = decode_affine_to_corners(affines, probs, STRIDE, plate_ch=args.plate_ch).cpu().numpy()
                        corners_gt   = gt_corners.cpu().numpy()

                        scores_b = plate_p.flatten(1).max(dim=1).values.detach().cpu().numpy()

                        for cp, cg, sc in zip(corners_pred, corners_gt, scores_b):
                            det_total += 1

                            iou_val = iou_polygon_cv2(cp, cg)
                            ap_scores.append(float(sc))
                            ap_tp_flags.append(1 if iou_val >= args.iou_thresh else 0)

                            if sc >= args.det_thresh:
                                if iou_val >= args.iou_thresh:
                                    det_tp += 1
                                    det_iou_sum += iou_val
                                    det_match_count += 1
                                else:
                                    det_fp += 1
                            else:
                                det_fn += 1

            avg_val = v_running / max(1, len(val_loader))
            if not np.isfinite(avg_val):
                avg_val = float('inf')
            val_losses.append(avg_val)
            mean_iou = (sum_iou / count) if ((not args.fast_val) and count > 0) else 0.0
            mean_iou = float(np.nan_to_num(mean_iou, nan=0.0, posinf=0.0, neginf=0.0))
            mean_jcc = (sum_jcc / count) if ((not args.fast_val) and count > 0) else 0.0
            mean_jcc = float(np.nan_to_num(mean_jcc, nan=0.0, posinf=0.0, neginf=0.0))

            # ---- Classification metrics ----
            precision = tp / (tp + fp + 1e-8)
            recall    = tp / (tp + fn + 1e-8)
            f1        = 2 * precision * recall / (precision + recall + 1e-8)

            # MSE über alle positiven Zellen (dekodierte Ecken)
            mse_epoch = mse_sum / (mse_count * 8) if mse_count > 0 else 0.0


            # ---- Paper-aligned detection metrics summary ----
            det_precision = det_tp / (det_tp + det_fp + 1e-8)
            det_recall    = det_tp / (det_tp + det_fn + 1e-8)
            det_f1        = 2.0 * det_precision * det_recall / (det_precision + det_recall + 1e-8)
            mean_iou_matched = det_iou_sum / det_match_count if det_match_count > 0 else 0.0
            match_rate       = det_tp / max(1, det_total)  # TP / images (1 GT per image)
            map50            = average_precision_from_pr(ap_scores, ap_tp_flags, det_total)

            # ---- TensorBoard logging ----
            writer.add_scalar('Metric/Precision', precision, epoch)
            writer.add_scalar('Metric/Recall',    recall,    epoch)
            writer.add_scalar('Metric/F1',        f1,        epoch)
            writer.add_scalar('Metric/MSE',       mse_epoch, epoch)
            writer.add_scalar('Metric/IoU',       mean_iou,  epoch)
            writer.add_scalar('Metric/JCC',       mean_jcc,  epoch)

            # Paper-aligned detection metrics
            writer.add_scalar('Det/Precision_IoU50', det_precision, epoch)
            writer.add_scalar('Det/Recall_IoU50',    det_recall,    epoch)
            writer.add_scalar('Det/F1_IoU50',        det_f1,        epoch)
            writer.add_scalar('Det/mIoU_matched',    mean_iou_matched, epoch)
            writer.add_scalar('Det/mAP50',           map50, epoch)
            writer.add_scalar('Det/match_rate',      match_rate, epoch)


            metric_history["precision"].append(precision)
            metric_history["recall"].append(recall)
            metric_history["f1"].append(f1)
            metric_history["mse"].append(mse_epoch)
            metric_history["iou"].append(mean_iou)
            metric_history["jcc"].append(mean_jcc)

            metric_history["det_precision"].append(det_precision)
            metric_history["det_recall"].append(det_recall)
            metric_history["det_f1"].append(det_f1)
            metric_history["map50"].append(map50)
            metric_history["miou_matched"].append(mean_iou_matched)
            metric_history["match_rate"].append(match_rate)


            # --- Confusion matrix visualization in TensorBoard ---
            fig, ax = plt.subplots(figsize=(3, 3))
            im = ax.imshow(cm, cmap="Blues")

            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Plate", "Pred Bg"])
            ax.set_yticklabels(["GT Plate", "GT Bg"])

            for i_ in range(2):
                for j_ in range(2):
                    ax.text(j_, i_, cm[i_, j_], ha="center", va="center", color="black")

            ax.set_title("Confusion Matrix")
            fig.tight_layout()
            writer.add_figure("ConfusionMatrix/epoch", fig, epoch)
            plt.close(fig)


            # ---- Console print ----
            if (not args.fast_val) and (epoch % args.metrics_every == 0):
                print(
                    f"[Epoch {epoch}] train={avg_train:.4f} val={avg_val:.4f} "
                    f"IoU={mean_iou:.4f} JCC={mean_jcc:.4f} "
                    f"AMSE={mse_epoch:.6f} "
                    f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}"
                )
            else:
                print(
                    f"[Epoch {epoch}] train={avg_train:.4f} val={avg_val:.4f} "
                    f"(IoU/JCC skipped) "
                    f"AMSE={mse_epoch:.6f} "
                    f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}"
                )

            # Paper-aligned (detection) metrics at IoU>=thr, score>=det_thr
            print(
                f"[Epoch {epoch}] "
                f"IoU@{args.iou_thresh:.2f}_P={det_precision:.4f} "
                f"IoU@{args.iou_thresh:.2f}_R={det_recall:.4f} "
                f"IoU@{args.iou_thresh:.2f}_F1={det_f1:.4f} "
                f"mAP@{args.iou_thresh:.2f}={map50:.4f} "
                f"mIoU_matched={mean_iou_matched:.4f} "
                f"match_rate={match_rate:.4f} "
                f"(det_thr={args.det_thresh:.2f})"
            )

            # prefer EMA weights when tracking best
            # prefer EMA weights when tracking best
            select_loss = avg_val
            select_det_f1 = det_f1

            if using_ema:
                ema.restore(model)  # restore original after val

            # Save rolling full-state for crash resume
            _save_full_ckpt(last_full_path, epoch, model, optimizer, scheduler, scaler, ema, best_val, epochs_no_imp, args)

            # ----- Best checkpoint (loss / f1@iou0.5 / hybrid) -----
            save_this_epoch = False

            if args.save_best_by == 'loss':
                if select_loss < best_val:
                    best_val = select_loss
                    epochs_no_imp = 0
                    save_this_epoch = True
                else:
                    epochs_no_imp += 1

            elif args.save_best_by == 'f1_iou50':
                if select_det_f1 > best_det_f1:
                    best_det_f1 = select_det_f1
                    epochs_no_imp = 0
                    save_this_epoch = True
                else:
                    epochs_no_imp += 1

            else:  # hybrid
                # Gate: do not accept a model whose loss is significantly worse than the best loss seen so far
                loss_gate_ok = (select_loss <= best_val * (1.0 + args.hybrid_max_loss_gap))

                # Always update best_val (for the gate), but saving is driven by det_f1 improvement
                if select_loss < best_val:
                    best_val = select_loss

                if (select_det_f1 > best_det_f1) and loss_gate_ok:
                    best_det_f1 = select_det_f1
                    epochs_no_imp = 0
                    save_this_epoch = True
                else:
                    epochs_no_imp += 1

            if save_this_epoch:
                if ema is not None:
                    ema.store(model); ema.copy_to(model)
                    torch.save({'model_state_dict': model.state_dict()}, best_model_path)
                    ema.restore(model)
                else:
                    torch.save({'model_state_dict': model.state_dict()}, best_model_path)
                print(f"💾 Saved best → {best_model_path} (by {args.save_best_by})")
            else:
                print(f"⚠️ No improvement for {epochs_no_imp} epochs (patience={args.patience})")

            # Scheduler step
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(avg_val)
            else:
                scheduler.step()

            # Early stopping
            if epochs_no_imp >= args.patience:
                print('⏹️ Early stopping triggered.')
                break

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Caught Ctrl+C — saving interrupt checkpoint...")
        _save_full_ckpt(interrupt_path, epoch, model, optimizer, scheduler, scaler, ema, best_val, epochs_no_imp, args)
        print(f"[INTERRUPT] Saved → {interrupt_path}")

        # Optional: loss curves
    if args.plot_curves:
        try:
            os.makedirs(args.plot_dir, exist_ok=True)
            xs = list(range(1, len(train_losses) + 1))
            plt.figure(figsize=(6, 4))
            plt.plot(xs, train_losses, label='train')
            if len(val_losses) == len(xs):
                plt.plot(xs, val_losses, label='val')
            plt.xlabel('epoch')
            plt.ylabel('loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            outp = os.path.join(args.plot_dir, "loss_curve.png")
            plt.savefig(outp, dpi=150)
            plt.close()
            print(f"[PLOT] Saved → {outp}")
        except Exception as e:
            print(f"[WARN] Plotting failed: {e}")

    # ==========================
    # EXTRA METRIC PNG PLOTS
    # ==========================
    if args.plot_metrics:
        print("[PLOT] Saving metric curves (IoU, JCC, F1, Precision, Recall, MSE)...")
        try:
            # Load metric curves from TensorBoard writer cache
            # (We tracked metrics per epoch manually → values stored here)
            epochs = list(range(1, len(train_losses) + 1))

            # Dictionary of metric arrays if they exist in the logger
            metric_dict = metric_history

            # SAVE EACH METRIC AS A PNG
            for name, values in metric_dict.items():
                if values is None:
                    continue  # metric not available

                plt.figure(figsize=(6, 4))
                plt.plot(epochs, values, label=name.upper())
                plt.xlabel("epoch")
                plt.ylabel(name.upper())
                plt.title(f"{name.upper()} over epochs")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                out_metric = os.path.join(args.plot_dir, f"{name}_curve.png")
                plt.savefig(out_metric, dpi=150)
                plt.close()
                print(f"[PLOT] Saved → {out_metric}")

        except Exception as e:
            print(f"[WARN] Metric plotting failed: {e}")



    writer.close()


if __name__ == '__main__':
    main()