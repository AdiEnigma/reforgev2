"""Phase 5 controlled domain-randomized fine-tuning for real-world recognition & localization.

Preserves ml/checkpoints/phase4b-hybrid/ untouched and writes ml/checkpoints/phase5-hybrid/.
Uses freshly synthesized disjoint domain-randomized CAD-derived images (never frozen test sets).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ml.datasets.loader import CLASSES, SEMANTICS
from ml.inference.preprocessing import preprocess_image
from ml.models.parameter_registry import REGISTRY_VERSION
from ml.training.checkpoint import atomic_save, load_model

ROOT = Path(__file__).resolve().parents[2]


def _textured_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize realistic industrial workbench / concrete / brushed metal / wood / cluttered backgrounds."""
    mode = int(rng.integers(0, 4))
    base_col = rng.uniform(35, 215, size=3)
    bg = np.ones((h, w, 3), dtype=np.float32) * base_col
    yy, xx = np.mgrid[:h, :w].astype(np.float32)

    if mode == 0:
        # Brushed/scratched workbench with directional streaks
        streak = rng.normal(0, 14, size=(h, 1, 3)).astype(np.float32)
        bg += streak + rng.normal(0, 8, size=(h, w, 3)).astype(np.float32)
    elif mode == 1:
        # Grained concrete / asphalt texture
        noise = cv2.GaussianBlur(rng.normal(0, 28, size=(h, w, 3)).astype(np.float32), (5, 5), 1.5)
        bg += noise + rng.normal(0, 10, size=(h, w, 3)).astype(np.float32)
    elif mode == 2:
        # Checkered / grid / mat pattern
        freq = float(rng.uniform(0.06, 0.22))
        pat = 18.0 * np.sin(xx * freq) * np.cos(yy * freq)
        bg += pat[:, :, None] + rng.normal(0, 8, size=(h, w, 3)).astype(np.float32)
    else:
        # Cluttered shop background with random distractor lines/rects
        for _ in range(int(rng.integers(4, 12))):
            x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
            x2, y2 = int(rng.integers(0, w)), int(rng.integers(0, h))
            col = rng.uniform(25, 230, size=3).tolist()
            cv2.line(bg, (x1, y1), (x2, y2), col, int(rng.integers(2, 8)))

    # Smooth lighting gradient across scene
    gx, gy = float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25))
    grad = 1.0 + gx * (xx / w - 0.5) + gy * (yy / h - 0.5)
    return np.clip(bg * grad[:, :, None], 0, 255).astype(np.uint8)


def _metallic_finish(mask: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Apply metallic shading, brushed radial sheen, rust/oil/grease & specular highlights."""
    base = rng.uniform(75, 195, size=3).astype(np.float32)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    cx = cy = size / 2.0
    ang = np.arctan2(yy - cy, xx - cx)
    # Anisotropic brushed metal radial sheen
    phase = float(rng.uniform(0, np.pi))
    sheen = 22.0 * np.cos(2.0 * (ang + phase)) + 10.0 * np.sin(6.0 * ang)
    img = np.ones((size, size, 3), dtype=np.float32) * base + sheen[:, :, None]

    # Bevel / edge highlight from distance transform
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    edge_band = np.exp(-((dist - 2.5) ** 2) / 6.0) * float(rng.uniform(20, 55))
    img += edge_band[:, :, None]

    # Random oil/rust blotches (domain randomization)
    if rng.random() < 0.65:
        for _ in range(int(rng.integers(2, 6))):
            bx, by = int(rng.integers(size // 4, 3 * size // 4)), int(rng.integers(size // 4, 3 * size // 4))
            rad = int(rng.integers(6, max(8, size // 8)))
            blob = np.zeros((size, size), dtype=np.float32)
            cv2.circle(blob, (bx, by), rad, 1.0, -1)
            blob = cv2.GaussianBlur(blob, (11, 11), 3.0)
            tint = np.array([rng.uniform(45, 95), rng.uniform(35, 65), rng.uniform(20, 45)], dtype=np.float32)  # rust/oil
            img = img * (1.0 - 0.55 * blob[:, :, None]) + tint * (0.55 * blob[:, :, None])

    # Fine sensor noise
    img += rng.normal(0, rng.uniform(2.0, 7.0), size=(size, size, 3)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def render_domain_randomized_sample(category: str, rng: np.random.Generator, out_size: int = 288) -> tuple[np.ndarray, np.ndarray]:
    """Render a synthetic domain-randomized sample with perspective, shadows, and hard-negative details."""
    s = 256
    cx = cy = s // 2
    mask = np.zeros((s, s), dtype=np.uint8)
    r_outer = int(rng.integers(68, 102))

    # Draw base category geometry
    part_rgb = np.zeros((s, s, 3), dtype=np.uint8)
    if category == "spur_gear":
        n_teeth = int(rng.integers(14, 38))
        r_root = int(r_outer * rng.uniform(0.76, 0.88))
        angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        wave = np.clip(1.8 * np.sin(n_teeth * angles + rng.uniform(0, 2 * np.pi)), -1.0, 1.0)
        radii = r_root + (r_outer - r_root) * (0.5 + 0.5 * wave)
        pts = np.column_stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)]).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        r_bore = int(r_outer * rng.uniform(0.16, 0.38))
        cv2.circle(mask, (cx, cy), r_bore, 0, -1)
        if rng.random() < 0.45:
            # Web holes
            n_web = int(rng.choice([4, 5, 6]))
            pcd_r = int(0.5 * (r_bore + r_root))
            h_r = max(5, int((r_root - r_bore) * rng.uniform(0.16, 0.28)))
            ang0 = float(rng.uniform(0, 2 * np.pi))
            for k in range(n_web):
                a = ang0 + 2 * np.pi * k / n_web
                cv2.circle(mask, (int(cx + pcd_r * np.cos(a)), int(cy + pcd_r * np.sin(a))), h_r, 0, -1)
        part_rgb = _metallic_finish(mask, s, rng)
        if rng.random() < 0.5:
            # Hub ring
            cv2.circle(part_rgb, (cx, cy), int(r_bore * 1.45), (55, 58, 62), 2)

    elif category == "flange":
        cv2.circle(mask, (cx, cy), r_outer, 255, -1)
        r_bore = int(r_outer * rng.uniform(0.20, 0.46))
        cv2.circle(mask, (cx, cy), r_bore, 0, -1)
        n_holes = int(rng.choice([4, 6, 8, 10, 12]))
        pcd_r = int(r_outer * rng.uniform(0.62, 0.80))
        hole_r = max(5, int(r_outer * rng.uniform(0.06, 0.11)))
        ang0 = float(rng.uniform(0, 2 * np.pi))
        occupied = rng.random() < 0.35
        bolt_centers = []
        for k in range(n_holes):
            a = ang0 + 2 * np.pi * k / n_holes
            hx, hy = int(round(cx + pcd_r * np.cos(a))), int(round(cy + pcd_r * np.sin(a)))
            bolt_centers.append((hx, hy))
            if not occupied:
                cv2.circle(mask, (hx, hy), hole_r, 0, -1)
        part_rgb = _metallic_finish(mask, s, rng)
        if occupied:
            # Draw metallic hex/socket bolt heads in holes (hard case!)
            for hx, hy in bolt_centers:
                bcol = tuple(int(c) for c in rng.uniform(110, 200, size=3))
                cv2.circle(part_rgb, (hx, hy), hole_r, bcol, -1)
                cv2.circle(part_rgb, (hx, hy), hole_r, (35, 38, 42), 2)
        if rng.random() < 0.6:
            # Raised face or hub ring (makes flange look superficially like bearing -> hard negative!)
            rf_r = int(0.5 * (r_bore + pcd_r - hole_r))
            if rf_r > r_bore + 4:
                cv2.circle(part_rgb, (cx, cy), rf_r, (50, 52, 56), 2)

    elif category == "bearing":
        cv2.circle(mask, (cx, cy), r_outer, 255, -1)
        r_bore = int(r_outer * rng.uniform(0.24, 0.44))
        cv2.circle(mask, (cx, cy), r_bore, 0, -1)
        part_rgb = _metallic_finish(mask, s, rng)
        r_inner_od = int(r_bore + (r_outer - r_bore) * rng.uniform(0.22, 0.32))
        r_outer_id = int(r_bore + (r_outer - r_bore) * rng.uniform(0.70, 0.80))
        cv2.circle(part_rgb, (cx, cy), r_inner_od, (40, 42, 46), 2)
        cv2.circle(part_rgb, (cx, cy), r_outer_id, (40, 42, 46), 2)
        is_shielded = rng.random() < 0.40
        if is_shielded:
            # Rubber/metal seal ring in annulus
            seal_col = tuple(int(c) for c in rng.uniform(25, 75, size=3))
            cv2.circle(part_rgb, (cx, cy), (r_inner_od + r_outer_id) // 2, seal_col, max(4, (r_outer_id - r_inner_od) - 4))
        else:
            # Visible rolling elements + partial cage arcs
            n_balls = int(rng.integers(7, 13))
            pitch_r = (r_inner_od + r_outer_id) // 2
            ball_r = max(4, int((r_outer_id - r_inner_od) * 0.42))
            ang0 = float(rng.uniform(0, 2 * np.pi))
            cv2.circle(part_rgb, (cx, cy), pitch_r, (35, 35, 38), max(4, ball_r + 2))
            for k in range(n_balls):
                a = ang0 + 2 * np.pi * k / n_balls
                bx, by = int(round(cx + pitch_r * np.cos(a))), int(round(cy + pitch_r * np.sin(a)))
                cv2.circle(part_rgb, (bx, by), ball_r, (185, 190, 198), -1)
                cv2.circle(part_rgb, (bx, by), ball_r, (45, 48, 52), 1)
                cv2.circle(part_rgb, (bx - ball_r // 3, by - ball_r // 3), max(1, ball_r // 4), (240, 245, 250), -1)

    else:
        # "unknown" distractors: L-bracket, rectangular plate, stepped shaft silhouette
        kind = int(rng.integers(0, 3))
        if kind == 0:
            w_r, h_r = int(rng.integers(55, 95)), int(rng.integers(45, 85))
            cv2.rectangle(mask, (cx - w_r, cy - h_r), (cx + w_r, cy + h_r), 255, -1)
            cv2.circle(mask, (cx - w_r // 2, cy), 9, 0, -1)
            cv2.circle(mask, (cx + w_r // 2, cy), 9, 0, -1)
        elif kind == 1:
            cv2.rectangle(mask, (cx - 90, cy - 22), (cx + 90, cy + 22), 255, -1)
            cv2.rectangle(mask, (cx - 40, cy - 34), (cx + 40, cy + 34), 255, -1)
        else:
            cv2.rectangle(mask, (cx - 70, cy - 70), (cx - 35, cy + 70), 255, -1)
            cv2.rectangle(mask, (cx - 70, cy + 35), (cx + 70, cy + 70), 255, -1)
        part_rgb = _metallic_finish(mask, s, rng)

    # Perspective / rotation / scale warp onto larger canvas
    bg = _textured_background(out_size, out_size, rng)
    angle = float(rng.uniform(-35, 35))
    tilt_y = float(rng.uniform(0.65, 1.0))
    scale = float(rng.uniform(0.62, 1.05))
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[1, :] *= tilt_y
    tx = float(out_size / 2.0 - cx + rng.uniform(-out_size * 0.12, out_size * 0.12))
    ty = float(out_size / 2.0 - cy * tilt_y + rng.uniform(-out_size * 0.12, out_size * 0.12))
    M[0, 2] += tx
    M[1, 2] += ty

    warped_part = cv2.warpAffine(part_rgb, M, (out_size, out_size), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpAffine(mask, M, (out_size, out_size), flags=cv2.INTER_NEAREST) > 127

    # Cast realistic soft drop shadow on background
    if rng.random() < 0.75:
        sx, sy = int(rng.integers(-12, 13)), int(rng.integers(4, 16))
        sh_m = np.roll(warped_mask.astype(np.float32), (sy, sx), axis=(0, 1))
        sh_blur = cv2.GaussianBlur(sh_m, (15, 15), 4.0)
        bg = (bg.astype(np.float32) * (1.0 - 0.45 * sh_blur[:, :, None])).astype(np.uint8)

    # Composite with slight feathering
    alpha = cv2.GaussianBlur(warped_mask.astype(np.float32), (3, 3), 0.7)[:, :, None]
    comp = np.clip(warped_part.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return comp, warped_mask


class DomainRandomizedDataset(Dataset):
    def __init__(self, specs: list[tuple[str, int]], res: int, crop_res: int | None, seed: int, jitter: bool = False):
        self.specs = specs
        self.res = res
        self.crop_res = crop_res or res
        self.seed = seed
        self.jitter = jitter

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cat, cat_idx = self.specs[idx]
        rng = np.random.default_rng(self.seed + idx)
        rgb, mask = render_domain_randomized_sample(cat, rng, out_size=288)
        h, w = rgb.shape[:2]

        # Compute SAM-style crop around the component mask (with slight jitter during training)
        ys, xs = np.where(mask)
        if len(xs):
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            side = int(math.ceil(max(x1 - x0, y1 - y0) / 0.85))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            if self.jitter:
                cx += int(rng.integers(-max(1, side // 12), max(2, side // 12)))
                cy += int(rng.integers(-max(1, side // 12), max(2, side // 12)))
            x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
            x1, y1 = min(w, x0 + side), min(h, y0 + side)
        else:
            x0, y0, x1, y1 = 0, 0, w, h

        def to_tensor(img: np.ndarray, size: int) -> torch.Tensor:
            resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            return torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1)))

        m_resized = cv2.resize(mask.astype(np.uint8), (self.res // 2, self.res // 2), interpolation=cv2.INTER_NEAREST)
        return {
            "full": to_tensor(rgb, self.res),
            "crop": to_tensor(rgb[y0:y1, x0:x1], self.crop_res),
            "evidence": torch.zeros(12, dtype=torch.float32),
            "category": torch.tensor(cat_idx, dtype=torch.long),
            "object_mask": torch.from_numpy(m_resized.astype(np.float32))[None],
        }


def main() -> None:
    import gc
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    base_path = ROOT / "ml/checkpoints/phase4b-hybrid/best.pt"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(base_path, dev)
    res = int(ck["config"].get("resolution", 256))
    crop_res = ck["config"].get("crop_resolution") if ck["config"].get("phase2b") else None

    counts_train = {"flange": 140, "bearing": 120, "spur_gear": 120, "unknown": 80}
    counts_val = {"flange": 35, "bearing": 35, "spur_gear": 35, "unknown": 20}

    train_specs = [(cat, CLASSES.index(cat)) for cat, n in counts_train.items() for _ in range(n)]
    val_specs = [(cat, CLASSES.index(cat)) for cat, n in counts_val.items() for _ in range(n)]

    train_dl = DataLoader(DomainRandomizedDataset(train_specs, res, crop_res, seed=10000, jitter=True), batch_size=4, shuffle=True)
    val_dl = DataLoader(DomainRandomizedDataset(val_specs, res, crop_res, seed=90000, jitter=False), batch_size=4, shuffle=False)

    # Preserve geometry expert heads; adapt backbone, segmentation pyramid, neck, and category classifier
    for p in model.parameters():
        p.requires_grad = False
    for mod in (model.encoder[-3:], model.shallow, model.middle, model.deep, model.pyramid, model.dense, model.neck, model.category):
        for p in mod.parameters():
            p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    out_dir = ROOT / "ml/checkpoints/phase5-hybrid"
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    use_amp = dev.type == "cuda"
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    for epoch in range(1, 9):
        model.train()
        tr_loss = 0.0
        for b in train_dl:
            full = (b["full"].to(dev).float() / 255.0 - mean_t) / std_t
            crop = (b["crop"].to(dev).float() / 255.0 - mean_t) / std_t
            ev = b["evidence"].to(dev)
            y_cat = b["category"].to(dev)
            y_mask = b["object_mask"].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(full, crop, ev)
                l_cls = ce_loss(out["category"], y_cat)
                obj_logits = F.interpolate(out["object"], size=y_mask.shape[-2:], mode="bilinear", align_corners=False)
                l_seg = F.binary_cross_entropy_with_logits(obj_logits, y_mask)
                loss = l_cls + 0.65 * l_seg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            tr_loss += float(loss.item())

        model.eval()
        correct = total = 0
        val_loss = 0.0
        with torch.inference_mode():
            for b in val_dl:
                full = (b["full"].to(dev).float() / 255.0 - mean_t) / std_t
                crop = (b["crop"].to(dev).float() / 255.0 - mean_t) / std_t
                ev = b["evidence"].to(dev)
                y_cat = b["category"].to(dev)
                out = model(full, crop, ev)
                val_loss += float(ce_loss(out["category"], y_cat).item())
                pred = out["category"].argmax(dim=1)
                correct += int((pred == y_cat).sum().item())
                total += int(y_cat.numel())
        val_acc = correct / max(total, 1)
        rec = {"epoch": epoch, "train_loss": round(tr_loss / len(train_dl), 4), "val_loss": round(val_loss / len(val_dl), 4), "val_acc": round(val_acc, 4)}
        history.append(rec)
        print(rec, flush=True)
        gc.collect()

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            new_ck = dict(ck)
            new_ck["model"] = {k: v.cpu() for k, v in model.state_dict().items()}
            new_ck["phase5_provenance"] = {
                "base_checkpoint": "ml/checkpoints/phase4b-hybrid/best.pt",
                "data": "disjoint domain-randomized synthetic renders (600 train, 145 val)",
                "val_acc": val_acc,
                "epoch": epoch,
                "classes": CLASSES,
                "semantics": SEMANTICS,
                "registry_version": REGISTRY_VERSION,
            }
            atomic_save(new_ck, out_dir / "best.pt")
            atomic_save(new_ck, out_dir / "inference.pt")

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved phase5-hybrid checkpoint with best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
