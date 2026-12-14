"""Phase 5B controlled 3D CadQuery + VTK domain-randomized fine-tuning.

Preserves phase4b-hybrid/ and phase5-hybrid/ untouched; writes ml/checkpoints/phase5b-hybrid/.
Never touches frozen test_images/independent/external/ or ml/datasets/splits/test.jsonl.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import vtk
from vtkmodules.util import numpy_support

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "python-engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from cad.generators.components import build
from ml.datasets.loader import CLASSES, SEMANTICS
from ml.inference.recipe_adapter import recipe_from_parameters
from ml.models.parameter_registry import REGISTRY_VERSION
from ml.training.checkpoint import atomic_save, load_model
from ml.training.phase5_finetune import _textured_background


def _shape_to_polydata(shape) -> vtk.vtkPolyData:
    verts, tris = shape.tessellate(0.25)
    pts = vtk.vtkPoints()
    for v in verts:
        pts.InsertNextPoint(v.x, v.y, v.z)
    cells = vtk.vtkCellArray()
    for i, j, k in tris:
        cells.InsertNextCell(3)
        cells.InsertCellPoint(i)
        cells.InsertCellPoint(j)
        cells.InsertCellPoint(k)
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ComputePointNormalsOn()
    normals.SplittingOn()
    normals.SetFeatureAngle(35.0)
    normals.Update()
    return normals.GetOutput()


def _sample_cad_recipes(rng: np.random.Generator, n_per_cat: int) -> list[tuple[str, vtk.vtkPolyData]]:
    """Build diverse 3D CAD meshes across spur_gear, flange, bearing, and unknown distractors."""
    items: list[tuple[str, vtk.vtkPolyData]] = []
    for cat in ("flange", "bearing", "spur_gear", "unknown"):
        built = 0
        attempts = 0
        while built < n_per_cat and attempts < n_per_cat * 5:
            attempts += 1
            try:
                if cat == "flange":
                    sub = str(rng.choice(["plain", "hubbed", "raised_face"]))
                    od = float(rng.uniform(75.0, 140.0))
                    bore = od * float(rng.uniform(0.22, 0.42))
                    n_holes = int(rng.choice([4, 6, 8, 10, 12]))
                    pcd = od * float(rng.uniform(0.62, 0.78))
                    hd = min(od * 0.11, (pcd - bore) * 0.45, (od - pcd) * 0.45)
                    dims = {"outer_diameter": od, "bore_diameter": bore, "thickness": od * float(rng.uniform(0.08, 0.22)),
                            "pitch_circle_diameter": pcd, "hole_diameter": hd}
                    if sub == "hubbed":
                        dims["hub_diameter"] = bore + (pcd - hd - bore) * 0.6
                        dims["hub_height"] = dims["thickness"] * float(rng.uniform(0.4, 1.0))
                    elif sub == "raised_face":
                        dims["raised_face_diameter"] = bore + (pcd - hd - bore) * 0.65
                        dims["raised_face_height"] = dims["thickness"] * 0.2
                    rec, _ = recipe_from_parameters("flange", sub, dims, {"hole_count": n_holes})
                elif cat == "bearing":
                    od = float(rng.uniform(60.0, 120.0))
                    bore = od * float(rng.uniform(0.28, 0.46))
                    width = od * float(rng.uniform(0.18, 0.36))
                    inner_od = bore + (od - bore) * 0.26
                    outer_id = bore + (od - bore) * 0.74
                    pitch = 0.5 * (inner_od + outer_od)
                    ball_d = (outer_id - inner_od) * 0.72
                    n_balls = int(rng.integers(7, 13))
                    rec, _ = recipe_from_parameters("bearing", "open", {
                        "outer_diameter": od, "inner_diameter": bore, "width": width,
                        "inner_ring_od": inner_od, "outer_ring_id": outer_id,
                        "pitch_diameter": pitch, "rolling_element_diameter": ball_d,
                    }, {"rolling_element_count": n_balls})
                elif cat == "spur_gear":
                    sub = str(rng.choice(["standard", "keyway", "webbed", "hubbed"]))
                    od = float(rng.uniform(65.0, 130.0))
                    teeth = int(rng.integers(14, 38))
                    root_d = od * (teeth - 2.5) / (teeth + 2.0)
                    bore = root_d * float(rng.uniform(0.22, 0.42))
                    fw = od * float(rng.uniform(0.10, 0.24))
                    dims = {"outer_diameter": od, "bore_diameter": bore, "face_width": fw}
                    cnts = {"tooth_count": teeth}
                    if sub == "webbed":
                        n_web = int(rng.choice([4, 5, 6]))
                        wpcd = 0.5 * (bore + root_d)
                        dims["web_pitch_circle_diameter"] = wpcd
                        dims["hole_diameter"] = (root_d - bore) * 0.28
                        cnts["hole_count"] = n_web
                    elif sub == "hubbed":
                        dims["hub_diameter"] = bore + (root_d - bore) * 0.45
                        dims["hub_length"] = fw * 0.85
                    rec, _ = recipe_from_parameters("spur_gear", sub, dims, cnts, approximate_gear=True)
                else:
                    # unknown distractors (bracket / stepped_shaft / plate_with_holes)
                    kind = int(rng.integers(0, 3))
                    if kind == 0:
                        rec, _ = recipe_from_parameters("bracket", "L", {
                            "length": 90.0, "width": 55.0, "height": 70.0, "thickness": 10.0,
                            "hole_diameter": 10.0, "hole_centers[0].x": 15.0, "hole_centers[0].y": 0.0,
                        }, {"hole_count": 1})
                    elif kind == 1:
                        rec, _ = recipe_from_parameters("plate_with_holes", "rectangular", {
                            "length": 110.0, "width": 70.0, "thickness": 10.0, "hole_diameter": 10.0,
                            "hole_centers[0].x": -28.0, "hole_centers[0].y": 0.0,
                            "hole_centers[1].x": 28.0, "hole_centers[1].y": 0.0,
                        }, {"hole_count": 2})
                    else:
                        rec, _ = recipe_from_parameters("stepped_shaft", "two_stage", {
                            "total_length": 100.0,
                            "stage_lengths[0]": 45.0, "stage_lengths[1]": 55.0,
                            "stage_diameters[0]": 24.0, "stage_diameters[1]": 38.0,
                        }, {"stage_count": 2})
                shape = build(rec)
                poly = _shape_to_polydata(shape)
                items.append((cat, poly))
                built += 1
            except Exception:
                continue
    return items


class VTKRenderer:
    def __init__(self, size: int = 288):
        self.size = size
        self.rw = vtk.vtkRenderWindow()
        self.rw.SetOffScreenRendering(1)
        self.rw.SetSize(size, size)
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.0, 0.0, 0.0)
        self.rw.AddRenderer(self.ren)
        self.w2i = vtk.vtkWindowToImageFilter()
        self.w2i.SetInput(self.rw)
        self.w2i.SetInputBufferTypeToRGB()
        self.w2i.ReadFrontBufferOff()

    def render(self, poly: vtk.vtkPolyData, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        self.ren.RemoveAllViewProps()
        self.ren.RemoveAllLights()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        c_val = float(rng.uniform(0.35, 0.85))
        tint = rng.uniform(-0.08, 0.08, size=3)
        prop.SetColor(float(np.clip(c_val + tint[0], 0.2, 0.92)),
                      float(np.clip(c_val + tint[1], 0.2, 0.92)),
                      float(np.clip(c_val + tint[2], 0.2, 0.92)))
        prop.SetMetallic(float(rng.uniform(0.4, 0.9))) if hasattr(prop, "SetMetallic") else None
        prop.SetSpecular(float(rng.uniform(0.35, 0.85)))
        prop.SetSpecularPower(float(rng.uniform(15.0, 70.0)))
        prop.SetDiffuse(float(rng.uniform(0.55, 0.85)))
        prop.SetAmbient(float(rng.uniform(0.15, 0.35)))
        self.ren.AddActor(actor)

        # Randomized 3D directional lighting
        for _ in range(2):
            light = vtk.vtkLight()
            light.SetLightTypeToSceneLight()
            light.SetPosition(float(rng.uniform(-250, 250)), float(rng.uniform(-250, 250)), float(rng.uniform(120, 350)))
            light.SetIntensity(float(rng.uniform(0.5, 1.1)))
            self.ren.AddLight(light)

        bounds = poly.GetBounds()
        cx, cy, cz = 0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]), 0.5 * (bounds[4] + bounds[5])
        span = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4], 10.0)
        elev = math.radians(float(rng.uniform(22.0, 88.0)))  # oblique to top-down
        azim = math.radians(float(rng.uniform(0.0, 360.0)))
        dist = span * float(rng.uniform(1.85, 2.55))
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(cx, cy, cz)
        cam.SetPosition(cx + dist * math.cos(elev) * math.cos(azim),
                        cy + dist * math.cos(elev) * math.sin(azim),
                        cz + dist * math.sin(elev))
        up_ang = float(rng.uniform(0, 2 * np.pi))
        cam.SetViewUp(math.cos(up_ang), math.sin(up_ang), 0.15)
        cam.SetViewAngle(32.0)
        self.ren.ResetCameraClippingRange()

        self.rw.Render()
        self.w2i.Modified()
        self.w2i.Update()
        vtk_img = self.w2i.GetOutput()
        dims = vtk_img.GetDimensions()
        arr = numpy_support.vtk_to_numpy(vtk_img.GetPointData().GetScalars()).reshape(dims[1], dims[0], 3)
        fg = np.flipud(arr).copy()
        mask = np.any(fg > 4, axis=2)

        bg = _textured_background(self.size, self.size, rng)
        if rng.random() < 0.70:
            sx, sy = int(rng.integers(-10, 11)), int(rng.integers(4, 14))
            sh = cv2.GaussianBlur(np.roll(mask.astype(np.float32), (sy, sx), axis=(0, 1)), (13, 13), 4.0)
            bg = (bg.astype(np.float32) * (1.0 - 0.45 * sh[:, :, None])).astype(np.uint8)
        alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.6)[:, :, None]
        comp = np.clip(fg.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
        return comp, mask


class VTKRenderedDataset(Dataset):
    def __init__(self, samples: list[tuple[np.ndarray, np.ndarray, int]], res: int, crop_res: int, jitter: bool, seed: int):
        self.samples = samples
        self.res = res
        self.crop_res = crop_res
        self.jitter = jitter
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rgb, mask, cat_idx = self.samples[idx]
        h, w = rgb.shape[:2]
        ys, xs = np.where(mask)
        if len(xs):
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            side = int(math.ceil(max(x1 - x0, y1 - y0) / 0.85))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            if self.jitter:
                cx += int(self.rng.integers(-max(1, side // 14), max(2, side // 14)))
                cy += int(self.rng.integers(-max(1, side // 14), max(2, side // 14)))
            x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
            x1, y1 = min(w, x0 + side), min(h, y0 + side)
        else:
            x0, y0, x1, y1 = 0, 0, w, h

        def to_u8(img: np.ndarray, size: int) -> torch.Tensor:
            r = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            return torch.from_numpy(np.ascontiguousarray(r.transpose(2, 0, 1)))

        m_res = cv2.resize(mask.astype(np.uint8), (self.res // 2, self.res // 2), interpolation=cv2.INTER_NEAREST)
        return {
            "full": to_u8(rgb, self.res),
            "crop": to_u8(rgb[y0:y1, x0:x1], self.crop_res),
            "evidence": torch.zeros(12, dtype=torch.float32),
            "category": torch.tensor(cat_idx, dtype=torch.long),
            "object_mask": torch.from_numpy(m_res.astype(np.float32))[None],
        }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    rng = np.random.default_rng(202612149)
    print("Building 3D CAD meshes...", flush=True)
    train_meshes = _sample_cad_recipes(rng, n_per_cat=10)
    val_meshes = _sample_cad_recipes(rng, n_per_cat=3)

    renderer = VTKRenderer(size=288)
    train_samples: list[tuple[np.ndarray, np.ndarray, int]] = []
    val_samples: list[tuple[np.ndarray, np.ndarray, int]] = []
    for cat, poly in train_meshes:
        c_idx = CLASSES.index(cat)
        for _ in range(14):
            train_samples.append((*renderer.render(poly, rng), c_idx))
    for cat, poly in val_meshes:
        c_idx = CLASSES.index(cat)
        for _ in range(10):
            val_samples.append((*renderer.render(poly, rng), c_idx))
    renderer.rw.Finalize()
    del renderer, train_meshes, val_meshes
    gc.collect()
    print(f"Rendered {len(train_samples)} train and {len(val_samples)} val 3D VTK samples.", flush=True)

    base_path = ROOT / "ml/checkpoints/phase4b-hybrid/best.pt"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(base_path, dev)
    res = int(ck["config"].get("resolution", 256))
    crop_res = int(ck["config"].get("crop_resolution") or res)

    train_dl = DataLoader(VTKRenderedDataset(train_samples, res, crop_res, jitter=True, seed=11), batch_size=4, shuffle=True)
    val_dl = DataLoader(VTKRenderedDataset(val_samples, res, crop_res, jitter=False, seed=22), batch_size=4, shuffle=False)

    for p in model.parameters():
        p.requires_grad = False
    for mod in (model.encoder[-3:], model.shallow, model.middle, model.deep, model.pyramid, model.dense, model.neck, model.category):
        for p in mod.parameters():
            p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1.5e-4, weight_decay=1e-4)
    # Zero label smoothing so confident predictions do not inflate unknown abstentions
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.0)

    best_val_acc = -1.0
    out_dir = ROOT / "ml/checkpoints/phase5b-hybrid"
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    use_amp = dev.type == "cuda"
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    for epoch in range(1, 11):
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
                loss = l_cls + 0.55 * l_seg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0, foreach=False)
            opt.step()
            tr_loss += float(loss.item())
            del full, crop, ev, y_cat, y_mask, out, obj_logits, l_cls, l_seg, loss

        if dev.type == "cuda":
            torch.cuda.empty_cache()
        model.eval()
        correct = total = 0
        val_loss = 0.0
        with torch.inference_mode():
            for b in val_dl:
                full = (b["full"].to(dev).float() / 255.0 - mean_t) / std_t
                crop = (b["crop"].to(dev).float() / 255.0 - mean_t) / std_t
                ev = b["evidence"].to(dev)
                y_cat = b["category"].to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(full, crop, ev)
                    val_loss += float(ce_loss(out["category"], y_cat).item())
                pred = out["category"].argmax(dim=1)
                correct += int((pred == y_cat).sum().item())
                total += int(y_cat.numel())
                del full, crop, ev, y_cat, out, pred
        val_acc = correct / max(total, 1)
        rec = {"epoch": epoch, "train_loss": round(tr_loss / len(train_dl), 4), "val_loss": round(val_loss / len(val_dl), 4), "val_acc": round(val_acc, 4)}
        history.append(rec)
        print(rec, flush=True)
        gc.collect()

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            new_ck = dict(ck)
            new_ck["model"] = {k: v.cpu() for k, v in model.state_dict().items()}
            new_ck["phase5b_provenance"] = {
                "base_checkpoint": "ml/checkpoints/phase4b-hybrid/best.pt",
                "data": f"3D CadQuery+VTK domain-randomized renders ({len(train_samples)} train, {len(val_samples)} val)",
                "val_acc": val_acc,
                "epoch": epoch,
                "classes": CLASSES,
                "semantics": SEMANTICS,
                "registry_version": REGISTRY_VERSION,
            }
            atomic_save(new_ck, out_dir / "best.pt")
            atomic_save(new_ck, out_dir / "inference.pt")

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved phase5b-hybrid checkpoint with best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
