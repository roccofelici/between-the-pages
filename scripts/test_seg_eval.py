#!/usr/bin/env python3
"""
Evaluate the automatic page segmentation (YOLO pipeline) against the manual
Label Studio annotations of the class "Image".

What it does
------------
1. Reads the Label Studio JSON export (rectangles in % of the image size) and
   converts them to pixel boxes using the real size of each jpg in --image-dir.
2. Runs your segmentation script (get_masks) on every annotated page
   (predictions are cached, so metrics can be recomputed with --reuse-predictions).
3. Computes, for the class "image" (class id 2 in the reference script):

   OBJECT LEVEL  (predicted class-2 boxes vs manual boxes)
     boxes are matched greedily by IoU; a match needs IoU >= threshold
     TP = matched pairs, FP = unmatched predictions, FN = unmatched manual boxes
     precision = TP/(TP+FP)   recall = TP/(TP+FN)   F1 = 2TP/(2TP+FP+FN)
     accuracy  = TP/(TP+FP+FN)   (there are no true negatives for objects)

   PIXEL LEVEL   (binary masks: image vs background; metrics as in
                  https://ilmonteux.github.io/2019/05/10/segmentation-metrics.html)
     IoU  = |A & B| / |A | B|          Dice = 2|A & B| / (|A| + |B|)
     plus pixel precision / recall / accuracy.
     Computed for two predictions:
       * "mask": the image mask produced by the pipeline (image model refinement)
       * "box" : the predicted class-2 boxes filled as rectangles
     Following the post, pages where the class is absent from both the manual
     and the predicted mask are left out of the per-page mean (IoU would be 0/0).
     The post's "drop the background class" advice is applied: IoU/Dice are
     reported for the image class only.

   Every number is given twice: "pooled" (counts summed over all pages, so big
   pages weigh more) and "macro" (mean of the per-page values).

Outputs (in --out-dir)
   per_image_metrics.csv, summary.csv, summary.json,
   predictions/<page>.npz (cache), overlays/<page>.jpg
   (green = manual boxes, red = predicted boxes, blue tint = predicted mask)

Example
python scripts/test_seg_eval.py --image-dir data/60_immagini_annotate/        --seg-script scripts/segmentation.py --out-dir eval_results
"""

import argparse
import copy
import glob
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_CLASS_ID = 2  # 0 text, 1 title, 2 image, 3 table (reference script)
GT_LABEL = "Image"  # label used in Label Studio
IOU_THRESHOLDS = [round(t, 2) for t in np.arange(0.5, 0.96, 0.05)]
REPORT_THRESHOLDS = (0.5, 0.75)
HASH_PREFIX = re.compile(
    r"^[0-9a-f]{8}-"
)  # Label Studio prefixes uploads with "<8 hex>-"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _div(a, b):
    return float(a) / float(b) if b else float("nan")


def _nanmean(values):
    vals = [v for v in values if v == v]
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- #
# ground truth
# --------------------------------------------------------------------------- #
def load_ground_truth(json_path):
    """Return {page_stem: {'boxes_pct': [[x, y, w, h], ...], 'orig_size': (w, h), 'task_id': id}}.

    Tasks without a (non-skipped) annotation are ignored. An annotation with no
    rectangles is kept: it means "this page has no image".
    """
    with open(json_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    gt = {}
    for task in tasks:
        anns = [
            a for a in task.get("annotations", []) if not a.get("was_cancelled")
        ]
        if not anns:
            continue
        ann = max(anns, key=lambda a: a.get("updated_at") or "")
        name = task.get("file_upload") or os.path.basename(
            task["data"]["image"]
        )
        stem = Path(HASH_PREFIX.sub("", name)).stem

        boxes, orig_size = [], None
        for r in ann.get("result", []):
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            if GT_LABEL not in v.get("rectanglelabels", []):
                continue
            boxes.append([v["x"], v["y"], v["width"], v["height"]])
            orig_size = (r["original_width"], r["original_height"])

        if stem in gt:
            print(
                f'[warn] duplicate annotated page "{stem}" (task {task["id"]}); keeping the last one'
            )
        gt[stem] = {
            "boxes_pct": boxes,
            "orig_size": orig_size,
            "task_id": task["id"],
        }
    return gt


def pct_to_xyxy(boxes_pct, w, h):
    out = []
    for x, y, bw, bh in boxes_pct:
        x1, x2 = sorted(
            (int(round(x / 100 * w)), int(round((x + bw) / 100 * w)))
        )
        y1, y2 = sorted(
            (int(round(y / 100 * h)), int(round((y + bh) / 100 * h)))
        )
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 > x1 and y2 > y1:
            out.append([x1, y1, x2, y2])
    return np.array(out, dtype=float).reshape(-1, 4)


def boxes_to_mask(boxes, shape):
    mask = np.zeros(shape, dtype=bool)
    for x1, y1, x2, y2 in np.asarray(boxes).reshape(-1, 4).astype(int):
        mask[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = True
    return mask


# --------------------------------------------------------------------------- #
# object-level metrics
# --------------------------------------------------------------------------- #
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(
        -1, 4
    )
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def detection_counts(ious, thr):
    """Greedy one-to-one matching (highest IoU first). Returns (tp, fp, fn)."""
    n_gt, n_pred = ious.shape
    pairs = sorted(
        (
            (ious[i, j], i, j)
            for i in range(n_gt)
            for j in range(n_pred)
            if ious[i, j] >= thr
        ),
        reverse=True,
    )
    used_g, used_p, tp = set(), set(), 0
    for _, i, j in pairs:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        tp += 1
    return tp, n_pred - tp, n_gt - tp


def detection_metrics(tp, fp, fn):
    return {
        "precision": _div(tp, tp + fp),
        "recall": _div(tp, tp + fn),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "accuracy": _div(tp, tp + fp + fn),
    }


# --------------------------------------------------------------------------- #
# pixel-level metrics
# --------------------------------------------------------------------------- #
def pixel_counts(gt_mask, pred_mask):
    tp = int(np.logical_and(gt_mask, pred_mask).sum())
    fp = int(np.logical_and(~gt_mask, pred_mask).sum())
    fn = int(np.logical_and(gt_mask, ~pred_mask).sum())
    tn = int(gt_mask.size - tp - fp - fn)
    return tp, fp, fn, tn


def pixel_metrics(tp, fp, fn, tn):
    """IoU / Dice of the image class (NaN if the class is absent from both masks)."""
    return {
        "iou": _div(tp, tp + fp + fn),
        "dice": _div(2 * tp, 2 * tp + fp + fn),  # == pixel-level F1
        "precision": _div(tp, tp + fp),
        "recall": _div(tp, tp + fn),
        "accuracy": _div(tp + tn, tp + fp + fn + tn),
    }


# --------------------------------------------------------------------------- #
# segmenter (wraps the reference script)
# --------------------------------------------------------------------------- #
class Segmenter:
    def __init__(
        self,
        seg_script,
        models_dir,
        general_name,
        image_name,
        conf_imgtab,
        conf_image,
    ):
        from ultralytics import (
            YOLO,
        )  # imported lazily: not needed when reusing cached predictions

        seg_script = os.path.abspath(seg_script)
        spec = importlib.util.spec_from_file_location(
            "page_segmenter", seg_script
        )
        self.seg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.seg)

        if (
            models_dir is None
        ):  # same layout as the reference script: <script_dir>/../models
            models_dir = os.path.join(
                os.path.dirname(os.path.dirname(seg_script)), "models"
            )
        self.general_model = YOLO(os.path.join(models_dir, general_name))
        self.image_model = YOLO(os.path.join(models_dir, image_name))

        self.flags = {"hist": False, "bz": False}
        self.configs = {
            "paratext": {
                "sz": 640,
                "conf": 0.25,
                "rm": True,
                "classes": [0, 1],
            },
            "imgtab": {
                "sz": 640,
                "conf": conf_imgtab,
                "rm": True,
                "classes": [2, 3],
            },
            "image": {
                "sz": 640,
                "conf": conf_image,
                "rm": True,
                "classes": [0],
            },
        }

    def predict(self, img):
        """Return (boxes Nx6 [x1,y1,x2,y2,conf,cls], bool mask of the image class)."""
        configs = copy.deepcopy(self.configs)
        res = self.seg.get_masks(
            img, self.general_model, self.image_model, self.flags, configs
        )
        if res["status"] == -1:  # same fallback as the reference script
            for c in configs.values():
                c["rm"] = False
            res = self.seg.get_masks(
                img, self.general_model, self.image_model, self.flags, configs
            )
        if res["status"] == -1:
            raise RuntimeError(
                "segmentation failed (get_masks returned status -1 twice)"
            )

        boxes = res["boxes"]
        boxes = (
            boxes.cpu().numpy() if hasattr(boxes, "cpu") else np.asarray(boxes)
        )
        boxes = boxes.reshape(-1, 6) if boxes.size else np.zeros((0, 6))
        return boxes, np.asarray(res["masks"][IMAGE_CLASS_ID]).astype(bool)


# --------------------------------------------------------------------------- #
# visualisation
# --------------------------------------------------------------------------- #
def save_overlay(img, gt_boxes, pred_boxes, pred_mask, path, max_side=1600):
    vis = img.copy()
    if pred_mask.any():
        tint = np.array([255, 0, 0], dtype=np.float32)  # BGR blue
        vis[pred_mask] = (0.7 * vis[pred_mask] + 0.3 * tint).astype(np.uint8)
    t = max(2, int(round(max(vis.shape[:2]) / 400)))
    for x1, y1, x2, y2 in gt_boxes.astype(int):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), t)
    for x1, y1, x2, y2 in pred_boxes[:, :4].astype(int):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), t)
    scale = max_side / max(vis.shape[:2])
    if scale < 1:
        vis = cv2.resize(
            vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    cv2.imwrite(str(path), vis)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--image-dir", required=True, help="folder with the page images (jpg)"
    )
    p.add_argument(
        "--gt-json",
        default=None,
        help="Label Studio JSON export (default: project-*.json inside --image-dir)",
    )
    p.add_argument(
        "--seg-script",
        default=None,
        help="path of the segmentation script (reference script)",
    )
    p.add_argument(
        "--models-dir", default=None, help="default: <seg-script dir>/../models"
    )
    p.add_argument("--general-model", default="e50_aug.pt")
    p.add_argument("--image-model", default="e100_img.pt")
    p.add_argument(
        "--conf-imgtab",
        type=float,
        default=0.35,
        help="confidence for image/table detection",
    )
    p.add_argument(
        "--conf-image",
        type=float,
        default=0.35,
        help="confidence for the image-mask model",
    )
    p.add_argument("--out-dir", default="eval_results")
    p.add_argument(
        "--reuse-predictions",
        action="store_true",
        help="use cached predictions in <out-dir>/predictions when present",
    )
    p.add_argument("--no-overlays", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    pred_dir, overlay_dir = out_dir / "predictions", out_dir / "overlays"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    gt_json = args.gt_json
    if gt_json is None:
        found = sorted(glob.glob(str(image_dir / "project-*.json")))
        if not found:
            sys.exit("No ground-truth JSON found: pass --gt-json")
        gt_json = found[-1]
    print(f"ground truth: {gt_json}")
    gt = load_ground_truth(gt_json)

    images = {}
    for p in sorted(image_dir.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            images.setdefault(p.stem, p)
    stems = [s for s in gt if s in images]
    for s in gt:
        if s not in images:
            print(f"[warn] annotated page without image in --image-dir: {s}")
    n_unannotated = len([s for s in images if s not in gt])
    print(
        f"{len(stems)} annotated pages found ({n_unannotated} images without annotation are skipped)"
    )
    if not stems:
        sys.exit(
            "Nothing to evaluate: file names in the JSON and in --image-dir do not match"
        )

    segmenter = None
    rows = []
    pooled_det = {thr: [0, 0, 0] for thr in IOU_THRESHOLDS}
    pooled_px = {"mask": [0, 0, 0, 0], "box": [0, 0, 0, 0]}

    for k, stem in enumerate(stems, 1):
        img = cv2.imread(str(images[stem]))
        if img is None:
            print(f"[warn] cannot read {images[stem]}")
            continue
        h, w = img.shape[:2]

        ow, oh = gt[stem]["orig_size"] or (None, None)
        if ow and abs((ow / oh) / (w / h) - 1) > 0.01:
            print(
                f"[warn] {stem}: aspect ratio of the annotated image ({ow}x{oh}) differs from {w}x{h}"
            )

        gt_boxes = pct_to_xyxy(gt[stem]["boxes_pct"], w, h)

        # ---- prediction (cached or computed) ----
        cache = pred_dir / f"{stem}.npz"
        if args.reuse_predictions and cache.exists():
            data = np.load(cache)
            pred_all, pred_mask = data["boxes"], data["mask"]
        else:
            if segmenter is None:
                if not args.seg_script:
                    sys.exit("--seg-script is required to run the segmentation")
                segmenter = Segmenter(
                    args.seg_script,
                    args.models_dir,
                    args.general_model,
                    args.image_model,
                    args.conf_imgtab,
                    args.conf_image,
                )
            pred_all, pred_mask = segmenter.predict(img)
            np.savez_compressed(cache, boxes=pred_all, mask=pred_mask)

        if pred_mask.shape != (h, w):
            pred_mask = cv2.resize(
                pred_mask.astype(np.uint8),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        pred_boxes = (
            pred_all[pred_all[:, 5] == IMAGE_CLASS_ID]
            if len(pred_all)
            else np.zeros((0, 6))
        )

        row = {"image": stem, "n_gt": len(gt_boxes), "n_pred": len(pred_boxes)}

        # ---- object level ----
        ious = iou_matrix(gt_boxes, pred_boxes[:, :4])
        for thr in IOU_THRESHOLDS:
            tp, fp, fn = detection_counts(ious, thr)
            pooled_det[thr] = [
                a + b for a, b in zip(pooled_det[thr], (tp, fp, fn))
            ]
            if thr in REPORT_THRESHOLDS:
                row.update({f"tp@{thr}": tp, f"fp@{thr}": fp, f"fn@{thr}": fn})
                row.update(
                    {
                        f"{m}@{thr}": v
                        for m, v in detection_metrics(tp, fp, fn).items()
                    }
                )

        # ---- pixel level ----
        gt_mask = boxes_to_mask(gt_boxes, (h, w))
        for name, pm in (
            ("mask", pred_mask),
            ("box", boxes_to_mask(pred_boxes[:, :4], (h, w))),
        ):
            counts = pixel_counts(gt_mask, pm)
            pooled_px[name] = [a + b for a, b in zip(pooled_px[name], counts)]
            row.update(
                {
                    f"{name}_{c}": v
                    for c, v in zip(("tp", "fp", "fn", "tn"), counts)
                }
            )
            row.update(
                {f"{name}_{m}": v for m, v in pixel_metrics(*counts).items()}
            )

        rows.append(row)
        if not args.no_overlays:
            save_overlay(
                img,
                gt_boxes,
                pred_boxes,
                pred_mask,
                overlay_dir / f"{stem}.jpg",
            )
        print(
            f'[{k}/{len(stems)}] {stem}: gt={row["n_gt"]} pred={row["n_pred"]} '
            f'F1@0.5={row["f1@0.5"]:.2f} mask IoU={row["mask_iou"]:.2f}'
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image_metrics.csv", index=False)

    # ---- summary ----
    summary = []
    for thr in REPORT_THRESHOLDS:
        pooled = detection_metrics(*pooled_det[thr])
        for m in ("precision", "recall", "f1", "accuracy"):
            summary.append(
                {
                    "level": "object",
                    "variant": f"IoU>={thr}",
                    "metric": m,
                    "pooled": pooled[m],
                    "macro": _nanmean(df[f"{m}@{thr}"]),
                }
            )
    f1_curve = [detection_metrics(*pooled_det[t])["f1"] for t in IOU_THRESHOLDS]
    summary.append(
        {
            "level": "object",
            "variant": "IoU 0.50:0.95",
            "metric": "f1 (mean of thresholds)",
            "pooled": _nanmean(f1_curve),
            "macro": float("nan"),
        }
    )
    for name in ("mask", "box"):
        pooled = pixel_metrics(*pooled_px[name])
        for m in ("iou", "dice", "precision", "recall", "accuracy"):
            summary.append(
                {
                    "level": "pixel",
                    "variant": name,
                    "metric": m,
                    "pooled": pooled[m],
                    "macro": _nanmean(df[f"{name}_{m}"]),
                }
            )
    sdf = pd.DataFrame(summary)
    sdf.to_csv(out_dir / "summary.csv", index=False)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_pages": len(df),
                "object_counts_pooled": {
                    str(t): dict(zip(("tp", "fp", "fn"), pooled_det[t]))
                    for t in REPORT_THRESHOLDS
                },
                "pixel_counts_pooled": {
                    n: dict(zip(("tp", "fp", "fn", "tn"), c))
                    for n, c in pooled_px.items()
                },
                "metrics": summary,
            },
            f,
            indent=4,
            ensure_ascii=False,
        )

    pd.set_option("display.width", 140)
    print(f'\n=== Summary over {len(df)} pages (class "image") ===')
    print(
        "pooled = counts summed over all pages, macro = mean of per-page values\n"
    )
    print(sdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nresults saved in {out_dir.resolve()}")
    return df, sdf


if __name__ == "__main__":
    main()
