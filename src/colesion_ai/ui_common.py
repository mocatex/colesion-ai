"""Shared lightweight helpers for `ui/server.py` and `ui-eval/server.py`.

Avoids importing PyTorch so dashboard webservers start instantaneously.
"""

import io
from pathlib import Path

import numpy as np
from matplotlib import cm
from PIL import Image

from colesion_ai.calibrate import CLASS_FULL_NAMES, CLASS_INDICES
from colesion_ai.data.dataset import CLASSES


def build_turbo_alpha_lut() -> np.ndarray:
    """32x32x32 RGB -> Alpha lookup table inverting Matplotlib's `turbo` colormap."""
    turbo_cmap = cm.turbo(np.linspace(0, 1, 256))[:, :3] * 255.0
    grid = np.stack(
        np.meshgrid(
            np.linspace(0, 255, 32),
            np.linspace(0, 255, 32),
            np.linspace(0, 255, 32),
            indexing="ij",
        ),
        axis=-1,
    )
    flat_grid = grid.reshape(-1, 3)
    dists = np.sum((flat_grid[:, None, :] - turbo_cmap[None, :, :]) ** 2, axis=-1)
    v = np.argmin(dists, axis=-1) / 255.0
    alpha = (np.clip((v - 0.12) / 0.88, 0, 1) ** 1.2 * 216).astype(np.uint8)
    return alpha.reshape(32, 32, 32)


TURBO_ALPHA_LUT = build_turbo_alpha_lut()


def render_turbo_heatmap_rgba(hm_path: Path) -> bytes:
    """Convert an exported Turbo-RGB Grad-CAM PNG into a transparent RGBA PNG using `TURBO_ALPHA_LUT`."""
    with Image.open(hm_path) as im:
        rgb_arr = np.array(im.convert("RGB"), dtype=np.uint8)

    alpha = TURBO_ALPHA_LUT[rgb_arr[..., 0] >> 3, rgb_arr[..., 1] >> 3, rgb_arr[..., 2] >> 3]
    rgba_arr = np.dstack([rgb_arr, alpha])

    buf = io.BytesIO()
    Image.fromarray(rgba_arr, "RGBA").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def make_twin_record(t_id: str, t_dx: str, t_dist: float) -> dict:
    """Format a reference twin with true cosine similarity `(1 - distance) * 100`."""
    dx_full = CLASS_FULL_NAMES.get(t_dx, t_dx)
    key_num = CLASS_INDICES.get(t_dx, -1) + 1
    dist_val = float(t_dist)
    cosine_sim = 1.0 - dist_val
    sim_pct = round(max(0.0, min(100.0, cosine_sim * 100.0)), 1)
    return {
        "case_id": f"REF-{t_id}",
        "isic_id": t_id,
        "diagnosis": dx_full,
        "dx_short": t_dx,
        "key_number": key_num,
        "distance": dist_val,
        "cosine_similarity": round(cosine_sim, 4),
        "similarity_pct": sim_pct,
        "confirmation": "Histopathology Biopsy Verified",
        "image": f"/api/image/{t_id}.jpg",
    }


def _make_twins_list(ids, dxs, dists) -> list[dict]:
    return [
        make_twin_record(i, d, dist)
        for i, d, dist in zip(ids or [], dxs or [], dists or [], strict=False)
    ]


def build_case_record(
    row: dict,
    temperature: float,
    tau_95: float,
    *,
    include_nearest_on_ood: bool = False,
) -> dict:
    """Convert one row from `calibrated_cases.parquet` into the frontend JSON schema."""
    img_id = row["image_id"]
    split = row["split"]
    gt_short = row["dx"]
    pred_short = row["pred_class"]
    margin = row["margin_delta"]
    is_ood = bool(row["is_ood"])
    slice_warn = bool(row["slice_warning"])

    if is_ood:
        sc_type = "ood"
    elif gt_short != pred_short:
        sc_type = "disagreement"
    elif margin < 0.20:
        sc_type = "rivalry"
    else:
        sc_type = "agreement"

    cal_probs = {c: round(float(row[f"prob_{c}"]), 4) for c in CLASSES}
    gt_full = CLASS_FULL_NAMES.get(gt_short, gt_short)
    pred_full = CLASS_FULL_NAMES.get(pred_short, pred_short)

    loc = row["localization"] or "Unspecified"
    age = row["age"] if row["age"] is not None else "--"
    sex = (row["sex"] or "Unspecified").capitalize()

    nearest_twins = _make_twins_list(
        row.get("nearest_twin_ids"), row.get("nearest_twin_dxs"), row.get("nearest_twin_dists")
    )

    if is_ood:
        if include_nearest_on_ood:
            precedents = {
                "mode": "nearest_latent",
                "top_match": None,
                "rival_match": None,
                "contrastive": {"predicted_twins": [], "rival_twins": []},
                "nearest_latent": nearest_twins,
            }
        else:
            precedents = None
    else:
        pred_twins = _make_twins_list(
            row.get("pred_twin_ids"), row.get("pred_twin_dxs"), row.get("pred_twin_dists")
        )
        rival_twins = _make_twins_list(
            row.get("rival_twin_ids"), row.get("rival_twin_dxs"), row.get("rival_twin_dists")
        )
        precedents = {
            "mode": "contrastive",
            "top_match": pred_twins[0] if pred_twins else None,
            "rival_match": rival_twins[0] if rival_twins else None,
            "contrastive": {"predicted_twins": pred_twins, "rival_twins": rival_twins},
            "nearest_latent": nearest_twins,
        }

    return {
        "id": f"CASE-{img_id}",
        "image_id": img_id,
        "split": split,
        "scenario_type": sc_type,
        "clinical_title": f"{split.upper()} Case // GT: {gt_full}",
        "patient": {
            "name": f"Specimen {img_id}",
            "age": age,
            "sex": sex,
            "anatomical_site": loc,
            "stain": "Dermoscopy",
        },
        "image": f"/api/image/{img_id}.jpg",
        "heatmap": f"/api/heatmap/{img_id}.png" if row["heatmap"] else None,
        "ground_truth": {
            "label_idx": CLASS_INDICES.get(gt_short, -1),
            "short_name": gt_short,
            "full_name": gt_full,
            "dx_type": row["dx_type"],
        },
        "ai_assessment": {
            "predicted_class": {
                "label_idx": CLASS_INDICES.get(pred_short, -1),
                "short_name": pred_short,
                "full_name": pred_full,
            },
            "calibrated_probabilities": cal_probs,
            "margin_delta": margin,
            "temperature": round(float(temperature), 4),
            "ood": {
                "is_ood": is_ood,
                "knn_distance": row["knn_distance"],
                "tau_95_threshold": round(float(tau_95), 4),
            },
            "slice_competence": {"warning": slice_warn, "message": row["slice_message"]},
        },
        "precedents": precedents,
    }
