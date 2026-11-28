import io
import json
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib import colormaps
from PIL import Image

from colesion_ai.calibrate import calibrate, compute_ece, ensure_calibrated_state, softmax
from colesion_ai.data.dataset import CLASSES
from colesion_ai.ui_common import build_case_record, render_turbo_heatmap_rgba


def _unit_vec(dim: int, hot_idx: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[hot_idx] = 1.0
    return v


def test_softmax_and_ece():
    logits = np.array([[4.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    probs = softmax(logits, axis=1)
    assert np.allclose(probs.sum(axis=1), 1.0)
    ece = compute_ece(probs, np.array([0, 1]))
    assert 0.0 <= ece < 0.05


def test_calibrate_end_to_end(tmp_path: Path):
    run_dir = tmp_path / "run"
    export_dir = run_dir / "export"
    export_dir.mkdir(parents=True)

    data_root = tmp_path / "data_build"
    (data_root / "tables").mkdir(parents=True)

    dim = 16
    rows_ml = []
    rows_items = []

    # 70 fit samples (10 per class, histo verified, clustered along class unit axes)
    for c_idx, cls_name in enumerate(CLASSES):
        for j in range(10):
            img_id = f"FIT_{cls_name}_{j}"
            emb = _unit_vec(dim, c_idx)
            logits = np.zeros(len(CLASSES), dtype=np.float32)
            logits[c_idx] = 4.0
            rows_ml.append((img_id, "fit", logits, emb, None))
            rows_items.append(
                (
                    img_id,
                    "fit",
                    cls_name,
                    c_idx,
                    "histo",
                    50,
                    "male",
                    "trunk",
                    f"images/{img_id}.jpg",
                    1,
                    0.0,
                )
            )

    # 30 val samples: 20 on "Head and neck" (all wrong -> triggers slice warning), 10 on "trunk" (all right)
    for i in range(30):
        img_id = f"VAL_{i}"
        is_head = i < 20
        true_idx = 0 if is_head else 1
        pred_idx = 1  # wrong for Head and neck, right for trunk
        emb = _unit_vec(dim, true_idx)
        logits = np.zeros(len(CLASSES), dtype=np.float32)
        logits[pred_idx] = 4.0
        rows_ml.append((img_id, "val", logits, emb, None))
        rows_items.append(
            (
                img_id,
                "val",
                CLASSES[true_idx],
                true_idx,
                "histo",
                45,
                "female",
                "Head and neck" if is_head else "trunk",
                f"images/{img_id}.jpg",
                1,
                0.0,
            )
        )

    # 2 holdout + 1 pool cases: one ID on Head and neck, one orthogonal OOD, one ID pool
    id_emb = _unit_vec(dim, 0)
    ood_emb = _unit_vec(dim, 15)  # orthogonal to all fit embeddings -> dist = 1.0 > tau_95
    study_specs = [
        ("HOLD_ID", "holdout", 0, id_emb, "Head and neck"),
        ("HOLD_OOD", "holdout", 1, ood_emb, "trunk"),
        ("POOL_ID", "pool", 2, _unit_vec(dim, 2), "trunk"),
    ]
    for img_id, split, c_idx, emb, loc in study_specs:
        logits = np.zeros(len(CLASSES), dtype=np.float32)
        logits[c_idx] = 3.0
        logits[(c_idx + 1) % len(CLASSES)] = 2.0
        rows_ml.append((img_id, split, logits, emb, f"heatmaps/{img_id}.png"))
        rows_items.append(
            (
                img_id,
                split,
                CLASSES[c_idx],
                c_idx,
                "histo",
                60,
                "male",
                loc,
                f"images/{img_id}.jpg",
                1,
                0.0,
            )
        )

    df_ml = pl.DataFrame(
        {
            "image_id": [r[0] for r in rows_ml],
            "split": [r[1] for r in rows_ml],
            **{f"logit_{c}": [float(r[2][i]) for r in rows_ml] for i, c in enumerate(CLASSES)},
            "embedding": [r[3].tolist() for r in rows_ml],
            "heatmap": [r[4] for r in rows_ml],
        }
    )
    df_ml.write_parquet(export_dir / "classifier_outputs.parquet")

    df_items = pl.DataFrame(
        rows_items,
        schema=[
            "image_id",
            "split",
            "dx",
            "dx_idx",
            "dx_type",
            "age",
            "sex",
            "localization",
            "image_path",
            "n_raters",
            "h_entropy",
        ],
        orient="row",
    )
    df_items.write_parquet(data_root / "tables" / "items.parquet")

    out_parquet, out_metrics = calibrate(run_dir, data_root)
    assert out_parquet == export_dir / "calibrated_cases.parquet"
    assert out_metrics == export_dir / "metrics.json"
    assert out_parquet.exists() and out_metrics.exists()

    metrics = json.loads(out_metrics.read_text())
    assert metrics["num_study_cases"] == 3
    assert metrics["num_holdout_cases"] == 2
    assert metrics["num_pool_cases"] == 1
    assert metrics["num_ood_flagged"] == 1
    assert "Head and neck" in metrics["sensitive_slices"]
    assert 0.05 <= metrics["temperature"] <= 5.0

    cal_df = pl.read_parquet(out_parquet)
    by_id = {r["image_id"]: r for r in cal_df.iter_rows(named=True)}

    assert by_id["HOLD_ID"]["is_ood"] is False
    assert by_id["HOLD_ID"]["slice_warning"] is True
    assert len(by_id["HOLD_ID"]["pred_twin_ids"]) == 3
    assert len(by_id["HOLD_ID"]["rival_twin_ids"]) == 3
    assert len(by_id["HOLD_ID"]["nearest_twin_ids"]) == 6

    assert by_id["HOLD_OOD"]["is_ood"] is True
    assert by_id["HOLD_OOD"]["slice_warning"] is False

    # ensure_calibrated_state reuses fresh cache without error
    p2, m2 = ensure_calibrated_state(run_dir, data_root)
    assert p2 == out_parquet and m2 == out_metrics

    # build_case_record honors include_nearest_on_ood flag
    ui_ood = build_case_record(
        by_id["HOLD_OOD"], metrics["temperature"], metrics["tau_95"], include_nearest_on_ood=False
    )
    eval_ood = build_case_record(
        by_id["HOLD_OOD"], metrics["temperature"], metrics["tau_95"], include_nearest_on_ood=True
    )
    assert ui_ood["precedents"] is None
    assert eval_ood["precedents"]["mode"] == "nearest_latent"
    assert len(eval_ood["precedents"]["nearest_latent"]) == 6


def test_render_turbo_heatmap_rgba_preserves_colors_and_alpha(tmp_path: Path):
    turbo = colormaps["turbo"]
    grad = np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :].repeat(16, axis=0)
    rgb = (turbo(grad)[..., :3] * 255).astype(np.uint8)
    hm_path = tmp_path / "hm.png"
    Image.fromarray(rgb, mode="RGB").save(hm_path)

    rgba_bytes = render_turbo_heatmap_rgba(hm_path)
    out = np.array(Image.open(io.BytesIO(rgba_bytes)).convert("RGBA"))
    assert out.shape == (16, 64, 4)
    # RGB channels must match the exported Turbo RGB values (not re-mapped via luminance!)
    assert np.array_equal(out[..., :3], rgb)
    # Cold end (x=0) should be transparent; hot end (x=-1) should be opaque
    assert out[0, 0, 3] == 0
    assert out[0, -1, 3] > 180
