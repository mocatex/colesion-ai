"""`colesion calibrate <run>`: fit post-hoc calibration, OOD threshold, slice alerts, and twins.

Reads `<run>/export/classifier_outputs.parquet` and `<data_root>/tables/items.parquet`, then
writes into `<run>/export/` (or a custom `--out` directory):
  - `calibrated_cases.parquet`: study cases (`holdout` + `pool`) with calibrated probabilities,
    k-NN OOD distances, subgroup slice warnings, and Top-3 Pred / Top-3 Rival / Top-6 Nearest
    biopsy-verified reference twins from `fit`.
  - `metrics.json`: temperature, validation accuracy & balanced accuracy, raw/calibrated ECE,
    tau_95 threshold, and sensitive subgroup slices.
"""

import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf
from scipy.optimize import minimize

from colesion_ai.core.run import write_json
from colesion_ai.data.dataset import CLASSES

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

CLASS_FULL_NAMES = {
    "akiec": "Actinic Keratosis (akiec)",
    "bcc": "Basal Cell Carcinoma (bcc)",
    "bkl": "Benign Keratosis (bkl)",
    "df": "Dermatofibroma (df)",
    "mel": "Melanoma (mel)",
    "nv": "Melanocytic Nevus (nv)",
    "vasc": "Vascular Lesion (vasc)",
}
CLASS_INDICES = {c: i for i, c in enumerate(CLASSES)}


def load_env(env_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE `.env` file."""
    config: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                config[k.strip()] = v.strip().strip('"').strip("'")
    return config


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    e_z = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e_z / np.sum(e_z, axis=axis, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = predictions == labels
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(labels)
    if total == 0:
        return 0.0
    for i in range(n_bins):
        in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
        bin_size = int(np.sum(in_bin))
        if bin_size > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            ece += (bin_size / total) * abs(bin_acc - bin_conf)
    return float(ece)


def resolve_data_build_dir(ml_run_dir: Path, data_build_dir: Path | None = None) -> Path:
    """Resolve the dataset build root from argument, run `config.yaml`, or default `data/build`."""
    if data_build_dir is not None:
        return Path(data_build_dir).resolve()

    cfg_path = ml_run_dir / "config.yaml"
    if cfg_path.exists():
        cfg = OmegaConf.load(cfg_path)
        data_root = OmegaConf.select(cfg, "env.data_root")
        if data_root:
            p = Path(str(data_root))
            if p.is_absolute():
                return p.resolve()
            if (Path.cwd() / p).exists():
                return (Path.cwd() / p).resolve()
            return (REPO_ROOT / p).resolve()

    return (REPO_ROOT / "data" / "build").resolve()


def _write_parquet_atomic(df: pl.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.stem}_", suffix=".tmp", dir=str(out_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def calibrate(
    ml_run_dir: Path,
    data_build_dir: Path | None = None,
    out_dir: Path | None = None,
    *,
    k_nn: int = 10,
    slice_min_count: int = 20,
    slice_drop_threshold: float = 0.08,
) -> tuple[Path, Path]:
    """Run temperature scaling, OOD threshold calibration, slice checks, and twin indexing."""
    ml_run_dir = Path(ml_run_dir).resolve()
    data_root = resolve_data_build_dir(ml_run_dir, data_build_dir)
    target_dir = Path(out_dir).resolve() if out_dir is not None else (ml_run_dir / "export")
    target_dir.mkdir(parents=True, exist_ok=True)

    log.info("Using ML run: %s", ml_run_dir)
    log.info("Using dataset build: %s", data_root)

    parquet_path = ml_run_dir / "export" / "classifier_outputs.parquet"
    items_path = data_root / "tables" / "items.parquet"

    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing classifier outputs: {parquet_path}")
    if not items_path.exists():
        raise FileNotFoundError(f"Missing items metadata: {items_path}")

    df_ml = pl.read_parquet(parquet_path)
    df_items = pl.read_parquet(items_path)

    df = df_ml.join(
        df_items.select(
            [
                "image_id",
                "dx",
                "dx_idx",
                "dx_type",
                "age",
                "sex",
                "localization",
                "image_path",
                "n_raters",
                "h_entropy",
            ]
        ),
        on="image_id",
        how="inner",
    )
    log.info("Loaded %d merged records across all splits.", df.height)

    # 1. Temperature Scaling on Validation Split
    val_df = df.filter(pl.col("split") == "val")
    if val_df.height == 0:
        raise ValueError(f"Validation split is empty in {parquet_path}")

    val_logits = val_df.select([f"logit_{c}" for c in CLASSES]).to_numpy()
    val_labels = val_df["dx_idx"].to_numpy()

    def nll(t_param):
        temp = t_param[0]
        scaled = val_logits / temp
        probs = np.clip(softmax(scaled, axis=1), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(np.log(probs[np.arange(len(val_labels)), val_labels])))

    res = minimize(nll, x0=[1.0], bounds=[(0.05, 5.0)])
    optimal_t = float(res.x[0])

    val_raw_probs = softmax(val_logits, axis=1)
    val_cal_probs = softmax(val_logits / optimal_t, axis=1)

    val_preds_raw = np.argmax(val_logits, axis=1)
    val_acc = float(np.mean(val_preds_raw == val_labels))
    val_bal_acc = float(
        np.mean(
            [
                np.mean(val_preds_raw[val_labels == c_idx] == c_idx)
                for c_idx in range(len(CLASSES))
                if np.any(val_labels == c_idx)
            ]
        )
    )
    ece_raw = compute_ece(val_raw_probs, val_labels)
    ece_cal = compute_ece(val_cal_probs, val_labels)

    log.info("[Temperature Scaling] Optimal T: %.4f", optimal_t)
    log.info(
        "[Temperature Scaling] Val Acc: %.2f%%, Bal Acc: %.2f%%, ECE raw: %.4f -> calibrated: %.4f",
        val_acc * 100,
        val_bal_acc * 100,
        ece_raw,
        ece_cal,
    )

    # 2. OOD Calibration on 'fit' Embeddings
    fit_df = df.filter(pl.col("split") == "fit")
    if fit_df.height == 0:
        raise ValueError(f"Fit split is empty in {parquet_path}")

    fit_embs = np.vstack(fit_df["embedding"].to_numpy())
    val_embs = np.vstack(val_df["embedding"].to_numpy())

    k_eff = min(k_nn, len(fit_embs))
    val_dists: list[float] = []
    for i in range(0, len(val_embs), 250):
        batch = val_embs[i : i + 250]
        sims = batch @ fit_embs.T
        topk_sims = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        kth_sim = np.min(topk_sims, axis=1)
        val_dists.extend((1.0 - kth_sim).tolist())

    val_dists_arr = np.array(val_dists, dtype=np.float64)
    tau_95 = float(np.percentile(val_dists_arr, 95))
    mean_val_dist = float(np.mean(val_dists_arr))
    log.info("[OOD Gate] Mean %d-NN dist on val: %.4f, Tau_95: %.4f", k_eff, mean_val_dist, tau_95)

    # 3. Subgroup Slice Analysis on Validation Split
    val_correct = val_preds_raw == val_labels
    val_df = val_df.with_columns(correct=pl.Series(val_correct))

    slice_stats = (
        val_df.group_by("localization")
        .agg(count=pl.len(), acc=pl.col("correct").mean())
        .sort("acc")
    )

    sensitive_slices: dict[str, dict] = {}
    for row in slice_stats.iter_rows(named=True):
        loc = row["localization"]
        cnt = row["count"]
        acc = row["acc"]
        if loc and cnt >= slice_min_count and acc < (val_acc - slice_drop_threshold):
            sensitive_slices[loc] = {
                "acc": float(acc),
                "count": int(cnt),
                "drop": float(val_acc - acc),
                "message": (
                    f"Model accuracy at '{loc}' on validation data is {acc * 100:.1f}% "
                    f"vs. {val_acc * 100:.1f}% across all sites "
                    f"(-{(val_acc - acc) * 100:.1f} pp). Exercise caution with subtle lesions."
                ),
            }
            log.info(
                "[Subgroup Alert Triggered] Site '%s': %.1f%% vs baseline %.1f%%",
                loc,
                acc * 100,
                val_acc * 100,
            )

    # 4. Precedents / Reference Twins Pool (Fit & Histopathology Verified)
    histo_fit = fit_df.filter(pl.col("dx_type") == "histo")
    if histo_fit.height == 0:
        log.warning("[Twins Pool] No histopathologically verified cases in 'fit'; using all 'fit'.")
        histo_fit = fit_df
    log.info("[Twins Pool] %d reference cases in 'fit' pool.", histo_fit.height)

    histo_embs = np.vstack(histo_fit["embedding"].to_numpy())
    histo_dx = histo_fit["dx"].to_numpy()
    histo_ids = histo_fit["image_id"].to_list()
    class_indices = {c: np.where(histo_dx == c)[0] for c in CLASSES}

    # 5. Process Study Cases (holdout + pool)
    study_df = df.filter(pl.col("split").is_in(["holdout", "pool"]))
    log.info("Processing %d study cases (holdout + pool)...", study_df.height)

    pred_twin_ids_list, pred_twin_dxs_list, pred_twin_dists_list = [], [], []
    rival_twin_ids_list, rival_twin_dxs_list, rival_twin_dists_list = [], [], []
    nearest_twin_ids_list, nearest_twin_dxs_list, nearest_twin_dists_list = [], [], []

    top_twin_ids, top_twin_dists, top_twin_dxs = [], [], []
    rival_twin_ids, rival_twin_dists, rival_twin_dxs = [], [], []

    case_knn_dists: list[float] = []
    is_ood_flags: list[bool] = []
    margin_deltas: list[float] = []
    pred_classes, pred_full_names, rival_classes = [], [], []
    slice_warnings, slice_messages = [], []

    if study_df.height > 0:
        study_logits = study_df.select([f"logit_{c}" for c in CLASSES]).to_numpy()
        study_embs = np.vstack(study_df["embedding"].to_numpy())
        study_cal_probs = softmax(study_logits / optimal_t, axis=1)

        for i in range(0, len(study_embs), 200):
            batch = study_embs[i : i + 200]
            sims = batch @ fit_embs.T
            topk = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
            k_sim = np.min(topk, axis=1)
            dists = 1.0 - k_sim
            case_knn_dists.extend(dists.tolist())
            is_ood_flags.extend((dists > tau_95).tolist())

        localizations = study_df["localization"].to_list()
        for idx in range(len(study_df)):
            q = study_cal_probs[idx]
            sorted_indices = np.argsort(q)[::-1]
            top1_idx = int(sorted_indices[0])
            top2_idx = int(sorted_indices[1])

            top1_name = CLASSES[top1_idx]
            top2_name = CLASSES[top2_idx]
            delta = float(q[top1_idx] - q[top2_idx])

            pred_classes.append(top1_name)
            pred_full_names.append(CLASS_FULL_NAMES[top1_name])
            rival_classes.append(top2_name)
            margin_deltas.append(round(delta, 4))

            emb = study_embs[idx]

            # A) Top 3 Predicted Class Twins
            cand_top = class_indices.get(top1_name, np.array([]))
            if len(cand_top) > 0:
                top_sims = histo_embs[cand_top] @ emb
                best_rel_order = np.argsort(top_sims)[::-1][:3]
                best_abs = cand_top[best_rel_order]
                p_ids = [histo_ids[k] for k in best_abs]
                p_dxs = [top1_name] * len(p_ids)
                p_dists = [round(float(1.0 - top_sims[r]), 4) for r in best_rel_order]
                pred_twin_ids_list.append(p_ids)
                pred_twin_dxs_list.append(p_dxs)
                pred_twin_dists_list.append(p_dists)
                top_twin_ids.append(p_ids[0])
                top_twin_dxs.append(top1_name)
                top_twin_dists.append(p_dists[0])
            else:
                pred_twin_ids_list.append([])
                pred_twin_dxs_list.append([])
                pred_twin_dists_list.append([])
                top_twin_ids.append(None)
                top_twin_dxs.append(None)
                top_twin_dists.append(None)

            # B) Top 3 Rival Class Twins
            cand_riv = class_indices.get(top2_name, np.array([]))
            if len(cand_riv) > 0:
                riv_sims = histo_embs[cand_riv] @ emb
                best_rel_order_riv = np.argsort(riv_sims)[::-1][:3]
                best_abs_riv = cand_riv[best_rel_order_riv]
                r_ids = [histo_ids[k] for k in best_abs_riv]
                r_dxs = [top2_name] * len(r_ids)
                r_dists = [round(float(1.0 - riv_sims[r]), 4) for r in best_rel_order_riv]
                rival_twin_ids_list.append(r_ids)
                rival_twin_dxs_list.append(r_dxs)
                rival_twin_dists_list.append(r_dists)
                rival_twin_ids.append(r_ids[0])
                rival_twin_dxs.append(top2_name)
                rival_twin_dists.append(r_dists[0])
            else:
                rival_twin_ids_list.append([])
                rival_twin_dxs_list.append([])
                rival_twin_dists_list.append([])
                rival_twin_ids.append(None)
                rival_twin_dxs.append(None)
                rival_twin_dists.append(None)

            # C) Top 6 Nearest in Latent Space Overall
            all_sims = histo_embs @ emb
            top6_abs_order = np.argsort(all_sims)[::-1][:6]
            nearest_twin_ids_list.append([histo_ids[k] for k in top6_abs_order])
            nearest_twin_dxs_list.append([str(histo_dx[k]) for k in top6_abs_order])
            nearest_twin_dists_list.append(
                [round(float(1.0 - all_sims[k]), 4) for k in top6_abs_order]
            )

            loc = localizations[idx]
            if loc in sensitive_slices:
                slice_warnings.append(True)
                slice_messages.append(sensitive_slices[loc]["message"])
            else:
                slice_warnings.append(False)
                slice_messages.append(
                    "Standard subgroup performance within expected validation parameters."
                )

        prob_cols = {
            f"prob_{c}": study_cal_probs[:, i].astype(np.float32) for i, c in enumerate(CLASSES)
        }
    else:
        prob_cols = {f"prob_{c}": pl.Series([], dtype=pl.Float32) for c in CLASSES}

    out_df = study_df.select(
        [
            "image_id",
            "split",
            "dx",
            "dx_idx",
            "dx_type",
            "age",
            "sex",
            "localization",
            "image_path",
            "heatmap",
            "n_raters",
            "h_entropy",
        ]
    ).with_columns(
        **prob_cols,
        pred_class=pl.Series(pred_classes, dtype=pl.String),
        pred_full_name=pl.Series(pred_full_names, dtype=pl.String),
        rival_class=pl.Series(rival_classes, dtype=pl.String),
        margin_delta=pl.Series(margin_deltas, dtype=pl.Float64),
        knn_distance=pl.Series(np.round(case_knn_dists, 4), dtype=pl.Float64),
        is_ood=pl.Series(is_ood_flags, dtype=pl.Boolean),
        slice_warning=pl.Series(slice_warnings, dtype=pl.Boolean),
        slice_message=pl.Series(slice_messages, dtype=pl.String),
        top_twin_id=pl.Series(top_twin_ids, dtype=pl.String),
        top_twin_dx=pl.Series(top_twin_dxs, dtype=pl.String),
        top_twin_dist=pl.Series(top_twin_dists, dtype=pl.Float64),
        rival_twin_id=pl.Series(rival_twin_ids, dtype=pl.String),
        rival_twin_dx=pl.Series(rival_twin_dxs, dtype=pl.String),
        rival_twin_dist=pl.Series(rival_twin_dists, dtype=pl.Float64),
        pred_twin_ids=pl.Series(pred_twin_ids_list, dtype=pl.List(pl.String)),
        pred_twin_dxs=pl.Series(pred_twin_dxs_list, dtype=pl.List(pl.String)),
        pred_twin_dists=pl.Series(pred_twin_dists_list, dtype=pl.List(pl.Float64)),
        rival_twin_ids=pl.Series(rival_twin_ids_list, dtype=pl.List(pl.String)),
        rival_twin_dxs=pl.Series(rival_twin_dxs_list, dtype=pl.List(pl.String)),
        rival_twin_dists=pl.Series(rival_twin_dists_list, dtype=pl.List(pl.Float64)),
        nearest_twin_ids=pl.Series(nearest_twin_ids_list, dtype=pl.List(pl.String)),
        nearest_twin_dxs=pl.Series(nearest_twin_dxs_list, dtype=pl.List(pl.String)),
        nearest_twin_dists=pl.Series(nearest_twin_dists_list, dtype=pl.List(pl.Float64)),
    )

    out_parquet = target_dir / "calibrated_cases.parquet"
    _write_parquet_atomic(out_df, out_parquet)
    log.info(
        "Saved calibrated state: %s (%d rows, %.1f KB)",
        out_parquet,
        out_df.height,
        out_parquet.stat().st_size / 1024,
    )

    metrics = {
        "ml_run_dir": str(ml_run_dir),
        "data_build_dir": str(data_root),
        "temperature": optimal_t,
        "val_accuracy": val_acc,
        "val_bal_acc": val_bal_acc,
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "k_nn": k_eff,
        "tau_95": tau_95,
        "val_mean_knn_dist": mean_val_dist,
        "sensitive_slices": sensitive_slices,
        "num_study_cases": out_df.height,
        "num_holdout_cases": int((out_df["split"] == "holdout").sum()),
        "num_pool_cases": int((out_df["split"] == "pool").sum()),
        "num_ood_flagged": int(out_df["is_ood"].sum()),
    }
    out_metrics = target_dir / "metrics.json"
    write_json(out_metrics, metrics)
    log.info("Saved metrics summary to: %s", out_metrics)
    return out_parquet, out_metrics


def ensure_calibrated_state(ml_run_dir: Path, data_build_dir: Path) -> tuple[Path, Path]:
    """Return `(calibrated_cases.parquet, metrics.json)` in `<run>/export/`, calibrating if stale."""
    ml_run_dir = Path(ml_run_dir).resolve()
    data_root = Path(data_build_dir).resolve()
    export_dir = ml_run_dir / "export"
    cal_parquet = export_dir / "calibrated_cases.parquet"
    metrics_file = export_dir / "metrics.json"

    existing_metrics: dict = {}
    if metrics_file.exists():
        try:
            import json

            existing_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("Could not parse %s: %s", metrics_file, exc)

    needs_recal = (
        not cal_parquet.exists()
        or not metrics_file.exists()
        or existing_metrics.get("ml_run_dir") != str(ml_run_dir)
        or existing_metrics.get("data_build_dir") != str(data_root)
        or "val_bal_acc" not in existing_metrics
    )
    if needs_recal:
        log.info(
            "Calibrated state missing or mismatched for active ML run (%s). Running calibration...",
            ml_run_dir,
        )
        return calibrate(ml_run_dir, data_root)
    return cal_parquet, metrics_file


def calibrate_from_ui_env(ui_dir: Path) -> tuple[Path, Path]:
    """Resolve `ML_RUN_DIR` & `DATA_BUILD_DIR` from `<ui_dir>/.env` and calibrate into `<run>/export/`."""
    ui_dir = Path(ui_dir).resolve()
    env = load_env(ui_dir / ".env")
    ml_run = Path(env.get("ML_RUN_DIR", "../runs/clf-finetune-dinov2/2026-11-11_22-10-36_s42"))
    if not ml_run.is_absolute():
        ml_run = (ui_dir / ml_run).resolve()

    data_root = Path(env.get("DATA_BUILD_DIR", "../data/build"))
    if not data_root.is_absolute():
        data_root = (ui_dir / data_root).resolve()

    return calibrate(ml_run, data_root)
