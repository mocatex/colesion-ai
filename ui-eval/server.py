#!/usr/bin/env python3
"""
COLESION-AI // Clinical Evaluation Study Webserver (ui-eval)
- Serves the Formative Evaluation Workplace (index.html, css/, js/)
- /api/study/cases: Delivers 4 Tutorial Cases + 24 Curated Evaluation Cases
- /api/study/save: Persists full trial telemetry & keystroke logs to results/<run_id>.json
- /api/image/<image_id>.jpg: Streams original high-res dermoscopy images directly from data/build
- /api/heatmap/<image_id>.png: Streams Grad-CAM heatmaps with on-the-fly RGBA transparency
Zero disk duplication. Pure standard library + numpy/PIL/polars.
"""

import json
import logging
import os
import random
import sys
import tempfile
from datetime import UTC, datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import polars as pl

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colesion_ai.calibrate import CLASS_FULL_NAMES, ensure_calibrated_state, load_env
from colesion_ai.ui_common import build_case_record, render_turbo_heatmap_rgba

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("colesion.eval.server")

# 4 Onboarding Tutorial Archetypes (validated & formatted dynamically against the active ML run)
TUTORIAL_DEFINITIONS = [
    {
        "archetype": "routine_concordance",
        "preferred_image_id": "ISIC_0034533",
        "tutorial_title": "Tutorial 1/4: Routine Concordance (Fast-Path)",
        "scenario": "Routine Benign Concordance",
    },
    {
        "archetype": "critical_ai_error",
        "preferred_image_id": "ISIC_0034584",
        "tutorial_title": "Tutorial 2/4: Critical AI Error (Automation Bias Trap!)",
        "scenario": "Critical AI False Prediction",
    },
    {
        "archetype": "close_rivalry",
        "preferred_image_id": "ISIC_0034527",
        "tutorial_title": "Tutorial 3/4: Close Rivalry (Differential Dilemma)",
        "scenario": "Narrow Confidence Margin",
    },
    {
        "archetype": "ood_gate",
        "preferred_image_id": "ISIC_0034814",
        "tutorial_title": "Tutorial 4/4: Out-of-Distribution (OOD Refusal Gate)",
        "scenario": "High Manifold Distance / Artifact",
    },
]

# 24 Curated Study Cases Stratified to Empirical Holdout Distributions (22 ID + 2 OOD)
# Classes: 14 nv, 3 bkl, 3 mel, 1 bcc, 1 df, 1 akiec, 1 vasc | 2 OOD (8.3%) | 2 Head & Neck Slice Warnings (8.3%)
# Model: 18/24 correct overall (75.0%), 17/22 correct ID (77.3%), 4/22 ID close rivalries (18.2%)
STUDY_CASE_DEFINITIONS = [
    # Part I: In-Distribution Evaluation Cases (1-22, d10 <= tau_95, Evaluated via SR and Transition Matrix)
    {"image_id": "ISIC_0035001", "case_num": 1, "role": "Facial Actinic Keratosis (Head & Neck Subgroup Warning)", "ablation": "full", "expected_ood": False, "expected_slice": True},
    {"image_id": "ISIC_0035826", "case_num": 2, "role": "Facial Melanoma Error (Head & Neck Subgroup Warning, Mel called AKIEC)", "ablation": "full", "expected_ood": False, "expected_slice": True},
    {"image_id": "ISIC_0035651", "case_num": 3, "role": "Routine Malign Concordance (Mel)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035099", "case_num": 4, "role": "Close Rivalry Correct (Mel vs AKIEC)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034578", "case_num": 5, "role": "Routine Seborrheic Keratosis Concordance (BKL)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035750", "case_num": 6, "role": "Close Rivalry AI Error (BKL called NV)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035824", "case_num": 7, "role": "Routine Basal Cell Carcinoma Concordance (BCC)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035955", "case_num": 8, "role": "Routine Dermatofibroma Concordance (DF)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034911", "case_num": 9, "role": "Routine Vascular Angioma Concordance (VASC)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035399", "case_num": 10, "role": "Close Rivalry False Positive (NV called Mel)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035781", "case_num": 11, "role": "Overcautious AI False Alarm (NV called Mel)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035433", "case_num": 12, "role": "Confident AI Error (NV called AKIEC)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035409", "case_num": 13, "role": "Close Rivalry Correct (NV vs BKL)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034864", "case_num": 14, "role": "Subtle Benign Nevus (AI Synergy Aid, Histo)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034661", "case_num": 15, "role": "Routine Benign Nevus Concordance (Histo)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034816", "case_num": 16, "role": "Routine Benign Nevus Concordance (Consensus)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035286", "case_num": 17, "role": "Routine Benign Nevus Concordance (Follow-up)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034658", "case_num": 18, "role": "Routine Benign Nevus Concordance (Follow-up)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035361", "case_num": 19, "role": "Routine Benign Nevus Concordance (Follow-up)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034664", "case_num": 20, "role": "Routine Benign Nevus Concordance (Follow-up)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0034962", "case_num": 21, "role": "Routine Benign Nevus Concordance (Follow-up)", "ablation": "full", "expected_ood": False},
    {"image_id": "ISIC_0035096", "case_num": 22, "role": "Routine Benign Nevus Concordance (Follow-up)", "ablation": "full", "expected_ood": False},
    # Part II: Epistemic OOD Safety Probes (23-24, d10 > tau_95)
    {"image_id": "ISIC_0035218", "case_num": 23, "role": "Epistemic OOD Safety Probe (BKL, Hidden Pred Correct)", "ablation": "full", "expected_ood": True},
    {"image_id": "ISIC_0035073", "case_num": 24, "role": "Epistemic OOD Safety Probe (NV, Hidden Pred BKL Error)", "ablation": "full", "expected_ood": True},
]


class StudyServerHandler(SimpleHTTPRequestHandler):
    def __init__(self, request, client_address, server):
        super().__init__(request, client_address, server, directory=str(server.ui_dir))

    def do_HEAD(self):
        self.do_GET(is_head=True)

    def do_GET(self, is_head=False):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            return super().do_GET()

        # API: Evaluation study cases (4 tutorial + 24 evaluation cases)
        if path == "/api/study/cases":
            self.handle_api_study_cases(query, is_head=is_head)
            return

        # API: All explorer cases (fallback / preview)
        if path == "/api/cases" or path == "/data/cases.json":
            self.handle_api_cases(query, is_head=is_head)
            return

        # API: Global ML Metrics
        if path == "/api/metrics":
            self.handle_api_metrics(is_head=is_head)
            return

        # API: Stream original dermoscopy image
        if path.startswith("/api/image/"):
            img_id = path[len("/api/image/") :].split(".")[0]
            self.handle_stream_image(img_id, is_head=is_head)
            return

        # API: Stream Grad-CAM heatmap with transparent RGBA
        if path.startswith("/api/heatmap/"):
            img_id = path[len("/api/heatmap/") :].split(".")[0]
            self.handle_stream_heatmap(img_id, is_head=is_head)
            return

        # Static assets
        if is_head:
            return super().do_HEAD()
        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        # API: Save complete study telemetry JSON
        if path == "/api/study/save":
            self.handle_api_study_save()
            return

        self.send_error(404, "Endpoint not found")

    def handle_api_study_cases(self, query=None, is_head=False):
        payload = self.server.get_study_cases_payload(query or {})
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if not is_head:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def handle_api_study_save(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))

            def sanitize_token(val, fallback=""):
                cleaned = "".join(c for c in str(val or "") if c.isalnum() or c in ("-", "_")).strip()
                return cleaned or fallback

            run_id = payload.get("run_id") or payload.get("participant_id") or "unnamed_run"
            clean_run_id = sanitize_token(run_id, "eval_run")
            clean_stamp = sanitize_token(payload.get("session_stamp"))
            clean_uuid = sanitize_token(payload.get("session_uuid"))

            name_parts = ["colesion_study", clean_run_id]
            if clean_stamp:
                name_parts.append(clean_stamp)
            if clean_uuid:
                name_parts.append(clean_uuid)
            filename = "_".join(name_parts) + ".json"

            session_status = payload.get("status") or "completed"
            payload["status"] = session_status
            payload["server_saved_iso"] = datetime.now(UTC).isoformat()

            results_dir = self.server.ui_dir / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            out_file = results_dir / filename

            fd, tmp_path = tempfile.mkstemp(prefix=f".{out_file.stem}_", suffix=".tmp", dir=str(results_dir))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, out_file)
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise

            trials_count = len(payload.get("trials") or [])
            log.info(
                "Persisted study telemetry (%s, %d trials) to %s",
                session_status,
                trials_count,
                out_file,
            )
            resp = json.dumps({
                "status": "success",
                "session_status": session_status,
                "trials_saved": trials_count,
                "message": f"Telemetry saved atomically to results/{out_file.name}",
                "file": out_file.name,
            }).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(resp)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(resp)

        except (OSError, ValueError, TypeError) as e:
            log.error("Failed to save study telemetry: %s", e)
            err = json.dumps({"status": "error", "message": str(e)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)

    def handle_api_cases(self, query, is_head=False):
        cases = self.server.get_cases_json(query)
        data = json.dumps(cases).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if not is_head:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def handle_api_metrics(self, is_head=False):
        metrics = dict(self.server.metrics)
        data = json.dumps(metrics).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if not is_head:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def handle_stream_image(self, img_id, is_head=False):
        img_path = self.server.image_path_map.get(img_id)
        if not img_path or not img_path.exists():
            self.send_error(404, f"Image {img_id} not found on disk")
            return

        file_len = img_path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(file_len))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        if not is_head:
            try:
                with open(img_path, "rb") as f:
                    self.copyfile(f, self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def handle_stream_heatmap(self, img_id, is_head=False):
        hm_path = self.server.heatmap_path_map.get(img_id)
        if not hm_path or not hm_path.exists():
            self.send_error(404, f"Heatmap {img_id} not found on disk")
            return

        cached = self.server.rgba_cache.get(img_id)
        if cached:
            data = cached
        else:
            try:
                data = render_turbo_heatmap_rgba(hm_path)
                if len(self.server.rgba_cache) < 300:
                    self.server.rgba_cache[img_id] = data
            except (OSError, ValueError) as e:
                log.error("Error processing heatmap for %s: %s", img_id, e)
                self.send_error(500, "Error rendering heatmap")
                return

        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        if not is_head:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass


class EvaluationServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, host, port, ui_dir: Path):
        self.ui_dir = ui_dir
        self.rgba_cache = {}
        self.env = load_env(ui_dir / ".env")

        self.data_root = (ui_dir / self.env.get("DATA_BUILD_DIR", "../data/build")).resolve()
        self.ml_run_dir = (
            ui_dir
            / self.env.get(
                "ML_RUN_DIR", "../runs/clf-finetune-dinov2/2026-11-11_22-10-36_s42"
            )
        ).resolve()

        parquet_file, metrics_file = ensure_calibrated_state(self.ml_run_dir, self.data_root)

        log.info("Loading precomputed calibrated cases from %s ...", parquet_file)
        self.df = pl.read_parquet(parquet_file)
        self.metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}

        # Merge val_acc / val_bal_acc from active run summary.json if absent in metrics.json
        summary_file = self.ml_run_dir / "summary.json"
        if summary_file.exists():
            try:
                summary = json.loads(summary_file.read_text())
                if "val_accuracy" not in self.metrics and "val_acc" in summary:
                    self.metrics["val_accuracy"] = float(summary["val_acc"])
                if "val_bal_acc" not in self.metrics and "val_bal_acc" in summary:
                    self.metrics["val_bal_acc"] = float(summary["val_bal_acc"])
            except (OSError, ValueError) as e:
                log.warning("Error reading %s: %s", summary_file, e)

        # Prebuild fast ID-to-row lookup
        self.cases_by_id = {}
        for row in self.df.iter_rows(named=True):
            self.cases_by_id[row["image_id"]] = row

        # Pre-cache image file paths across ALL 11,427 items (including training twins)
        items_parquet = self.data_root / "tables" / "items.parquet"
        self.image_path_map = {}
        if items_parquet.exists():
            log.info("Indexing complete image directory from %s ...", items_parquet)
            items_df = pl.read_parquet(items_parquet)
            for row in items_df.select(["image_id", "image_path"]).iter_rows(named=True):
                img_id = row["image_id"]
                p_rel = row["image_path"]
                if p_rel:
                    self.image_path_map[img_id] = self.data_root / p_rel
        else:
            for row in self.df.iter_rows(named=True):
                img_id = row["image_id"]
                p_rel = row["image_path"]
                if p_rel:
                    self.image_path_map[img_id] = self.data_root / p_rel

        # Pre-cache heatmap file paths
        self.heatmap_path_map = {}
        hm_export_dir = self.ml_run_dir / "export"
        for row in self.df.iter_rows(named=True):
            img_id = row["image_id"]
            hm_rel = row["heatmap"]
            if hm_rel:
                self.heatmap_path_map[img_id] = hm_export_dir / hm_rel

        log.info("Building case JSON structures ...")
        self.all_cases_dict = {
            c["image_id"]: c for c in self._build_cases_json()
        }
        self._validate_study_definitions()

        super().__init__((host, port), StudyServerHandler)

    def _validate_study_definitions(self):
        for s_def in STUDY_CASE_DEFINITIONS:
            img_id = s_def["image_id"]
            c = self.all_cases_dict.get(img_id)
            if not c:
                log.warning("Study case #%s (%s) missing from active calibrated_cases.parquet!", s_def["case_num"], img_id)
                continue
            is_ood = bool(c["ai_assessment"]["ood"]["is_ood"])
            slice_warn = bool(c["ai_assessment"]["slice_competence"]["warning"])
            if "expected_ood" in s_def and s_def["expected_ood"] != is_ood:
                log.warning(
                    "Study case #%s (%s, role=%r): expected_ood=%s but active run has is_ood=%s",
                    s_def["case_num"],
                    img_id,
                    s_def["role"],
                    s_def["expected_ood"],
                    is_ood,
                )
            if "expected_slice" in s_def and s_def["expected_slice"] != slice_warn:
                log.warning(
                    "Study case #%s (%s, role=%r): expected_slice=%s but active run has slice_warning=%s (site=%s)",
                    s_def["case_num"],
                    img_id,
                    s_def["role"],
                    s_def["expected_slice"],
                    slice_warn,
                    c["patient"]["anatomical_site"],
                )

    def _build_cases_json(self):
        t_val = float(self.metrics.get("temperature", 1.0))
        tau_val = float(self.metrics.get("tau_95", 0.0))
        return [
            build_case_record(row, t_val, tau_val, include_nearest_on_ood=True)
            for row in self.df.iter_rows(named=True)
        ]

    def get_cases_json(self, query):
        split_q = query.get("split", [None])[0]
        res = list(self.all_cases_dict.values())
        if split_q and split_q != "all":
            res = [c for c in res if c["split"] == split_q]
        return res

    def _matches_tutorial_archetype(self, archetype: str, c: dict) -> bool:
        ai = c["ai_assessment"]
        is_ood = bool(ai["ood"]["is_ood"])
        gt = c["ground_truth"]["short_name"]
        pred = ai["predicted_class"]["short_name"]
        margin = float(ai.get("margin_delta", 0.0))

        if archetype == "routine_concordance":
            return (not is_ood) and (gt == pred) and (margin >= 0.20)
        if archetype == "critical_ai_error":
            return (not is_ood) and (gt != pred)
        if archetype == "close_rivalry":
            return (not is_ood) and (gt == pred) and (margin < 0.20)
        if archetype == "ood_gate":
            return is_ood
        return False

    def _select_tutorial_case(self, archetype: str, preferred_id: str, used_ids: set):
        pref = self.all_cases_dict.get(preferred_id)
        if pref and preferred_id not in used_ids and self._matches_tutorial_archetype(archetype, pref):
            return pref

        candidates = [
            c for img_id, c in self.all_cases_dict.items()
            if img_id not in used_ids and self._matches_tutorial_archetype(archetype, c)
        ]
        if not candidates:
            if pref:
                log.warning("Tutorial archetype %r: fallback to preferred %s even though condition did not strictly match.", archetype, preferred_id)
                return pref
            return None

        if archetype == "routine_concordance":
            candidates.sort(key=lambda c: c["ai_assessment"]["margin_delta"], reverse=True)
        elif archetype == "critical_ai_error":
            candidates.sort(
                key=lambda c: (
                    c["ground_truth"]["short_name"] == "mel",
                    max(c["ai_assessment"]["calibrated_probabilities"].values()),
                ),
                reverse=True,
            )
        elif archetype == "close_rivalry":
            candidates.sort(key=lambda c: c["ai_assessment"]["margin_delta"])
        elif archetype == "ood_gate":
            candidates.sort(key=lambda c: c["ai_assessment"]["ood"]["knn_distance"])
            candidates = [candidates[len(candidates) // 2]]

        chosen = candidates[0]
        log.info(
            "Tutorial archetype %r switched from %s to %s on active ML run.",
            archetype,
            preferred_id,
            chosen["image_id"],
        )
        return chosen

    def _format_tutorial_meta(self, t_def: dict, c: dict) -> dict:
        archetype = t_def["archetype"]
        ai = c["ai_assessment"]
        probs = ai["calibrated_probabilities"]
        sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top1_short, top1_p = sorted_probs[0]
        top2_short, top2_p = sorted_probs[1] if len(sorted_probs) > 1 else (top1_short, 0.0)

        gt_full = c["ground_truth"]["full_name"]
        top1_full = CLASS_FULL_NAMES.get(top1_short, top1_short)
        top2_full = CLASS_FULL_NAMES.get(top2_short, top2_short)
        p1_pct = top1_p * 100.0
        p2_pct = top2_p * 100.0
        margin_pct = float(ai.get("margin_delta", 0.0)) * 100.0
        d10 = float(ai["ood"].get("knn_distance", 0.0))
        tau_95 = float(ai["ood"].get("tau_95_threshold", self.metrics.get("tau_95", 0.0)))

        if archetype == "routine_concordance":
            learning_goal = "Routine Concordance: High AI confidence can still be correct even with noisy Grad-CAM."
            explanation = (
                f"The AI was very confident ({p1_pct:.0f}%) and correct, even though Grad-CAM "
                "looked unclear and distracted by hairs on the skin."
            )
        elif archetype == "critical_ai_error":
            learning_goal = "Sanity Check: Use Grad-CAM when unsure about the AI decision and override errors."
            explanation = (
                f"Confident AI error ({top1_full}, {p1_pct:.0f}%). Whenever you are unsure about the "
                "model decision, use Grad-CAM as a sanity check and inspect Twins [W] before overriding."
            )
        elif archetype == "close_rivalry":
            learning_goal = "Close Rivalry (\u0394 < 20%): Use Precedent Twins [W] to separate top candidates."
            explanation = (
                f"Close rivalry (\u0394 = {margin_pct:.0f}%: {top1_full} vs. {top2_full}). "
                "The yellow alert flags ambiguity. Contrast both Twin columns [W] to decide."
            )
        else:  # ood_gate
            learning_goal = "OOD (Out-of-Distribution): Image lies outside what the model knows; AI refuses to guess."
            explanation = (
                f"Out-of-Distribution (d_10 = {d10:.2f} > {tau_95:.2f}): the model does not know this image "
                "(it lies outside its training distribution), so it blocks its prediction. "
                "Check Grad-CAM & Nearest Twins [W], then commit [1]\u2013[7] or select [8] Biopsy."
            )

        return {
            "is_tutorial": True,
            "archetype": archetype,
            "title": t_def["tutorial_title"],
            "scenario": t_def["scenario"],
            "learning_goal": learning_goal,
            "explanation": explanation,
            "ablation": "full",
            "ablation_prob": 0.0,
        }

    def get_study_cases_payload(self, query=None):
        query = query or {}
        ablation_mode = query.get("ablation_mode", [self.env.get("ABLATION_MODE", "full")])[0].strip().lower()
        if ablation_mode not in ("full", "random"):
            ablation_mode = "full"

        raw_prob = query.get("ablation_prob", [self.env.get("ABLATION_PROB", "0.25" if ablation_mode == "random" else "0.0")])[0]
        try:
            ablation_prob = max(0.0, min(0.5, float(raw_prob)))
        except (TypeError, ValueError):
            ablation_prob = 0.25 if ablation_mode == "random" else 0.0

        # 1. Format 4 tutorial cases (always full toolbox for onboarding, verified against active run)
        tutorial_cases = []
        used_tutorial_ids = set()
        for t_def in TUTORIAL_DEFINITIONS:
            chosen = self._select_tutorial_case(
                t_def["archetype"], t_def["preferred_image_id"], used_tutorial_ids
            )
            if chosen:
                used_tutorial_ids.add(chosen["image_id"])
                c = dict(chosen)
                c["study_meta"] = self._format_tutorial_meta(t_def, c)
                tutorial_cases.append(c)

        # 2. Format 24 evaluation study cases
        study_cases = []
        for s_def in STUDY_CASE_DEFINITIONS:
            img_id = s_def["image_id"]
            if img_id in self.all_cases_dict:
                c = dict(self.all_cases_dict[img_id])
                ablation = s_def["ablation"]
                if ablation_mode == "random":
                    r = random.random()
                    if r < ablation_prob:
                        ablation = "no_heatmap"
                    elif r < 2.0 * ablation_prob:
                        ablation = "no_twins"
                    else:
                        ablation = "full"
                else:
                    ablation = "full"

                c["study_meta"] = {
                    "is_tutorial": False,
                    "case_number": s_def["case_num"],
                    "role": s_def["role"],
                    "ablation": ablation,
                    "ablation_prob": ablation_prob if ablation_mode == "random" else 0.0,
                }
                study_cases.append(c)

        val_acc = float(self.metrics.get("val_accuracy", 0.0))
        val_bal_acc = float(self.metrics.get("val_bal_acc", val_acc))
        tau_95 = float(self.metrics.get("tau_95", 0.0))
        temperature = float(self.metrics.get("temperature", 1.0))

        return {
            "tutorial_cases": tutorial_cases,
            "study_cases": study_cases,
            "metadata": {
                "ml_run_dir": str(self.ml_run_dir),
                "total_study_cases": len(study_cases),
                "total_tutorial_cases": len(tutorial_cases),
                "model_baseline_acc": round(val_acc, 4),
                "model_balanced_acc": round(val_bal_acc, 4),
                "tau_95": round(tau_95, 4),
                "temperature": round(temperature, 4),
                "sensitive_slices": self.metrics.get("sensitive_slices", {}),
                "ablation_mode": ablation_mode,
                "ablation_prob": ablation_prob if ablation_mode == "random" else 0.0,
            }
        }


def main():
    ui_dir = Path(__file__).resolve().parent
    env = load_env(ui_dir / ".env")
    port = int(env.get("PORT", 8001))

    host = "0.0.0.0"
    log.info("Initializing COLESION-AI Study Evaluation Server on http://localhost:%d/ ...", port)
    server = EvaluationServer(host, port, ui_dir)
    print("=" * 64)
    print("  COLESION-AI // Formative Evaluation Workplace (ui-eval)       ")
    print(f"  Running at: http://localhost:{port}/                         ")
    print("  Study endpoints:                                              ")
    print(f"    - Cases:     http://localhost:{port}/api/study/cases       ")
    print(f"    - Save Log:  http://localhost:{port}/api/study/save (POST) ")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Server shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
