#!/usr/bin/env python3
"""
COLESION-AI // Zero-Copy Data Explorer & Tactical HUD Webserver
- Serves the Clinical Tactical HUD (index.html, css/, js/)
- /api/cases: Dynamically formats 1,412 real cases from calibrated_cases.parquet
- /api/image/<image_id>.jpg: Streams original dermoscopy images directly from data/build
- /api/heatmap/<image_id>.png: Streams Grad-CAM heatmaps with on-the-fly RGBA transparency
Zero disk duplication. Fast, lightweight, pure standard library + numpy/PIL/polars.
"""

import json
import logging
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import polars as pl

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colesion_ai.calibrate import ensure_calibrated_state, load_env
from colesion_ai.ui_common import build_case_record, render_turbo_heatmap_rgba

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("colesion.server")


class ColesionExplorerHandler(SimpleHTTPRequestHandler):
    def __init__(self, request, client_address, server):
        self.server = server
        super().__init__(request, client_address, server, directory=str(server.ui_dir))

    def do_HEAD(self):
        self.do_GET(is_head=True)

    def do_GET(self, is_head=False):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            return super().do_GET()

        # API: Case list & Explorer data
        if path == "/api/cases" or path == "/data/cases.json":
            self.handle_api_cases(query, is_head=is_head)
            return

        # API: Metrics summary
        if path == "/api/metrics":
            self.handle_api_metrics(is_head=is_head)
            return

        # API: Stream original image directly from data/build/images
        if path.startswith("/api/image/"):
            img_id = path[len("/api/image/") :].split(".")[0]
            self.handle_stream_image(img_id, is_head=is_head)
            return

        # API: Stream heatmap with transparent RGBA directly from runs/.../export/heatmaps
        if path.startswith("/api/heatmap/"):
            img_id = path[len("/api/heatmap/") :].split(".")[0]
            self.handle_stream_heatmap(img_id, is_head=is_head)
            return

        # Fallback to static handler (css, js, assets)
        if is_head:
            return super().do_HEAD()
        return super().do_GET()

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
        metrics = {}
        # 1. Read summary metrics directly from active ML run directory
        summary_file = self.server.ml_run_dir / "summary.json"
        if summary_file.exists():
            try:
                summary = json.loads(summary_file.read_text())
                if "val_acc" in summary:
                    metrics["val_accuracy"] = float(summary["val_acc"])
                if "val_bal_acc" in summary:
                    metrics["val_bal_acc"] = float(summary["val_bal_acc"])
                if "val_loss" in summary:
                    metrics["val_loss"] = float(summary["val_loss"])
            except Exception as e:  # noqa: BLE001
                log.warning(f"Error reading {summary_file}: {e}")

        # 2. Merge with calibration metrics cache if present
        if self.server.metrics_file.exists():
            try:
                cal_data = json.loads(self.server.metrics_file.read_text())
                for k, v in cal_data.items():
                    if k not in metrics:
                        metrics[k] = v
            except Exception as e:  # noqa: BLE001
                log.warning(f"Error reading {self.server.metrics_file}: {e}")

        # 3. Format accuracy string for HUD display
        if "val_accuracy" in metrics:
            metrics["accuracy_formatted"] = f"{metrics['val_accuracy'] * 100:.1f}%"

        data = json.dumps(metrics).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not is_head:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def handle_stream_image(self, img_id, is_head=False):
        img_path = self.server.image_path_map.get(img_id)
        if not img_path:
            self.send_error(404, f"Image {img_id} not found in index.")
            return

        full_path = self.server.data_build_dir / img_path
        if not full_path.exists():
            self.send_error(404, f"File {full_path} not found on disk.")
            return

        try:
            size = full_path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            if not is_head:
                with open(full_path, "rb") as f:
                    # Stream in 64KB chunks
                    while chunk := f.read(65536):
                        self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            self.send_error(500, str(e))

    def handle_stream_heatmap(self, img_id, is_head=False):
        hm_file = self.server.heatmap_dir / f"{img_id}.png"
        if not hm_file.exists():
            self.send_error(404, f"Heatmap {img_id}.png not found.")
            return

        cached = self.server.rgba_cache.get(img_id)
        if cached:
            png_bytes = cached
        else:
            try:
                png_bytes = render_turbo_heatmap_rgba(hm_file)
                if len(self.server.rgba_cache) < 300:
                    self.server.rgba_cache[img_id] = png_bytes
            except (OSError, ValueError) as e:
                self.send_error(500, f"Error processing heatmap: {e}")
                return

        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(png_bytes)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        if not is_head:
            try:
                self.wfile.write(png_bytes)
            except (BrokenPipeError, ConnectionResetError):
                pass


class ExplorerServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, host, port, ui_dir: Path):
        self.ui_dir = ui_dir
        self.state_dir = ui_dir / "state"
        self.rgba_cache = {}

        env = load_env(ui_dir / ".env")
        ml_run = Path(env.get("ML_RUN_DIR", "../runs/clf-finetune-dinov2/2026-11-11_22-10-36_s42"))
        if not ml_run.is_absolute():
            ml_run = (ui_dir / ml_run).resolve()
        self.ml_run_dir = ml_run
        self.heatmap_dir = ml_run / "export" / "heatmaps"

        data_root = Path(env.get("DATA_BUILD_DIR", "../data/build"))
        if not data_root.is_absolute():
            data_root = (ui_dir / data_root).resolve()
        self.data_build_dir = data_root

        cal_parquet, metrics_file = ensure_calibrated_state(self.ml_run_dir, self.data_build_dir)
        self.metrics_file = metrics_file

        self.df = pl.read_parquet(cal_parquet)
        log.info(f"Loaded {self.df.height} calibrated cases from {cal_parquet}.")

        items_path = self.data_build_dir / "tables" / "items.parquet"
        items_df = pl.read_parquet(items_path).select(["image_id", "image_path"])
        self.image_path_map = dict(zip(items_df["image_id"], items_df["image_path"]))

        if metrics_file.exists():
            with open(metrics_file) as f:
                self.metrics = json.load(f)
        else:
            self.metrics = {}

        self.cached_cases_json = self._build_cases_json()
        log.info(f"Pre-indexed {len(self.cached_cases_json)} cases for instant UI delivery.")

        super().__init__((host, port), ColesionExplorerHandler)

    def _build_cases_json(self):
        t_val = float(self.metrics.get("temperature", 1.0))
        tau_val = float(self.metrics.get("tau_95", 0.0))
        return [
            build_case_record(row, t_val, tau_val, include_nearest_on_ood=False)
            for row in self.df.iter_rows(named=True)
        ]

    def get_cases_json(self, query):
        split_q = query.get("split", [None])[0]
        filter_q = query.get("filter", [None])[0]
        cls_q = query.get("dx", [None])[0]

        res = self.cached_cases_json

        if split_q and split_q != "all":
            res = [c for c in res if c["split"] == split_q]

        if filter_q:
            if filter_q == "disagreement":
                res = [c for c in res if c["scenario_type"] == "disagreement"]
            elif filter_q == "agreement":
                res = [c for c in res if c["scenario_type"] == "agreement"]
            elif filter_q == "rivalry":
                res = [c for c in res if c["scenario_type"] == "rivalry"]
            elif filter_q == "ood":
                res = [c for c in res if c["ai_assessment"]["ood"]["is_ood"]]
            elif filter_q == "slice":
                res = [c for c in res if c["ai_assessment"]["slice_competence"]["warning"]]
            elif filter_q == "melanoma":
                res = [
                    c
                    for c in res
                    if c["ground_truth"]["short_name"] == "mel"
                    or c["ai_assessment"]["predicted_class"]["short_name"] == "mel"
                ]

        if cls_q:
            res = [
                c
                for c in res
                if c["ground_truth"]["short_name"] == cls_q
                or c["ai_assessment"]["predicted_class"]["short_name"] == cls_q
            ]

        return res


def main():
    ui_dir = Path(__file__).resolve().parent
    env = load_env(ui_dir / ".env")
    port = int(env.get("PORT", 8000))

    host = "0.0.0.0"
    log.info(f"Initializing COLESION-AI Explorer Server on http://localhost:{port}/ ...")
    server = ExplorerServer(host, port, ui_dir)
    print("=" * 60)
    print("  COLESION-AI // Clinical Tactical HUD & Data Explorer  ")
    print(f"  Running at: http://localhost:{port}/                  ")
    print("=" * 60)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Server shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
