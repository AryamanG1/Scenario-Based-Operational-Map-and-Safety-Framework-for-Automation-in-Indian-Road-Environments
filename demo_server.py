"""Lightweight HTTP server for the animated 7-Stage ODD Safety Demo UI.

Serves static dashboard assets from ``dashboard/`` and exposes:
  - ``GET  /api/health``     -> server & model readiness check
  - ``GET  /api/samples``    -> up to 6 sample road images from local dataset dirs
  - ``GET  /api/flow-trace`` -> Vipul's 7 request-flow scenarios + 16-tick drive trace
  - ``GET  /api/tests``      -> live pytest run on tests/integration/test_request_flow.py
  - ``POST /api/analyze``    -> runs a single uploaded/sample photo through Stages 1-7
"""

from __future__ import annotations

import base64
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import subprocess
import sys
import threading
import traceback
from typing import Any, Dict, List

import cv2
import numpy as np

from src.common.paths import DASHBOARD_DIR, DATA_DIR, PROJECT_ROOT
from src.pipeline.single_image_pipeline import (
    PipelineContext,
    load_pipeline_context,
    run_single_image_pipeline,
)

HOST = "127.0.0.1"
PORT = int(os.environ.get("ODD_DEMO_PORT", "8765"))

_SAMPLE_SEARCH_DIRS = [
    os.path.join(DATA_DIR, "leftImg8bit", "val"),
    os.path.join(DATA_DIR, "leftImg8bit", "train"),
    r"D:\Capstone\Dataset\idd20k_lite\leftImg8bit\val",
    r"D:\Capstone\Dataset\idd20kII\leftImg8bit\val",
]

_CTX: PipelineContext | None = None
_CTX_LOCK = threading.Lock()
_FLOW_CACHE: Dict[str, Any] | None = None


def _get_context() -> PipelineContext:
    global _CTX
    with _CTX_LOCK:
        if _CTX is None:
            print("[demo_server] Loading Stages 2-7 models and calibrators...")
            _CTX = load_pipeline_context()
            print("[demo_server] Models loaded and ready.")
    return _CTX


def _get_flow_trace_data() -> Dict[str, Any]:
    global _FLOW_CACHE
    if _FLOW_CACHE is not None:
        return _FLOW_CACHE

    from demo.flow_trace import (
        build_scenarios,
        drive_demo,
        fit_artifacts,
        make_reference_dataset,
        trace_frame,
    )

    df = make_reference_dataset()
    art = fit_artifacts(df)
    scenarios_out = []
    for sc in build_scenarios(df):
        tr = trace_frame(sc["name"], sc["features"], art, sc["monitor"])
        scenarios_out.append(
            {
                "name": tr.scenario,
                "traffic_level": tr.traffic_level,
                "area_ratio": round(float(tr.area_ratio), 3),
                "mu_odd": tr.mu_odd,
                "memberships": {k: round(float(v), 3) for k, v in tr.memberships.items()},
                "odd_region": tr.odd_region,
                "base_mode": tr.base_mode,
                "monitoring_state": tr.monitoring_state,
                "final_mode": tr.final_mode,
                "rss_distance": round(float(tr.rss_distance or 0.0), 1),
                "log": tr.log,
            }
        )

    drive_df = drive_demo(df, art)
    drive_rows = drive_df.to_dict(orient="records")
    _FLOW_CACHE = {"scenarios": scenarios_out, "drive": drive_rows}
    return _FLOW_CACHE


def _run_integration_tests() -> Dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/integration", "-v", "--tb=short"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    cases = []
    pattern = re.compile(r"^(tests/integration/\S+)\s+(PASSED|FAILED|XFAIL|SKIPPED)")
    for line in output.splitlines():
        m = pattern.match(line.strip())
        if m:
            nodeid, status = m.group(1), m.group(2)
            test_name = nodeid.split("::", 1)[-1]
            cases.append({"name": test_name, "status": status})

    counts = {
        "passed": sum(1 for c in cases if c["status"] == "PASSED"),
        "failed": sum(1 for c in cases if c["status"] == "FAILED"),
        "xfail": sum(1 for c in cases if c["status"] == "XFAIL"),
        "skipped": sum(1 for c in cases if c["status"] == "SKIPPED"),
        "total": len(cases),
    }
    return {
        "returncode": proc.returncode,
        "counts": counts,
        "cases": cases,
        "raw_output": output,
    }


def _find_sample_images(limit: int = 6) -> List[Dict[str, str]]:
    """Finds up to ``limit`` sample road images for quick-click demo testing."""
    samples: List[Dict[str, str]] = []
    for base_dir in _SAMPLE_SEARCH_DIRS:
        if not os.path.isdir(base_dir):
            continue
        for root, _, files in os.walk(base_dir):
            for fname in sorted(files):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    full_path = os.path.join(root, fname)
                    rel = os.path.relpath(full_path, base_dir)
                    samples.append({"name": rel, "path": full_path})
                    if len(samples) >= limit:
                        return samples
    return samples


class DemoRequestHandler(SimpleHTTPRequestHandler):
    """Serves dashboard static files and JSON inference endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=DASHBOARD_DIR, **kwargs)

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            has_flow = os.path.isfile(os.path.join(PROJECT_ROOT, "demo", "flow_trace.py"))
            has_tests = os.path.isfile(os.path.join(PROJECT_ROOT, "tests", "integration", "test_request_flow.py"))
            self._send_json(
                {
                    "status": "ok",
                    "models_loaded": _CTX is not None,
                    "has_flow_trace": has_flow,
                    "has_integration_tests": has_tests,
                }
            )
            return

        if self.path == "/api/samples":
            samples = _find_sample_images(limit=6)
            out = []
            for item in samples:
                img = cv2.imread(item["path"])
                if img is None:
                    continue
                thumb = cv2.resize(img, (200, 140))
                ok, buf = cv2.imencode(".jpg", thumb)
                if not ok:
                    continue
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                out.append(
                    {
                        "name": item["name"],
                        "path": item["path"],
                        "thumb_b64": f"data:image/jpeg;base64,{b64}",
                    }
                )
            self._send_json({"samples": out})
            return

        if self.path == "/api/flow-trace":
            try:
                self._send_json(_get_flow_trace_data())
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if self.path == "/api/tests":
            try:
                self._send_json(_run_integration_tests())
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if self.path == "/":
            self.path = "/demo.html"

        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))

            img_bgr: np.ndarray | None = None
            if "sample_path" in data and data["sample_path"]:
                sample_path = os.path.abspath(str(data["sample_path"]))
                allowed_roots = [os.path.abspath(d) for d in _SAMPLE_SEARCH_DIRS if os.path.isdir(d)]
                if not any(sample_path.startswith(r) for r in allowed_roots):
                    self._send_json({"error": "Invalid sample path."}, status=HTTPStatus.BAD_REQUEST)
                    return
                img_bgr = cv2.imread(sample_path)
            elif "image_base64" in data and data["image_base64"]:
                b64_str = str(data["image_base64"])
                if "," in b64_str:
                    b64_str = b64_str.split(",", 1)[1]
                img_bytes = base64.b64decode(b64_str)
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            if img_bgr is None:
                self._send_json(
                    {"error": "Could not decode image. Upload a valid PNG or JPG."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            run_monitor = bool(data.get("run_monitor", True))
            ctx = _get_context()
            result = run_single_image_pipeline(img_bgr, ctx, run_monitor=run_monitor)
            self._send_json(result)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    os.chdir(PROJECT_ROOT)
    server = ThreadingHTTPServer((HOST, PORT), DemoRequestHandler)
    print(f"[demo_server] 7-Stage Photo Demo UI running at http://{HOST}:{PORT}/demo.html")
    threading.Thread(target=_get_context, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo_server] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
