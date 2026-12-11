"""LAN Heavy-Compute Node Offload Worker & Transparent Client Proxy (e.g., Local DGX / GPU Workstation).

Allows the offline Windows desktop client to transparently offload large-scale L4-B GPU SDF
Monte Carlo tolerance stress tests (e.g., 2,048+ trials) to a LAN compute server over HTTP JSON,
with automatic health probe and transparent fallback to local GPU/CPU execution!
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import traceback
from typing import Any
import urllib.request

from .contact_insertion import (
    TightFitInsertionConfig,
    resolve_compute_device,
    run_monte_carlo_yield,
    run_tight_fit_insertion,
)


def probe_remote_compute_node(base_url: str, *, timeout_s: float = 2.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/compute/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"reachable": True, "url": base_url, **data}
    except Exception as exc:
        return {"reachable": False, "url": base_url, "error": str(exc)}


def dispatch_remote_l4b(
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + endpoint
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if not body.get("ok"):
        raise RuntimeError(body.get("error") or f"Remote compute error at {url}")
    result = body["result"]
    result["executed_on"] = f"remote_lan:{base_url}"
    return result


def create_offload_worker_server(host: str = "0.0.0.0", port: int = 18430) -> ThreadingHTTPServer:
    device, backend_label = resolve_compute_device(True)
    hostname = socket.gethostname()

    class OffloadHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/compute/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "role": "lan_heavy_compute_worker",
                        "hostname": hostname,
                        "device": device,
                        "backend": backend_label,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
                if self.path == "/compute/l4b/insert":
                    cfg = TightFitInsertionConfig.from_dict(req.get("config"))
                    res = run_tight_fit_insertion(cfg)
                    res["worker_hostname"] = hostname
                    self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                    return
                if self.path == "/compute/l4b/monte_carlo":
                    cfg = TightFitInsertionConfig.from_dict(req.get("config"))
                    res = run_monte_carlo_yield(
                        cfg,
                        num_trials=int(req.get("num_trials", 512)),
                        sigma_hole_um=float(req.get("sigma_hole_um", 6.0)),
                        sigma_peg_um=float(req.get("sigma_peg_um", 4.0)),
                        sigma_offset_mm=float(req.get("sigma_offset_mm", 0.25)),
                        sigma_tilt_mrad=float(req.get("sigma_tilt_mrad", 1.5)),
                        sigma_mu=float(req.get("sigma_mu", 0.03)),
                        seed=int(req.get("seed", 42)),
                    )
                    res["worker_hostname"] = hostname
                    self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {self.path}"})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": str(exc), "traceback": traceback.format_exc(limit=4)},
                )

    return ThreadingHTTPServer((host, port), OffloadHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assembly Engine LAN Heavy-Compute GPU Offload Worker (L4-B)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18430)
    args = parser.parse_args(argv)
    srv = create_offload_worker_server(args.host, args.port)
    dev, label = resolve_compute_device(True)
    print(
        json.dumps(
            {"event": "offload_worker_ready", "host": args.host, "port": args.port, "device": dev, "backend": label}
        ),
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
