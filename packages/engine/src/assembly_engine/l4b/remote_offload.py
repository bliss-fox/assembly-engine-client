"""LAN Heavy-Compute Node Offload Worker & Transparent Client Proxy (e.g., Local DGX / GPU Workstation).

Security & Stability Hardening:
- Strict URL scheme validation (`http://` or `https://` only — blocks `file://` SSRF);
- Optional shared bearer token (`--auth-token` / `ASM_OFFLOAD_TOKEN` / `X-Asmk-Offload-Token`);
- No wildcard browser CORS (`Access-Control-Allow-Origin: *` removed);
- Hard request body size cap (1 MB) & Semaphore concurrency limiting to prevent GPU OOM DoS.
"""

from __future__ import annotations

import argparse
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import threading
import traceback
from typing import Any
from urllib.parse import urlparse
import urllib.request

from .contact_insertion import (
    TightFitInsertionConfig,
    resolve_compute_device,
    run_monte_carlo_yield,
    run_tight_fit_insertion,
)

MAX_OFFLOAD_BODY_BYTES = 1 * 1024 * 1024  # 1 MB


def validate_remote_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Remote offload URL must use http:// or https://, got {base_url!r}")
    if not parsed.hostname:
        raise ValueError(f"Remote offload URL missing hostname: {base_url!r}")
    return cleaned


def _auth_headers(auth_token: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["X-Asmk-Offload-Token"] = auth_token
    return headers


def probe_remote_compute_node(
    base_url: str,
    *,
    auth_token: str | None = None,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    try:
        clean_url = validate_remote_url(base_url)
    except ValueError as exc:
        return {"reachable": False, "url": base_url, "error": str(exc)}
    url = clean_url + "/compute/health"
    req = urllib.request.Request(url, headers=_auth_headers(auth_token), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"reachable": True, "url": clean_url, **data}
    except Exception as exc:
        return {"reachable": False, "url": clean_url, "error": str(exc)}


def dispatch_remote_l4b(
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    *,
    auth_token: str | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    clean_url = validate_remote_url(base_url)
    url = clean_url + endpoint
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=_auth_headers(auth_token),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if not body.get("ok"):
        raise RuntimeError(body.get("error") or f"Remote compute error at {url}")
    result = body["result"]
    result["executed_on"] = f"remote_lan:{clean_url}"
    return result


def create_offload_worker_server(
    host: str = "127.0.0.1",
    port: int = 18430,
    *,
    auth_token: str | None = None,
    max_concurrent: int = 2,
) -> ThreadingHTTPServer:
    device, backend_label = resolve_compute_device(True)
    hostname = socket.gethostname()
    gpu_semaphore = threading.BoundedSemaphore(max(1, int(max_concurrent)))

    class OffloadHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _is_authorized(self) -> bool:
            if not auth_token:
                return True
            hdr = self.headers.get("X-Asmk-Offload-Token") or ""
            if not hdr:
                auth_hdr = self.headers.get("Authorization") or ""
                if auth_hdr.startswith("Bearer "):
                    hdr = auth_hdr[7:].strip()
            return hmac.compare_digest(hdr, auth_token)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if not self._is_authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Unauthorized offload token"})
                return
            if self.path == "/compute/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "role": "lan_heavy_compute_worker",
                        "hostname": hostname,
                        "device": device,
                        "backend": backend_label,
                        "auth_required": bool(auth_token),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._is_authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Unauthorized offload token"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"})
                return
            if length < 0 or length > MAX_OFFLOAD_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "error": f"Payload exceeds {MAX_OFFLOAD_BODY_BYTES} byte limit"},
                )
                return
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
                acquired = gpu_semaphore.acquire(timeout=15.0)
                if not acquired:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"ok": False, "error": "GPU compute worker busy; retry shortly"},
                    )
                    return
                try:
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
                finally:
                    gpu_semaphore.release()
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {self.path}"})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": str(exc), "traceback": traceback.format_exc(limit=4)},
                )

    return ThreadingHTTPServer((host, port), OffloadHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assembly Engine LAN Heavy-Compute GPU Offload Worker (L4-B)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18430)
    parser.add_argument("--auth-token", default=os.environ.get("ASM_OFFLOAD_TOKEN"))
    parser.add_argument("--max-concurrent", type=int, default=2)
    args = parser.parse_args(argv)
    srv = create_offload_worker_server(
        args.host,
        args.port,
        auth_token=args.auth_token or None,
        max_concurrent=args.max_concurrent,
    )
    dev, label = resolve_compute_device(True)
    print(
        json.dumps(
            {
                "event": "offload_worker_ready",
                "host": args.host,
                "port": args.port,
                "device": dev,
                "backend": label,
                "auth_required": bool(args.auth_token),
            }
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
