"""Launch Phase 1 (M1) Assembly Engine Client in local dev mode.

Starts:
1. Background Microkernel Sidecar (`python -m assembly_engine.ipc.server` with OCCT 7.9 + Windows SHM)
   supervised with <200ms automatic crash restart & STM checkpoint recovery!
2. Frontend 3D Workbench (`apps/desktop` Vite dev server on http://127.0.0.1:1420).

Usage:
    .venv\\Scripts\\python.exe scripts\\dev.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
DESKTOP_DIR = ROOT / "apps" / "desktop"


def run_sidecar_supervisor(stop_event: threading.Event, port: int) -> None:
    restarts = 0
    while not stop_event.is_set():
        cmd = [
            sys.executable,
            "-m",
            "assembly_engine.ipc.server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--checkpoint",
            str(ROOT / ".cache" / "stm_checkpoint.json"),
            "--demo-dir",
            str(ROOT / ".cache" / "demo_steps"),
        ]
        proc = subprocess.Popen(cmd, cwd=str(ROOT))
        while proc.poll() is None and not stop_event.is_set():
            time.sleep(0.15)
        if stop_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        restarts += 1
        print(
            f"[supervisor] Kernel sidecar exited (code={proc.returncode}); restarting #{restarts} in 150ms...",
            flush=True,
        )
        time.sleep(0.15)


def main() -> int:
    port = int(os.environ.get("ASM_ENGINE_PORT", "18420"))
    stop_event = threading.Event()
    sup_thread = threading.Thread(target=run_sidecar_supervisor, args=(stop_event, port), daemon=True)
    sup_thread.start()

    time.sleep(0.8)
    npm_exe = "npm.cmd" if os.name == "nt" else "npm"
    print(f"[dev] Launching frontend workbench at http://127.0.0.1:1420 (kernel RPC: http://127.0.0.1:{port})", flush=True)
    vite = subprocess.Popen([npm_exe, "run", "dev"], cwd=str(DESKTOP_DIR))
    try:
        return vite.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        stop_event.set()
        if vite.poll() is None:
            vite.terminate()
        sup_thread.join(timeout=3)


if __name__ == "__main__":
    raise SystemExit(main())
