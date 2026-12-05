"""Run ANTROUTE with saved data, or use --live to collect current provider data. Ctrl+C stops both."""
from __future__ import annotations

import os
import argparse
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]


def free_port(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            raise RuntimeError(f"Port {port} is already in use. Stop the other ANTROUTE instance and retry.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Enable current HERE traffic/incident and Weatherstack collection while running")
    args = parser.parse_args()
    backend = ROOT / "traffic_system"
    python = backend / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    npm = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    if not python.exists() or not npm or not (ROOT / "frontend/node_modules").exists():
        raise RuntimeError("Run python scripts/setup.py first.")
    for port in (8000, 5173):
        free_port(port)
    children = []
    environment = {**os.environ, "ANTROUTE_COLLECT": "1" if args.live else "0"}
    if args.live:
        environment["ANTROUTE_MODE"] = "live"
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        children.append(subprocess.Popen([str(python), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
                                         cwd=backend, env=environment, **options))
        children.append(subprocess.Popen([npm, "run", "dev", "--", "--host", "127.0.0.1"], cwd=ROOT / "frontend", **options))
        mode = "live collection: traffic every 15 minutes, weather hourly" if args.live else "saved data; collection disabled"
        print(f"Starting ANTROUTE at http://127.0.0.1:5173/ ({mode}). Ctrl+C stops both services.", flush=True)
        # A slower disk can take several minutes to verify the 16 GB historical table.
        deadline = time.monotonic() + 900
        last_notice = time.monotonic()
        opened = False
        while True:
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError(f"A service stopped with exit code {child.returncode}. See its output above.")
            if not opened:
                try:
                    for url in ("http://127.0.0.1:8000/health", "http://127.0.0.1:5173/"):
                        with urllib.request.urlopen(url, timeout=2):
                            pass
                    webbrowser.open("http://127.0.0.1:5173/")
                    opened = True
                    print("ANTROUTE is running. Keep this terminal open.", flush=True)
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Startup timed out. Run python scripts/setup.py again to check the installation.") from None
                    if time.monotonic() - last_notice >= 30:
                        print("Still starting; checking the prepared data...", flush=True)
                        last_notice = time.monotonic()
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping ANTROUTE...")
    finally:
        for child in reversed(children):
            if child.poll() is None:
                # npm starts a child Node process on Windows; stop that process tree too.
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True)
                else:
                    child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        print(f"Start failed: {error}", file=sys.stderr)
        sys.exit(1)
