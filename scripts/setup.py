"""One-time installation: python scripts/setup.py (Python 3.12 and Node.js 22.12+)."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "traffic_system"
PYTHON = BACKEND / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def run(command, cwd=ROOT):
    subprocess.run([str(value) for value in command], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-only", action="store_true", help="Skip historical mode's 16 GB table")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Install Python 3.12, then run: python scripts/setup.py")
    npm = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    node = shutil.which("node")
    if not npm or not node:
        raise RuntimeError("Install Node.js 22.12+ (including npm), then reopen the terminal.")
    version = tuple(int(part) for part in subprocess.check_output([node, "-p", "process.versions.node"], text=True).strip().split("."))
    if version < (22, 12, 0):
        raise RuntimeError("Use Node.js 22.12 or newer.")
    print("Creating a separate Python environment for this checkout...", flush=True)
    if not PYTHON.exists():
        run([sys.executable, "-m", "venv", BACKEND / ".venv"])
    run([PYTHON, "-m", "pip", "install", "-r", "requirements-runtime.txt"], BACKEND)
    for template, target in ((BACKEND / "configs/.env.example", BACKEND / ".env"),
                             (ROOT / "frontend/.env.example", ROOT / "frontend/.env.local")):
        if not target.exists():
            shutil.copyfile(template, target)
    run([npm, "ci"], ROOT / "frontend")
    run([npm, "run", "build"], ROOT / "frontend")
    run([sys.executable, ROOT / "scripts/team_data.py", "install", *(["--live-only"] if args.live_only else [])])
    run([PYTHON, ROOT / "scripts/check_installation.py", *(["--live-only"] if args.live_only else [])])
    print("\nSetup complete. Start ANTROUTE with: python scripts/start.py", flush=True)
    if args.live_only:
        print("Historical mode was skipped. Rerun setup without --live-only to enable it.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        sys.exit(1)
