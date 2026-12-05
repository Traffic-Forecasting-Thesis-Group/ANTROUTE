"""Share the running live ANTROUTE website through a temporary HTTPS link."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CLOUDFLARED_VERSION = "2026.12.0"
CLOUDFLARED_URL = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-windows-amd64.exe"
CLOUDFLARED_SHA256 = "d0e5ea55d46d0d28e5b55029f5a960b08751594634eb75e43652aeeb0082bcba"


def allowed_team_emails(values):
    emails = sorted({email.strip().lower() for value in values for email in value.split(",") if email.strip()})
    if not emails or any(not re.fullmatch(r"[^\s@,*]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", email) for email in emails):
        raise RuntimeError("Supply explicit team email addresses with --allowed-email; wildcard domains are not accepted")
    return emails


def tunnel_binary(explicit=None):
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise RuntimeError("The supplied cloudflared executable was not found")
        return str(path)
    installed = shutil.which("cloudflared")
    if installed:
        return installed
    if sys.platform != "win32" or os.environ.get("PROCESSOR_ARCHITECTURE", "").upper() != "AMD64":
        raise RuntimeError("Install cloudflared for this platform and rerun with --cloudflared /path/to/cloudflared")
    path = ROOT / ".antroute/tools/cloudflared.exe"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print("Downloading the official Cloudflare tunnel helper...", flush=True)
        temporary = path.with_suffix(".downloading")
        with urllib.request.urlopen(CLOUDFLARED_URL, timeout=120) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != CLOUDFLARED_SHA256:
            temporary.unlink(missing_ok=True)
            raise RuntimeError("Tunnel download checksum mismatch")
        temporary.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CLOUDFLARED_SHA256:
        raise RuntimeError("Cached tunnel helper differs from the pinned official download")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allowed-email", action="append", default=[],
                        help="Optional additional email restriction; a generated team login is always required")
    parser.add_argument("--backend", default="http://127.0.0.1:8000")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cloudflared", type=Path)
    parser.add_argument("--skip-build", action="store_true", help="Use an existing build already configured with VITE_API_URL=/api")
    args = parser.parse_args()
    emails = allowed_team_emails(args.allowed_email) if args.allowed_email else []
    with urllib.request.urlopen(args.backend.rstrip("/") + "/conditions/live", timeout=120) as response:
        status = json.load(response)
    if not status.get("ready") or not status.get("collector", {}).get("enabled"):
        raise RuntimeError("First start the live system in another terminal: python scripts/start.py --live")
    executable = tunnel_binary(args.cloudflared)
    npm = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    if not args.skip_build:
        if not npm:
            raise RuntimeError("Node.js and npm are required to build the shared website")
        # Override existing local API URLs. Remote browsers must never connect to their own localhost.
        environment = {**os.environ, "VITE_API_URL": "/api"}
        subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", env=environment, check=True)
    children = []
    state = ROOT / ".antroute/share"
    state.mkdir(parents=True, exist_ok=True)
    credentials_path = state / "team_login.json"
    if not credentials_path.exists():
        with os.fdopen(os.open(credentials_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
            json.dump({"username": "antroute", "password": secrets.token_urlsafe(24)}, handle, indent=2)
    credentials = json.loads(credentials_path.read_text(encoding="utf-8"))
    logfile = state / "tunnel.log"
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        children.append(subprocess.Popen([sys.executable, str(ROOT / "scripts/share_server.py"),
            "--directory", str(ROOT / "frontend/dist"), "--backend", args.backend, "--port", str(args.port),
            "--credentials-file", str(credentials_path)], cwd=ROOT, **options))
        local = f"http://127.0.0.1:{args.port}"
        for _ in range(30):
            if children[0].poll() is not None:
                raise RuntimeError("Shared website gateway stopped; check that its port is available")
            try:
                import base64
                auth = base64.b64encode(f"{credentials['username']}:{credentials['password']}".encode()).decode()
                request = urllib.request.Request(local + "/api/health", headers={"Authorization": "Basic " + auth})
                with urllib.request.urlopen(request, timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("Shared website gateway did not become ready")
        with logfile.open("w", encoding="utf-8") as log:
            command = [executable, "tunnel", "--url", local, "--protocol", "http2", "--no-autoupdate"]
            for email in emails:
                command.extend(["--allowed-mail", email])
            children.append(subprocess.Popen(command,
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, **options))
            printed = False
            for _ in range(120):
                if children[1].poll() is not None:
                    raise RuntimeError(f"Tunnel stopped. See {logfile}")
                match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", logfile.read_text(encoding="utf-8", errors="replace"))
                if match:
                    url = match.group(0)
                    (state / "url.txt").write_text(url + "\n", encoding="utf-8")
                    print(f"Shared HTTPS website: {url}", flush=True)
                    print("Send this link to teammates. Keep the live-system and sharing terminals running.", flush=True)
                    print(f"Team login details: {credentials_path} (private local file; do not commit)", flush=True)
                    print("A team login is required for the website and API. The temporary address changes after restarting sharing.", flush=True)
                    printed = True
                    break
                time.sleep(1)
            if not printed:
                raise RuntimeError(f"Cloudflare did not issue a link. See {logfile}")
            while all(child.poll() is None for child in children):
                time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping website sharing. The live collector is left running.", flush=True)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Sharing failed: {error}", file=sys.stderr)
        sys.exit(1)
