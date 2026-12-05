"""Serve only the built website and proxy /api to the existing live backend."""
from __future__ import annotations

import argparse
import base64
import hmac
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

MAX_BODY = 2 * 1024 * 1024


def make_handler(directory: Path, backend: str, credentials=None):
    """The backend host is fixed by the operator; browser inputs cannot choose an upstream."""
    upstream = urlsplit(backend)
    if upstream.scheme not in ("http", "https") or not upstream.netloc or upstream.username or upstream.password:
        raise ValueError("Backend must be an HTTP(S) address without embedded credentials")
    if upstream.query or upstream.fragment or upstream.path not in ("", "/"):
        raise ValueError("Backend must be an origin without a path or query")
    backend = backend.rstrip("/")

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, _format, *args):
            pass  # Requests can contain user-selected locations; keep them out of tunnel logs.

        def _authorized(self):
            if credentials is None:
                return True  # Used by loopback-only tests; the sharing CLI requires a credential file.
            header = self.headers.get("Authorization", "")
            try:
                scheme, encoded = header.split(" ", 1)
                supplied = base64.b64decode(encoded, validate=True).decode("utf-8")
                username, password = supplied.split(":", 1)
                valid = (scheme.lower() == "basic" and hmac.compare_digest(username.encode(), credentials[0].encode())
                         and hmac.compare_digest(password.encode(), credentials[1].encode()))
            except (ValueError, UnicodeError):
                valid = False
            if not valid:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="ANTROUTE team", charset="UTF-8"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
            return valid

        def _error(self, status: int, detail: str):
            data = json.dumps({"detail": detail}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _proxy(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._error(400, "Invalid request length")
                return
            if size < 0 or size > MAX_BODY:
                self._error(413, "Route request is too large")
                return
            if self.headers.get("Transfer-Encoding"):
                self._error(400, "A content length is required")
                return
            parsed = urlsplit(self.path)
            route = parsed.path[4:]  # /api/conditions/live -> /conditions/live
            target = backend + "/" + route.lstrip("/")
            if parsed.query:
                target += "?" + parsed.query
            headers = {name: self.headers[name] for name in ("Accept", "Content-Type") if name in self.headers}
            request = Request(target, data=self.rfile.read(size) if self.command == "POST" else None,
                              headers=headers, method=self.command)
            try:
                try:
                    response = build_opener(ProxyHandler({})).open(request, timeout=180)
                except HTTPError as error:
                    response = error  # Preserve the backend's JSON validation/search errors.
                with response:
                    self.send_response(response.status)
                    for name in ("Content-Type", "Content-Disposition"):
                        if response.headers.get(name):
                            self.send_header(name, response.headers[name])
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    if self.command != "HEAD":
                        for block in iter(lambda: response.read(64 * 1024), b""):
                            self.wfile.write(block)
            except (URLError, TimeoutError, socket.timeout):
                self._error(503, "The live routing server is unavailable. Ask the host to check that ANTROUTE is running.")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if not self._authorized():
                return
            if urlsplit(self.path).path.startswith("/api/"):
                self._proxy()
            else:
                super().do_GET()

        def do_HEAD(self):
            if not self._authorized():
                return
            if urlsplit(self.path).path.startswith("/api/"):
                self._proxy()
            else:
                super().do_HEAD()

        def do_POST(self):
            if not self._authorized():
                return
            if urlsplit(self.path).path.startswith("/api/"):
                self._proxy()
            else:
                self._error(404, "Not found")

        def list_directory(self, path):
            self.send_error(404, "Not found")
            return None

        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--credentials-file", type=Path, required=True)
    parser.add_argument("--backend", default="http://127.0.0.1:8000")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not (directory / "index.html").is_file():
        raise RuntimeError("Build the frontend before starting the shared website")
    credentials = json.loads(args.credentials_file.read_text(encoding="utf-8"))
    username, password = credentials.get("username"), credentials.get("password")
    if not isinstance(username, str) or not isinstance(password, str) or len(password) < 24:
        raise RuntimeError("A strong team login is required")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(directory, args.backend, (username, password)))
    print(f"Shared website gateway ready at http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
