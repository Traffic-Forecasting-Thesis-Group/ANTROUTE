import http.client
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from share_server import make_handler
from share import allowed_team_emails


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(422 if self.path == "/invalid" else 200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"path": self.path, "detail": "test error"}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


class SharedWebsiteTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".antroute"
        base.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="share-test-", dir=base)
        self.root = Path(self.temporary.name).resolve()
        assert self.root.is_relative_to(base.resolve())
        self.dist = self.root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text("<h1>ANTROUTE</h1>")
        (self.root / ".env").write_text("PRIVATE=test-secret")
        (self.dist / "assets").mkdir()
        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        self.gateway = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
            self.dist, f"http://127.0.0.1:{self.backend.server_port}"))
        self.threads = [threading.Thread(target=server.serve_forever, daemon=True)
                        for server in (self.backend, self.gateway)]
        for thread in self.threads:
            thread.start()
        self.url = f"http://127.0.0.1:{self.gateway.server_port}"

    def tearDown(self):
        for server in (self.gateway, self.backend):
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=5)
        self.temporary.cleanup()

    def test_serves_only_built_website(self):
        with urlopen(self.url) as response:
            self.assertIn(b"ANTROUTE", response.read())
        for path in ("/.env", "/../.env", "/assets/"):
            with self.assertRaises(HTTPError) as failure:
                urlopen(self.url + path)
            self.assertEqual(failure.exception.code, 404)

    def test_proxy_preserves_query_and_strips_api_prefix(self):
        with urlopen(self.url + "/api/places/search?query=Manila") as response:
            self.assertEqual(json.load(response)["path"], "/places/search?query=Manila")

    def test_post_preserves_route_request(self):
        body = json.dumps({"algorithm": "cheng", "origin": "123", "destinations": ["456"]}).encode()
        request = Request(self.url + "/api/routes/trip", data=body, headers={"Content-Type": "application/json"})
        with urlopen(request) as response:
            self.assertEqual(response.read(), body)

    def test_preserves_backend_validation_errors(self):
        with self.assertRaises(HTTPError) as failure:
            urlopen(self.url + "/api/invalid")
        self.assertEqual(failure.exception.code, 422)
        self.assertEqual(json.load(failure.exception)["detail"], "test error")

    def test_negative_request_length_is_rejected(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.gateway.server_port)
        try:
            connection.request("POST", "/api/routes/trip", headers={"Content-Length": "-1"})
            self.assertEqual(connection.getresponse().status, 413)
        finally:
            connection.close()

    def test_upstream_cannot_be_set_by_browser(self):
        with urlopen(self.url + "/api/http://external.invalid/private") as response:
            self.assertEqual(json.load(response)["path"], "/http://external.invalid/private")

    def test_rejects_embedded_backend_credentials(self):
        with self.assertRaises(ValueError):
            make_handler(self.dist, "http://user:password@127.0.0.1:8000")

    def test_optional_email_restrictions_require_specific_addresses(self):
        for values in ([], [""], ["*@example.com"], ["not-an-email"]):
            with self.assertRaises(RuntimeError):
                allowed_team_emails(values)
        self.assertEqual(allowed_team_emails(["A@example.com,b@example.com", "a@example.com"]),
                         ["a@example.com", "b@example.com"])

    def test_team_login_protects_frontend_and_every_api_method(self):
        credentials = ("antroute", "test-password-that-is-long-enough")
        self.gateway.RequestHandlerClass = make_handler(self.dist,
            f"http://127.0.0.1:{self.backend.server_port}", credentials)
        for method, path in (("GET", "/"), ("HEAD", "/"), ("GET", "/api/conditions/live"), ("POST", "/api/routes/trip")):
            with self.assertRaises(HTTPError) as failure:
                urlopen(Request(self.url + path, method=method))
            self.assertEqual(failure.exception.code, 401)
            self.assertIn("Basic", failure.exception.headers["WWW-Authenticate"])
        token = base64.b64encode(":".join(credentials).encode()).decode()
        with urlopen(Request(self.url + "/api/conditions/live", headers={"Authorization": "Basic " + token})) as response:
            self.assertEqual(json.load(response)["path"], "/conditions/live")
        with urlopen(Request(self.url + "/", headers={"Authorization": "Basic " + token})) as response:
            self.assertIn(b"ANTROUTE", response.read())

    def test_wrong_or_malformed_login_does_not_reach_backend(self):
        self.gateway.RequestHandlerClass = make_handler(self.dist,
            f"http://127.0.0.1:{self.backend.server_port}", ("antroute", "test-password-that-is-long-enough"))
        for header in ("Basic %%%", "Bearer token", "Basic " + base64.b64encode(b"antroute:wrong").decode()):
            with self.assertRaises(HTTPError) as failure:
                urlopen(Request(self.url + "/api/conditions/live", headers={"Authorization": header}))
            self.assertEqual(failure.exception.code, 401)


if __name__ == "__main__":
    unittest.main()
