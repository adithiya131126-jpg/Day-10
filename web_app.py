"""Simple web application for Personal AI SLM."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading

import config
from assistant import generate_answer

HOST = "127.0.0.1"
PORT = 8000
TEMPLATE_PATH = os.path.join(config.BASE_DIR, "templates", "index.html")
_model_lock = threading.Lock()


class PersonalAIHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the web UI and question-answering API."""

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status_code: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Serve the index page."""
        if self.path in ("/", "/index.html"):
            try:
                with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
                    self._send_html(200, f.read())
            except OSError as exc:
                self._send_json(500, {"error": f"Unable to load UI: {exc}"})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        """Handle question-answering requests at /api/ask."""
        if self.path != "/api/ask":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            data = json.loads(raw_body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "Invalid JSON request body."})
            return

        question = str(data.get("question", "")).strip()
        if not question:
            self._send_json(400, {"error": "Question cannot be empty."})
            return

        try:
            with _model_lock:
                answer = generate_answer(question)
            self._send_json(200, {"answer": answer})
        except Exception as exc:
            self._send_json(500, {"error": f"Generation failed: {exc}"})


def run_server(host: str = HOST, port: int = PORT) -> None:
    """Start the Personal AI SLM web server."""
    server = ThreadingHTTPServer((host, port), PersonalAIHandler)
    print(f"Personal AI SLM Web App running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()
