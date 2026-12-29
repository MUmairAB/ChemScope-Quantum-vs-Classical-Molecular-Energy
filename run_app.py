"""Open ChemScope in the browser and run its small H4 experiment locally."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib
import json
from pathlib import Path
import sys

APP_FOLDER = Path(__file__).resolve().parent / "app"
sys.path.insert(0, str(APP_FOLDER))

import data_loader  # noqa: E402

CONTENT_TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
MAX_REQUEST_BYTES = 4096


def page_files():
    """Only the page's own scripts and styles are served."""
    names = ["index.html", "main.css", "main.js"]
    files = [APP_FOLDER / name for name in names]
    files += sorted((APP_FOLDER / "src").glob("*.js"))
    return {f"/{path.relative_to(APP_FOLDER).as_posix()}": path for path in files}


def load_experiment():
    """Import the experiment fresh, because it allows one run per page load."""
    try:
        import chemscope_lab
    except ModuleNotFoundError:
        # The saved study can be viewed without any packages.
        return None
    return importlib.reload(chemscope_lab)


def run_experiment(experiment, settings):
    from qiskit.providers.basic_provider import BasicSimulator

    return experiment.submit_json(BasicSimulator(), settings["shots"], settings["cap"])


class AppHandler(BaseHTTPRequestHandler):
    def send_content(self, status, content, content_type="application/json"):
        data = content.encode() if isinstance(content, str) else content
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_error_message(self, status, message):
        self.send_content(status, json.dumps({"error": message}))

    def is_local_request(self):
        # Another website open in the browser must not reach this server.
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and origin in {
            None,
            f"http://{host}",
        }

    def do_GET(self):
        files = page_files()
        path = "/index.html" if self.path == "/" else self.path
        if not self.is_local_request():
            self.send_error_message(403, "Only local requests are accepted.")
        elif path == "/api/study":
            self.send_content(200, data_loader.study_json())
        elif path == "/api/report":
            self.send_content(200, data_loader.report_json())
        elif path in files:
            if path == "/index.html":
                self.server.experiment = load_experiment()
            content_type = CONTENT_TYPES[files[path].suffix]
            self.send_content(200, files[path].read_bytes(), content_type)
        else:
            self.send_error_message(404, "Not found.")

    def do_POST(self):
        experiment = self.server.experiment
        if not self.is_local_request():
            self.send_error_message(403, "Only local requests are accepted.")
            return
        if self.path not in {"/api/experiment", "/api/experiment/collect"}:
            self.send_error_message(404, "Not found.")
            return
        if experiment is None:
            self.send_error_message(
                503, "Install the packages in requirements.txt to run the experiment"
            )
            return
        try:
            request_bytes = int(self.headers.get("Content-Length", "0"))
            if not 0 < request_bytes <= MAX_REQUEST_BYTES:
                raise ValueError("The request is empty or too large.")
            settings = json.loads(self.rfile.read(request_bytes))
            if self.path == "/api/experiment":
                self.send_content(200, run_experiment(experiment, settings))
            else:
                self.send_content(200, experiment.collect_json())
        except (ValueError, TypeError, KeyError) as error:
            self.send_error_message(400, str(error))
        except Exception as error:
            self.send_error_message(500, f"{type(error).__name__}: {error}")

    def log_message(self, *args):
        """Keep the terminal quiet; errors are shown on the page."""


def create_server(port):
    server = HTTPServer(("127.0.0.1", port), AppHandler)
    server.experiment = load_experiment()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()

    server = create_server(arguments.port)
    print(f"ChemScope is running at http://127.0.0.1:{server.server_port}/")
    if server.experiment is None:
        print("Qiskit is not installed, so only the saved study is available.")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
