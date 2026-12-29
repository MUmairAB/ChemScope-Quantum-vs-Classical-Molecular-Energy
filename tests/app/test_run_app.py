"""Check the local server: pages, study data, the experiment, and refused requests."""

import http.client
import json
from threading import Thread

import pytest

import run_app


@pytest.fixture(scope="module")
def server():
    app_server = run_app.create_server(0)
    Thread(target=app_server.serve_forever, daemon=True).start()
    yield app_server
    app_server.shutdown()
    app_server.server_close()


def request(server, method, path, value=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    body = None if value is None else json.dumps(value)
    connection.request(method, path, body, headers or {})
    response = connection.getresponse()
    content = response.read()
    connection.close()
    return response.status, content


def test_page_and_all_its_files_load(server):
    status, page = request(server, "GET", "/")
    assert status == 200 and b'src="/main.js"' in page
    for path in run_app.page_files():
        assert request(server, "GET", path)[0] == 200


def test_study_and_report_are_checked_and_returned(server):
    study = json.loads(request(server, "GET", "/api/study")[1])
    report = json.loads(request(server, "GET", "/api/report")[1])
    assert study["ok"] and len(study["payload"]["replicates"]) == 4
    assert study["payload"]["provenance"]["report"]["status"] == "matches"
    assert report["ok"] and report["payload"]["text"].startswith("# ChemScope study")


def test_experiment_runs_once_per_page_load(server):
    request(server, "GET", "/")
    settings = {"shots": 512, "cap": 2}
    status, content = request(server, "POST", "/api/experiment", settings)
    record = json.loads(content)
    assert status == 200 and record["status"] == "complete"
    assert record["analysis"]["selection"]["total_shots"] == 512
    status, content = request(server, "POST", "/api/experiment", settings)
    assert status == 400 and "Reload the page" in json.loads(content)["error"]

    request(server, "GET", "/")
    assert request(server, "POST", "/api/experiment", {"shots": 128, "cap": 4})[0] == 200


def test_study_opens_without_qiskit(server, monkeypatch):
    monkeypatch.setattr(run_app, "load_experiment", lambda: None)
    assert request(server, "GET", "/")[0] == 200
    assert json.loads(request(server, "GET", "/api/study")[1])["ok"]
    status, content = request(
        server, "POST", "/api/experiment", {"shots": 512, "cap": 2}
    )
    assert status == 503 and "requirements.txt" in json.loads(content)["error"]


def test_other_websites_files_and_bad_settings_are_refused(server):
    settings = {"shots": 512, "cap": 2}
    foreign_origin = {"Origin": "http://example.com"}
    request(server, "GET", "/")
    assert (
        request(server, "POST", "/api/experiment", settings, foreign_origin)[0] == 403
    )
    assert request(server, "GET", "/", headers={"Host": "example.com"})[0] == 403
    assert request(server, "GET", "/chemscope_lab.py")[0] == 404
    assert request(server, "POST", "/api/other", settings)[0] == 404
    assert request(server, "POST", "/api/experiment", {"shots": 5, "cap": 2})[0] == 400
    assert request(server, "POST", "/api/experiment", {})[0] == 400
