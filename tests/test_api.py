"""Read-only API tests (A-005, A-006, A-007, A-009) and dashboard serving."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentlens.api.app import create_app
from agentlens.datasets import Dataset
from agentlens.evaluators import Contains, ToolCalled
from agentlens.runner import run_experiment
from examples.support_agent.graph import app as baseline_agent
from examples.support_agent.graph import app_degraded


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory, support_dataset: Dataset) -> Path:
    path = tmp_path_factory.mktemp("api") / "api.db"
    for name, agent in (("base", baseline_agent), ("bad", app_degraded)):
        run_experiment(agent, support_dataset, name, [Contains(), ToolCalled()], db_path=path)
    return path


LOCAL = "http://localhost"


@pytest.fixture
def client(database: Path) -> TestClient:
    return TestClient(create_app(database), base_url=LOCAL)


def test_health(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_experiment_list_and_detail(client: TestClient) -> None:
    listed = client.get("/experiments").json()
    assert [e["name"] for e in listed] == ["bad", "base"]
    assert listed[1]["summary"]["evaluators"]["Contains"]["pass_rate"] > 0.5
    detail = client.get("/experiments/base").json()
    assert detail["dataset_name"] == "dataset"
    assert len(detail["dataset_hash"]) == 64
    assert detail["config"]["trials"] == 1


def test_case_filters_and_paging(client: TestClient) -> None:
    everything = client.get("/experiments/base/cases").json()
    assert everything["total"] == 30 and len(everything["items"]) == 30
    page = client.get("/experiments/base/cases?limit=5&offset=28").json()
    assert page["total"] == 30 and len(page["items"]) == 2
    failed = client.get("/experiments/bad/cases?failed=true").json()
    passed = client.get("/experiments/bad/cases?failed=false").json()
    assert failed["total"] + passed["total"] == 30
    assert all(item["failed"] for item in failed["items"])
    tagged = client.get("/experiments/base/cases?tag=orders").json()
    assert tagged["total"] == 6
    assert client.get("/experiments/base/cases?status=error").json()["total"] == 0
    assert client.get("/experiments/base/cases?limit=0").status_code == 422


def test_run_detail_has_nested_spans_and_evaluations(client: TestClient) -> None:
    items = client.get("/experiments/base/cases?tag=orders").json()["items"]
    detail = client.get(f"/runs/{items[0]['id']}").json()
    assert detail["experiment_name"] == "base"
    (root,) = detail["spans"]
    assert [c["name"] for c in root["children"]] == ["router", "retrieve", "answer"]
    tool = root["children"][1]["children"][0]
    assert tool["kind"] == "tool" and tool["duration_ms"] >= 0
    assert {e["evaluator"] for e in detail["evaluations"]} == {"Contains", "ToolCalled"}


def test_compare(client: TestClient) -> None:
    report = client.get("/compare?baseline=base&candidate=bad").json()
    assert report["gate"]["failed"] is True
    assert report["regressed_cases"][0]["candidate_run_id"]


@pytest.mark.parametrize(
    "path",
    [
        "/experiments/ghost",
        "/experiments/ghost/cases",
        "/runs/ghost",
        "/compare?baseline=base&candidate=ghost",
    ],
)
def test_unknown_ids_are_404(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 404
    assert "ghost" in response.json()["detail"]


def test_api_is_read_only(client: TestClient) -> None:
    for method in ("post", "put", "delete", "patch"):
        assert getattr(client, method)("/experiments").status_code == 405


def test_cors(client: TestClient) -> None:
    allowed = client.get("/experiments", headers={"Origin": "http://localhost:5173"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    blocked = client.get("/experiments", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in blocked.headers


def test_large_responses_are_compressed(client: TestClient) -> None:
    response = client.get("/experiments/base/cases", headers={"Accept-Encoding": "gzip"})
    assert response.headers["content-encoding"] == "gzip"
    assert response.json()["total"] == 30


def test_other_host_names_are_refused(client: TestClient) -> None:
    assert client.get("/experiments", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/experiments", headers={"Host": "127.0.0.1:8000"}).status_code == 200


def test_dashboard_and_api_share_paths(database: Path, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<title>dash</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("1", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    client = TestClient(create_app(database, dashboard_dir=dist), base_url=LOCAL)

    page = client.get("/experiments/base", headers={"Accept": "text/html,*/*"})
    assert "<title>dash</title>" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    data = client.get("/experiments/base", headers={"Accept": "application/json"})
    assert data.json()["name"] == "base"
    asset = client.get("/assets/app.js")
    assert asset.text == "1"
    assert "immutable" in asset.headers["cache-control"]
    assert client.get("/favicon.svg").text == "<svg/>"
    for escape in (
        "/..%2Fsecret.txt",
        "/assets/..%2F..%2Fsecret.txt",
        "/%2e%2e/secret.txt",
        "/..%5Csecret.txt",
        "/%5C%5Cattacker.invalid%5Cshare%5Cfile",
    ):
        assert client.get(escape).text != "secret"
