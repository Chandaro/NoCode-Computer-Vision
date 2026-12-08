"""Smoke tests — the app must boot and the core API round-trip must work.

Run from anywhere:  python -m pytest backend/tests -q
(uses a throwaway SQLite db — see conftest.py)
"""
from fastapi.testclient import TestClient

import main


def _client():
    return TestClient(main.app)


def test_health():
    with _client() as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_project_crud_round_trip():
    with _client() as c:
        r = c.post("/api/projects", json={"name": "smoke", "classes": ["cat", "dog"]})
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        assert r.json()["classes"] == ["cat", "dog"]

        r = c.get(f"/api/projects/{pid}")
        assert r.status_code == 200
        assert r.json()["name"] == "smoke"

        r = c.get("/api/projects")
        assert any(p["id"] == pid for p in r.json())

        r = c.delete(f"/api/projects/{pid}")
        assert r.status_code == 200
        assert c.get(f"/api/projects/{pid}").status_code == 404


def test_missing_project_404():
    with _client() as c:
        assert c.get("/api/projects/999999").status_code == 404


def test_recon_ply_unknown_job_404():
    with _client() as c:
        assert c.get("/api/reconstruct3d/nope/result.ply").status_code == 404


def test_depth_ply_unknown_result_404():
    with _client() as c:
        assert c.get("/api/depth/pointcloud/nope/data.ply").status_code == 404
