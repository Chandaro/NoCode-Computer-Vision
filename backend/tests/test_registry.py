"""Model registry endpoint aggregation test."""
import json
import os
import tempfile

from fastapi.testclient import TestClient
from sqlmodel import Session

import main
from database import engine
from models import Project, TrainingRun, ClassificationRun, CustomTrainingRun, ExternalModel


def _client():
    return TestClient(main.app)


def test_registry_aggregates_runs_and_external_models():
    with _client() as c:
        r = c.post("/api/projects", json={"name": "reg-test", "classes": ["a", "b"]})
        assert r.status_code == 200, r.text
        pid = r.json()["id"]

        missing = os.path.join(tempfile.gettempdir(), "does_not_exist_xyz.pt")
        with Session(engine) as s:
            s.add(TrainingRun(project_id=pid, status="done", model_base="yolov8n.pt",
                              model_path=missing,
                              results_json=json.dumps({"mAP50": 0.8123, "precision": 0.7}),
                              created_at="2026-12-09T01:00:00"))
            s.add(ClassificationRun(project_id=pid, status="done", base_model="resnet18",
                                    model_path=missing,
                                    results_json=json.dumps({"top1_acc": 0.93}),
                                    created_at="2026-12-08T01:00:00"))
            s.add(ExternalModel(name="hf-model", model_path=tempfile.gettempdir(),
                                created_at="2026-12-07T01:00:00"))
            s.commit()

        r = c.get("/api/registry/models")
        assert r.status_code == 200, r.text
        entries = r.json()
        kinds = {e["kind"] for e in entries}
        assert {"detection", "classification", "external"} <= kinds

        det = next(e for e in entries if e["kind"] == "detection")
        assert det["project"] == "reg-test"
        assert det["primary"] == {"label": "mAP50", "value": 0.8123}
        assert det["model_exists"] is False
        assert det["link"] == f"/projects/{pid}/train"

        cls = next(e for e in entries if e["kind"] == "classification")
        assert cls["primary"]["label"] == "top1_acc"

        # newest first
        dates = [e["created_at"] for e in entries]
        assert dates == sorted(dates, reverse=True)
