"""Model registry — one aggregated view of every trained model.

Scans all projects for finished YOLO / classification / custom-architecture
runs plus globally registered external models, so users can see at a glance
what checkpoints exist, where they live, how they scored, and whether the
weight file is still on disk.
"""
import json
import os

from fastapi import APIRouter, Depends
from sqlmodel import Session, select

from database import get_session
from models import (
    Project, TrainingRun, ClassificationRun, CustomTrainingRun,
    CustomModelConfig, ExternalModel,
)
from .external_models import describe_model

router = APIRouter(prefix="/registry", tags=["registry"])

_METRIC_KEYS = ("mAP50", "mAP50-95", "precision", "recall", "top1_acc", "top5_acc")


def _metrics_brief(results_json: str) -> dict:
    try:
        m = json.loads(results_json or "{}")
    except Exception:
        return {}
    return {k: m[k] for k in _METRIC_KEYS if isinstance(m.get(k), (int, float))}


def _primary(kind: str, brief: dict):
    """Pick the headline metric for each model kind."""
    if kind == "detection":
        key = "mAP50" if "mAP50" in brief else ("precision" if "precision" in brief else None)
    else:
        key = "top1_acc" if "top1_acc" in brief else None
    if not key:
        return None
    return {"label": key, "value": brief[key]}


def _entry(run, kind, name, project_name, link, brief, path=""):
    return {
        "id":          run.id,
        "kind":        kind,
        "name":        name,
        "project_id":  getattr(run, "project_id", None),
        "project":     project_name,
        "status":      getattr(run, "status", ""),
        "created_at":  getattr(run, "created_at", "") or "",
        "model_path":  path or getattr(run, "model_path", "") or "",
        "model_exists": bool(path or getattr(run, "model_path", "")) and
                        os.path.isfile(path or getattr(run, "model_path", "")),
        "metrics":     brief,
        "primary":     _primary(kind, brief),
        "link":        link,
    }


@router.get("/models")
def list_registry(session: Session = Depends(get_session)):
    projects = {p.id: p.name for p in session.exec(select(Project)).all()}
    cfg_names = {c.id: c.name for c in session.exec(select(CustomModelConfig)).all()}
    entries: list[dict] = []

    for r in session.exec(select(TrainingRun)).all():
        entries.append(_entry(
            r, "detection", r.model_base or "yolo",
            projects.get(r.project_id, "?"),
            f"/projects/{r.project_id}/train",
            _metrics_brief(r.results_json)))

    for r in session.exec(select(ClassificationRun)).all():
        entries.append(_entry(
            r, "classification", r.base_model or "classifier",
            projects.get(r.project_id, "?"),
            f"/projects/{r.project_id}/classify",
            _metrics_brief(r.results_json)))

    for r in session.exec(select(CustomTrainingRun)).all():
        entries.append(_entry(
            r, "custom", cfg_names.get(r.config_id, "custom arch"),
            projects.get(r.project_id, "?"),
            f"/projects/{r.project_id}/custom",
            _metrics_brief(r.results_json)))

    for m in session.exec(select(ExternalModel)).all():
        desc = describe_model(m.model_path)
        entries.append({
            "id":           m.id,
            "kind":         "external",
            "name":         m.name,
            "project_id":   None,
            "project":      None,
            "status":       "ready",
            "created_at":   m.created_at or "",
            "model_path":   m.model_path,
            "model_exists": os.path.exists(m.model_path),
            "metrics":      {},
            "primary":      None,
            "task":         desc.get("task", "unknown"),
            "link":         None,
        })

    entries.sort(key=lambda e: e.get("created_at") or "", reverse=True)
    return entries
