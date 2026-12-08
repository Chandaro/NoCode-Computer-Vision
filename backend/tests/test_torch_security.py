"""Security scoping of the torch.load patch installed by main.py.

Trusted roots (backend/, project root) load permissively so ultralytics
checkpoints keep working; every other path must keep PyTorch's safe
weights_only=True behaviour.
"""
import os
import tempfile

import pytest
import torch

import main


class _Payload:
    """Non-tensor object: only full-pickle deserialisation can restore it."""

    def __init__(self):
        self.x = 1


def _save_pt(path):
    torch.save({"w": [1.0, 2.0], "meta": _Payload()}, path)


def test_is_trusted_path():
    runs = os.path.join(main._BACKEND_DIR, "runs", "best.pt")
    assert main._is_trusted_path(runs)
    assert main._is_trusted_path(os.path.join(main._PROJECT_ROOT, "yolov8n.pt"))
    assert not main._is_trusted_path(os.path.join(tempfile.gettempdir(), "evil.pt"))
    assert not main._is_trusted_path(None)


def test_untrusted_path_stays_safe():
    d = tempfile.mkdtemp(prefix="nocodecv_sec_")
    p = os.path.join(d, "evil.pt")
    _save_pt(p)
    # Same file loads fine when permissive loading is explicitly requested,
    # so the failure below must come from the weights_only policy, not a
    # corrupt file.
    with main.permissive_torch_load():
        assert isinstance(torch.load(p, map_location="cpu")["meta"], _Payload)
    with pytest.raises(Exception):
        torch.load(p, map_location="cpu")


def test_trusted_path_loads_permissively():
    p = os.path.join(main._BACKEND_DIR, "runs", "_sec_test.pt")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    try:
        _save_pt(p)
        obj = torch.load(p, map_location="cpu")
        assert isinstance(obj["meta"], _Payload)
    finally:
        if os.path.exists(p):
            os.remove(p)


def test_explicit_permissive_kwarg_on_untrusted_path_is_forced_safe():
    d = tempfile.mkdtemp(prefix="nocodecv_sec_")
    p = os.path.join(d, "sneaky.pt")
    _save_pt(p)
    with pytest.raises(Exception):
        torch.load(p, map_location="cpu", weights_only=False)
