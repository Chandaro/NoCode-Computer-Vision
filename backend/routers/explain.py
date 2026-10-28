from fastapi import APIRouter, UploadFile, File, HTTPException, Form, Depends
from fastapi.responses import Response
from sqlmodel import Session
from collections import OrderedDict
from typing import Optional
import os, io, uuid, threading

from database import get_session
from models import TrainingRun

# "See Inside the Model": run one image through a YOLO detector, keep every layer's
# output, and let the user look at (a) EigenCAM heatmaps of where a layer "looks" and
# (b) the individual feature maps (channels) each layer produces.
router = APIRouter(tags=["explain"])

PRETRAINED = ["yolo26n.pt", "yolo26s.pt", "yolo11n.pt", "yolo11s.pt"]
EXPLAIN_SIZE = 640   # square input for the activation pass, so maps resize straight back
MAX_RESULTS  = 4     # each result keeps every layer's activations (~22 MB for nano models)

_models:  dict = {}                # model path → YOLO instance
_results: OrderedDict = OrderedDict()
# Forward hooks write into a shared dict, so one activation pass at a time.
_lock = threading.Lock()


def _load(model_path: str):
    if model_path not in _models:
        try:
            from ultralytics import YOLO
            _models[model_path] = YOLO(model_path)
        except Exception as exc:
            raise HTTPException(503, f"Could not load the model. The first use downloads it, "
                                     f"so check your internet connection. ({exc})")
    return _models[model_path]


def _resolve_model(model_name: str, run_id: Optional[int], project_id: Optional[int],
                   session: Session) -> tuple[str, str]:
    """Return (path to load, label to show). Trained runs are looked up by id, never by a
    client-supplied path, because loading a .pt file runs pickle code."""
    if run_id is not None:
        run = session.get(TrainingRun, run_id)
        if not run or run.project_id != project_id or run.status != "done" \
                or not run.model_path or not os.path.isfile(run.model_path):
            raise HTTPException(404, "That training run has no finished model to look inside.")
        return run.model_path, f"Run #{run.id} ({run.model_base})"
    if model_name not in PRETRAINED:
        raise HTTPException(400, f"Choose one of: {', '.join(PRETRAINED)}, or one of your trained runs.")
    return model_name, model_name


def _eigencam(act, out_w: int, out_h: int):
    """First principal component of a layer's activations, as an (out_h, out_w) map in 0–1.
    EigenCAM needs no gradients or class choice, so it works for any layer."""
    import torch, cv2
    a = act.float()
    c, h, w = a.shape
    m  = a.reshape(c, -1).T            # pixels × channels
    mc = m - m.mean(0)
    _, _, vh = torch.linalg.svd(mc, full_matrices=False)
    cam = mc @ vh[0]
    # SVD's sign is arbitrary: point "hot" towards where the layer fires most strongly.
    if torch.corrcoef(torch.stack([cam, m.norm(dim=1)]))[0, 1] < 0:
        cam = -cam
    cam = cam.reshape(h, w).clamp(min=0)
    cam = cam / (cam.max() + 1e-8)
    return cv2.resize(cam.numpy(), (out_w, out_h))


def _png(arr_bgr) -> Response:
    import cv2
    ok, buf = cv2.imencode(".png", arr_bgr)
    return Response(buf.tobytes(), media_type="image/png",
                    headers={"Cache-Control": "no-store"})


def _get_result(result_id: str) -> dict:
    res = _results.get(result_id)
    if not res:
        raise HTTPException(404, "This result has expired. Run the image again.")
    return res


# ─── Run an image through the model ───────────────────────────────────────────
@router.post("/explain/run")
async def explain_run(
    file:       UploadFile = File(...),
    model_name: str   = Form("yolo26n.pt"),
    run_id:     Optional[int] = Form(None),
    project_id: Optional[int] = Form(None),
    conf:       float = Form(0.25),
    session:    Session = Depends(get_session),
):
    import numpy as np, torch, cv2
    from PIL import Image as PILImage

    path, label = _resolve_model(model_name, run_id, project_id, session)
    try:
        rgb = np.array(PILImage.open(io.BytesIO(await file.read())).convert("RGB"))
    except Exception:
        raise HTTPException(400, "That file is not an image the app can read.")
    ih, iw = rgb.shape[:2]
    # Heatmaps are drawn at most 1024 px wide; the browser scales them over the photo.
    scale  = min(1.0, 1024 / iw)
    out_w, out_h = max(1, round(iw * scale)), max(1, round(ih * scale))

    model = _load(path)
    if model.task not in ("detect", "segment"):
        raise HTTPException(400, f"This page explains detection and segmentation models; "
                                 f"this one is a '{model.task}' model.")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with _lock:
        # 1) Normal prediction for the boxes (handles letterboxing itself).
        try:
            pred = model.predict(rgb, conf=conf, verbose=False, device=0 if device == "cuda" else "cpu")
        except RuntimeError:
            device = "cpu"
            pred = model.predict(rgb, conf=conf, verbose=False, device="cpu")

        # 2) Activation pass on a square resize, with a hook on every layer.
        net  = model.model.eval()
        acts: dict = {}
        hooks = [layer.register_forward_hook(
                     lambda _m, _i, out, k=k: acts.__setitem__(k, out))
                 for k, layer in enumerate(net.model)]
        try:
            x = cv2.resize(rgb, (EXPLAIN_SIZE, EXPLAIN_SIZE))
            t = torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0)
            p = next(net.parameters())
            with torch.no_grad():
                net(t.to(p.device, p.dtype))
        finally:
            for h in hooks:
                h.remove()

    layers, stored = [], {}
    for k, layer in enumerate(net.model):
        out = acts.get(k)
        if not torch.is_tensor(out) or out.dim() != 4:
            continue   # the Detect / Segment head returns a tuple, not a feature map
        stored[k] = out[0].detach().to("cpu", torch.float16)
        c, h, w = stored[k].shape
        frm = layer.f if isinstance(layer.f, list) else [layer.f]
        layers.append({"index": k, "type": type(layer).__name__, "channels": c,
                       "height": h, "width": w,
                       "inputs": [k + f if f < 0 else f for f in frm]})
    head = net.model[-1].f
    head_layers = [f for f in (head if isinstance(head, list) else [head]) if f in stored]

    r = pred[0]
    detections = [{
        "x": round(b[0], 4), "y": round(b[1], 4),
        "w": round(b[2] - b[0], 4), "h": round(b[3] - b[1], 4),
        "conf": round(float(cf), 3), "class_name": r.names.get(int(c), str(int(c))),
    } for b, cf, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf, r.boxes.cls)]

    result_id = uuid.uuid4().hex
    _results[result_id] = {"acts": stored, "head": head_layers, "dets": detections,
                           "out_w": out_w, "out_h": out_h}
    while len(_results) > MAX_RESULTS:
        _results.popitem(last=False)

    return {"result_id": result_id, "model": label, "device": device,
            "image_w": iw, "image_h": ih, "detections": detections,
            "layers": layers, "head_layers": head_layers}


# ─── Heatmap: where does a layer (or the whole detector) look? ────────────────
@router.get("/explain/{result_id}/heatmap")
def explain_heatmap(result_id: str, layer: int = -1, focus: bool = False):
    """layer=-1 averages the layers that feed the detection head ("what the detector
    looks at"). focus=true keeps only the inside of each detected box, rescaled per box."""
    import numpy as np, cv2
    res = _get_result(result_id)
    w, h = res["out_w"], res["out_h"]
    keys = res["head"] if layer == -1 else [layer]
    if any(k not in res["acts"] for k in keys):
        raise HTTPException(404, f"Layer {layer} has no feature map to show.")
    cam = np.mean([_eigencam(res["acts"][k], w, h) for k in keys], axis=0)

    if focus and res["dets"]:
        focused = np.zeros_like(cam)
        for d in res["dets"]:
            x1, y1 = int(d["x"] * w), int(d["y"] * h)
            x2, y2 = max(x1 + 1, int((d["x"] + d["w"]) * w)), max(y1 + 1, int((d["y"] + d["h"]) * h))
            box = cam[y1:y2, x1:x2]
            focused[y1:y2, x1:x2] = np.maximum(focused[y1:y2, x1:x2], box / (box.max() + 1e-8))
        cam = focused

    return _png(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET))


# ─── Feature maps: what individual channels in a layer respond to ────────────
@router.get("/explain/{result_id}/features")
def explain_features(result_id: str, layer: int, count: int = 16):
    """Grid of the `count` most active channels of one layer, each scaled to its own
    0–1 range (bright = this filter fired here)."""
    import numpy as np, cv2, math
    res = _get_result(result_id)
    act = res["acts"].get(layer)
    if act is None:
        raise HTTPException(404, f"Layer {layer} has no feature map to show.")
    a = act.float()
    count = max(1, min(count, 64, a.shape[0]))
    order = a.mean(dim=(1, 2)).argsort(descending=True)[:count]
    cols  = math.ceil(math.sqrt(count))
    rows  = math.ceil(count / cols)
    tile, gap = 120, 4
    grid = np.full((rows * (tile + gap) - gap, cols * (tile + gap) - gap, 3), 24, np.uint8)
    for n, ch in enumerate(order.tolist()):
        fm = a[ch]
        # Percentile stretch: a few extreme pixels would otherwise wash the tile out.
        lo, hi = np.percentile(fm.numpy(), (2, 98))
        fm = (np.clip((fm.numpy() - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)
        fm = cv2.applyColorMap(cv2.resize(fm, (tile, tile), interpolation=cv2.INTER_NEAREST
                                          if fm.shape[0] < tile else cv2.INTER_AREA),
                               cv2.COLORMAP_VIRIDIS)
        r, c = divmod(n, cols)
        grid[r * (tile + gap): r * (tile + gap) + tile, c * (tile + gap): c * (tile + gap) + tile] = fm
    return _png(grid)
