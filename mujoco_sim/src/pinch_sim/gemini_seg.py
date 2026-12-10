"""Open-vocabulary instance segmentation of a colour frame with the Gemini API (stage 2).

Gemini proposes WHICH pixels belong to which object and a short name; positions, sizes and clearances are measured
from depth afterwards (scene_objects.py). A wrong or missing mask must not make an obstacle disappear: depth blobs
that no mask covers stay obstacles there.

Request: REST generateContent (no SDK: the simulator's environment is pinned, see requirements.lock), the image
inline as PNG, an open prompt (no class list), JSON output. The key comes from $GEMINI_API_KEY or the private file
~/.config/pinch_khu/env (line GEMINI_API_KEY=...); it is never printed or logged.

Output format (Gemini image-understanding docs, 2026-11): a JSON list of {"box_2d": [y0, x0, y1, x1] normalised to
0..1000, "mask": ..., "label": ...}. The docs give the mask both as "base64 encoded png that is a probability map with
values between 0 and 255" inside the box, and (in a schema example) as a polygon of [x, y] points normalised to 0..1000.
Measured 2026-11-23 on a simulated frame: gemini-3-flash-preview returns polygons in [y, x] order (like box_2d);
gemini-3.5-flash returned the box again as "mask" (4 numbers, no mask); gemini-2.5-flash is closed to new keys (404).
The same model and prompt also answered with the box repeated as "mask" and with a flat [y, x, y, x, ...] list on
other frames. So: the request carries a response schema (mask = list of [y, x] points) with the prompt asking for an
outline polygon (without the schema if the API refuses it); the polygon order is decided by which reading fits the
item's own box (bounding-box IoU >= 0.5); a flat list of an even number (>= 6) is read as points; a "mask" equal to
the box (or missing) is kept as format "box" (scene_objects then takes the largest raised blob inside the box). A
polygon that lies inside its box but covers only part of it (seen: only the top ellipse of a cylinder) is kept as
"<order>_partial" with the polygon as a hint: scene_objects takes the raised blob in the box that overlaps it most. A box
outside the image, an empty or image-sized mask, an undecodable PNG are dropped with the reason. Every parse records
PARSER_VERSION and the model name.

Usage log: every request appends one JSON line to ~/.cache/pinch_khu/gemini_usage.jsonl ($PINCH_KHU_GEMINI_LOG): UTC
time, model, HTTP status, latency, and for a 429 the quota id, its limit and Google's retry delay. No key, image or
prompt. There is no API that tells the remaining quota (the free tier counts requests per day per project per model
and resets at midnight Pacific time), so this log is what the Claude Code status mod `gemini-quota` reads.

Image conventions: the frame is sent exactly as the simulator shows it (rotate_180 applied, Astra colour not
mirrored), so the masks are in the same pixel grid as the RGB->depth registration.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PARSER_VERSION = 4              # 2: polygon order from the box; 3: flat lists, box-only; 4: partial polygons
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-3-flash-preview"
# 2026-11-23: the real desk is white and the robot stands on a wooden board at the image's right; the wall, shelves,
# boxes and other tables behind the desk are not objects on it ("책상 위만"), and the robot is never one ("화면
# 오른쪽 로봇은 세그멘테이션 하지 마"). scene_objects also leaves them out by geometry (desk area, robot zone).
PROMPT = ("Give the segmentation masks for every separate physical object standing or lying on the top of the table "
          "that the robot arm stands on. "
          "Do not include: the table itself; the robot arm that stands on a plate or board on this table (a white arm, "
          "on the right side of the image on the real desk), its plate or board and its cables; anything that is not "
          "on this table top (the floor, walls, shelves, boxes, bags, furniture or other tables in the background). "
          "Output a JSON list of segmentation masks where each entry contains the 2D bounding box in the key "
          "\"box_2d\" as [y0, x0, y1, x1] normalized to 0-1000, the segmentation mask in key \"mask\" as the "
          "object's outline polygon: a list of at least 12 [y, x] points normalized to 0-1000 that follow the visible "
          "edge of the object, and the text label in the key \"label\". "
          "Use short descriptive labels with the colour, for example \"red cup\".")
SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
    "mask": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
    "label": {"type": "STRING"}}, "required": ["box_2d", "mask", "label"]}}


@dataclass
class SegObject:
    label: str
    box_xyxy: tuple                      # pixels (x0, y0, x1, y1), exclusive ends
    mask: np.ndarray                     # (H, W) bool, full image (for "box" / "*_partial": the whole box)
    mask_format: str                     # "png" | "polygon_yx" | "polygon_xy" | "box" | "polygon_.._partial"
    hint: np.ndarray | None = None       # partial polygon inside the box (its blob is chosen downstream)
    rgb_area: int = 0                    # set when the mask was moved onto another pixel grid (the depth image):
    desk_xy: tuple | None = None         #   the colour mask's area, and its x, y range on the desk plane (world)

    @property
    def area(self) -> int:
        return int(self.mask.sum())


@dataclass
class SegResult:
    objects: list
    model: str
    latency_s: float
    raw_text: str
    dropped: list = field(default_factory=list)       # [(index, reason)]
    parser_version: int = PARSER_VERSION
    error: str = ""

    def summary(self) -> dict:
        return {"model": self.model, "latency_s": round(self.latency_s, 2), "objects": [
            {"label": o.label, "box_xyxy": list(o.box_xyxy), "area_px": o.area, "mask_format": o.mask_format}
            for o in self.objects], "dropped": self.dropped, "parser_version": self.parser_version,
            "error": self.error}


def usage_log_path() -> Path:
    return Path(os.environ.get("PINCH_KHU_GEMINI_LOG") or Path.home() / ".cache" / "pinch_khu" / "gemini_usage.jsonl")


def _log_usage(entry: dict) -> None:
    """One line per request; never lets a logging problem fail the request."""
    try:
        path = usage_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _quota_details(doc: dict) -> dict:
    """quota id / limit / retry delay (s) from a 429's error.details, if present."""
    out: dict = {}
    for det in (doc.get("error") or {}).get("details") or []:
        t = str(det.get("@type", ""))
        if t.endswith("QuotaFailure"):
            v = (det.get("violations") or [{}])[0]
            out.update(quota_id=v.get("quotaId"), limit=v.get("quotaValue"),
                       quota_model=(v.get("quotaDimensions") or {}).get("model"))
        elif t.endswith("RetryInfo"):
            try:
                out["retry_s"] = float(str(det.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                pass
    return out


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    p = Path(os.environ.get("PINCH_KHU_ENV") or Path.home() / ".config" / "pinch_khu" / "env")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    raise RuntimeError(f"GEMINI_API_KEY is not set (environment or {p})")


def generation_config(model: str) -> dict:
    """JSON output; little or no thinking (segmentation is a perception task, latency matters)."""
    cfg: dict = {"responseMimeType": "application/json", "temperature": 0.5}
    if model.startswith("gemini-2.5"):
        cfg["thinkingConfig"] = {"thinkingBudget": 0}
    elif model.startswith("gemini-3"):
        cfg["thinkingConfig"] = {"thinkingLevel": "low"}
    return cfg


def request(image_bgr: np.ndarray, *, model: str = DEFAULT_MODEL, prompt: str = PROMPT, key: str | None = None,
            timeout_s: float = 90.0, schema: bool = True) -> tuple[str, float]:
    """(response text, latency s). Raises RuntimeError with the HTTP status and the API's message on failure."""
    ok, png = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("could not encode the image")
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/png",
                                                     "data": base64.b64encode(png.tobytes()).decode()}},
                                    {"text": prompt}]}],
            "generationConfig": dict(generation_config(model), **({"responseSchema": SCHEMA} if schema else {}))}
    req = urllib.request.Request(API.format(model=model), data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key or api_key()})
    return _send(req, model, timeout_s)


def _send(req, model: str, timeout_s: float) -> tuple[str, float]:
    t0 = time.monotonic()
    entry = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ts": time.time(), "model": model}
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            doc = json.load(r)
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            det = _quota_details(json.loads(raw))
        except ValueError:
            det = {}
        _log_usage(dict(entry, status=e.code, latency_s=round(time.monotonic() - t0, 2), **det))
        extra = (f" [quota {det.get('quota_id')} limit {det.get('limit')}, retry in {det['retry_s'] / 3600:.1f} h]"
                 if "retry_s" in det else "")
        raise RuntimeError(f"Gemini HTTP {e.code}{extra}: {raw[:300]}") from None
    except (urllib.error.URLError, OSError) as e:
        _log_usage(dict(entry, status="network", latency_s=round(time.monotonic() - t0, 2)))
        raise RuntimeError(f"Gemini request failed: {e}") from None
    dt = time.monotonic() - t0
    _log_usage(dict(entry, status=200, latency_s=round(dt, 2)))
    parts = ((doc.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        raise RuntimeError(f"Gemini returned no text (finishReason "
                           f"{(doc.get('candidates') or [{}])[0].get('finishReason')})")
    return text, dt


def _json_items(text: str) -> list:
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    doc = json.loads(t)
    if isinstance(doc, dict):
        for k in ("boxes", "masks", "objects", "segmentation_masks", "items"):
            if isinstance(doc.get(k), list):
                return doc[k]
        raise ValueError(f"JSON object without a list ({list(doc)[:5]})")
    if not isinstance(doc, list):
        raise ValueError("JSON is not a list")
    return doc


def _flat_points(raw):
    """[a, b, a, b, ...] (even length >= 6, numbers) -> [[a, b], ...], else None."""
    if isinstance(raw, list) and len(raw) >= 6 and len(raw) % 2 == 0 and \
            all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        return [[raw[i], raw[i + 1]] for i in range(0, len(raw), 2)]
    return None


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _polygon_xy(raw, box_yxyx) -> tuple[np.ndarray, str]:
    """Polygon points as (x, y) normalised 0..1000, whichever of the two readings fits the item's box."""
    P = np.array([[float(p[0]), float(p[1])] for p in raw])
    if not np.all(np.isfinite(P)):
        raise ValueError("polygon has non-finite points")
    y0, x0, y1, x1 = box_yxyx
    box = (x0, y0, x1, y1)
    fits = {}
    for name, xy in (("polygon_yx", P[:, ::-1]), ("polygon_xy", P)):
        fits[name] = (_box_iou((xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()), box), xy)
    name = max(fits, key=lambda k: fits[k][0])
    if fits[name][0] >= 0.5:
        return fits[name][1], name
    # a partial outline (e.g. only the top face) must at least lie inside its box
    tol = 0.02 * max(x1 - x0, y1 - y0) + 5
    inside = {k: v for k, v in fits.items() if v[1][:, 0].min() >= x0 - tol and v[1][:, 0].max() <= x1 + tol and
              v[1][:, 1].min() >= y0 - tol and v[1][:, 1].max() <= y1 + tol}
    if inside:
        name = max(inside, key=lambda k: inside[k][0])
        return inside[name][1], name + "_partial"
    raise ValueError(f"polygon does not fit its box (IoU {fits[name][0]:.2f}) and is not inside it")


def parse(text: str, width: int, height: int, *, max_area_frac: float = 0.35, min_area_px: int = 30
          ) -> tuple[list[SegObject], list]:
    """Gemini's JSON -> full-image bool masks. Returns (objects, dropped [(index, reason)])."""
    items = _json_items(text)
    out, dropped = [], []
    for i, it in enumerate(items):
        try:
            if not isinstance(it, dict):
                raise ValueError("item is not an object")
            box = [float(v) for v in it.get("box_2d", [])]
            if len(box) != 4 or not all(np.isfinite(box)):
                raise ValueError(f"box_2d {it.get('box_2d')!r}")
            y0, x0, y1, x1 = box
            if not (0 <= y0 < y1 <= 1000 and 0 <= x0 < x1 <= 1000):
                raise ValueError(f"box_2d outside 0..1000 or empty: {box}")
            X0, Y0 = int(np.floor(x0 / 1000 * width)), int(np.floor(y0 / 1000 * height))
            X1, Y1 = int(np.ceil(x1 / 1000 * width)), int(np.ceil(y1 / 1000 * height))
            X1, Y1 = min(max(X1, X0 + 1), width), min(max(Y1, Y0 + 1), height)
            mask = np.zeros((height, width), bool)
            hint = None
            raw = it.get("mask")
            if isinstance(raw, str) and raw:
                b64 = raw.split(",", 1)[1] if raw.startswith("data:") else raw
                png = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_GRAYSCALE)
                if png is None:
                    raise ValueError("mask is not a decodable PNG")
                prob = cv2.resize(png, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_LINEAR)
                mask[Y0:Y1, X0:X1] = prob > 127
                fmt = "png"
            elif isinstance(raw, list) and len(raw) >= 3 and all(isinstance(p, (list, tuple)) and len(p) == 2
                                                                  for p in raw) or _flat_points(raw):
                pts, fmt = _polygon_xy(_flat_points(raw) or raw, (y0, x0, y1, x1))
                m8 = np.zeros((height, width), np.uint8)
                px = np.column_stack([pts[:, 0] / 1000 * width, pts[:, 1] / 1000 * height])
                cv2.fillPoly(m8, [np.round(px).astype(np.int32)], 1)
                mask = m8.astype(bool)
                if fmt.endswith("_partial"):
                    hint = mask
                    mask = np.zeros((height, width), bool)
                    mask[Y0:Y1, X0:X1] = True
            elif raw is None or (isinstance(raw, list) and len(raw) == 4 and
                                 np.allclose([float(v) for v in raw], box, atol=2)):
                mask[Y0:Y1, X0:X1] = True                         # box only: refined from depth downstream
                fmt = "box"
            else:
                raise ValueError(f"mask missing or of unknown form ({type(raw).__name__})")
            area = int(mask.sum())
            if area < min_area_px:
                raise ValueError(f"mask too small ({area} px)")
            if area > max_area_frac * width * height:
                raise ValueError(f"mask covers {area / (width * height):.0%} of the image (table/background?)")
            label = str(it.get("label", "")).strip() or "unknown"
            out.append(SegObject(label, (X0, Y0, X1, Y1), mask, fmt, hint))
        except (ValueError, TypeError, KeyError, base64.binascii.Error) as exc:
            dropped.append((i, str(exc)[:120]))
    return out, dropped


def segment(image_bgr: np.ndarray, *, model: str = DEFAULT_MODEL, prompt: str = PROMPT, key: str | None = None,
            timeout_s: float = 30.0, retries: int = 2, schema: bool = True) -> SegResult:
    """Call Gemini and parse. Errors (network, HTTP, bad JSON) come back as SegResult.error with no objects: the
    caller then has only the depth obstacles and must not treat the scene as empty.

    A request that times out or loses the network is tried once more: 2026-11-23 17:53 one request hung for the
    whole 90 s and the scan came back with every object unnamed, while the same frame and prompt answered in 10 s at
    17:58 (answers take 4-12 s). From 18:03 every segmentation request hung (old and new prompt, PNG and JPEG,
    another model) while a short question about a small image answered in 3 s: Google's side. A hung request still
    counts against the 20 a day, so only one more try (each waits timeout_s = 30 s)."""
    h, w = image_bgr.shape[:2]
    hung = 0
    for attempt in range(retries + 2):
        try:
            text, dt = request(image_bgr, model=model, prompt=prompt, key=key, timeout_s=timeout_s, schema=schema)
            break
        except (RuntimeError, OSError, ValueError) as exc:
            if schema and "HTTP 400" in str(exc) and "chema" in str(exc):
                schema = False                                       # this model refuses the schema: plain JSON
                continue
            net = "request failed" in str(exc)                   # timeout / network: _send's RuntimeError
            busy = "HTTP 503" in str(exc) or ("HTTP 429" in str(exc) and "PerDay" not in str(exc)) or \
                (net and hung == 0)
            hung += net
            if attempt < retries and busy:         # a used-up DAILY quota does not come back in seconds
                time.sleep(2.0 * (attempt + 1))                      # busy: a short back-off, then again
                continue
            return SegResult([], model, 0.0, "", error=str(exc)[:300])
    try:
        objs, dropped = parse(text, w, h)
    except (ValueError, json.JSONDecodeError) as exc:
        return SegResult([], model, dt, text, error=f"unparsable response: {exc}"[:300])
    return SegResult(objs, model, dt, text, dropped)


def ping(model: str = DEFAULT_MODEL, key: str | None = None) -> str:
    """A one-word text request (no image): uses one request of the day's quota when there is quota left; when the
    quota is used up it costs nothing and the 429 (logged) says until when."""
    body = {"contents": [{"parts": [{"text": "Reply with OK."}]}], "generationConfig": {"maxOutputTokens": 5}}
    req = urllib.request.Request(API.format(model=model), data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key or api_key()})
    try:
        _send(req, model, 30.0)
        return "ok"
    except RuntimeError as exc:
        return str(exc)[:200]
