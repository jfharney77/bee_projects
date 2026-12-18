"""Bee detection with a YOLOv8 model run through ONNX Runtime.

The model (maryammeda/apiarist-honey-bee-detector) has four classes:
Queen, Worker, Drone and Varroa. Photos are run once whole and again as
overlapping tiles so that small bees on a full frame are still found.

The model is sensitive to which way a bee is facing, so the whole photo is
also run flipped and rotated (eight orientations) and the results merged.
A queen is only reported when several orientations agree on her.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "honey_bee_detector.onnx"
CLASS_NAMES = ["Worker", "Drone", "Queen", "Varroa"]  # model class order
INPUT_SIZE = 640
CONF = {"Worker": 0.25, "Drone": 0.55, "Varroa": 0.30, "Queen": 0.15}
MIN_CONF = min(CONF.values())
NMS_IOU = 0.5
QUEEN_MIN_SCORE = 0.2   # mean Queen confidence over the eight orientations
QUEEN_MIN_VOTES = 3     # orientations that must see her
MIN_TILE = 352          # smaller tiles cost a lot of time for few extra bees
WORKER, DRONE, QUEEN, VARROA = range(4)
# The eight flips/rotations of a square: (transpose, flip x, flip y)
ORIENTATIONS = [(t, fx, fy) for t in (0, 1) for fx in (0, 1) for fy in (0, 1)]

_session: ort.InferenceSession | None = None


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "box": [round(v, 1) for v in self.box],
        }


def session() -> ort.InferenceSession:
    global _session
    if _session is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        _session = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    return _session


def _letterbox(img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = INPUT_SIZE / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
    left, top = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, left, top


def _run(img: np.ndarray, ox: int = 0, oy: int = 0) -> np.ndarray:
    """Detect in one BGR crop. Returns rows of x1, y1, x2, y2, conf, class."""
    canvas, scale, left, top = _letterbox(img)
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    sess = session()
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].T  # (n, 4 + classes)
    scores = out[:, 4:]
    cls = scores.argmax(1)
    conf = scores.max(1)
    keep = conf >= MIN_CONF
    out, cls, conf = out[keep], cls[keep], conf[keep]
    cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    x1 = (cx - bw / 2 - left) / scale + ox
    y1 = (cy - bh / 2 - top) / scale + oy
    x2 = (cx + bw / 2 - left) / scale + ox
    y2 = (cy + bh / 2 - top) / scale + oy
    return np.stack([x1, y1, x2, y2, conf, cls.astype(np.float32)], 1)


def _oriented(img: np.ndarray, t: int, fx: int, fy: int) -> np.ndarray:
    if t:
        img = img.transpose(1, 0, 2)
    if fx:
        img = img[:, ::-1]
    if fy:
        img = img[::-1]
    return np.ascontiguousarray(img)


def _run_oriented(img: np.ndarray, orientation: tuple[int, int, int]) -> np.ndarray:
    """Detect in a flipped/rotated copy and map the boxes back onto `img`."""
    t, fx, fy = orientation
    turned = _oriented(img, t, fx, fy)
    th, tw = turned.shape[:2]
    r = _run(turned)
    x1, y1, x2, y2 = r[:, 0].copy(), r[:, 1].copy(), r[:, 2].copy(), r[:, 3].copy()
    if fy:
        y1, y2 = th - y2, th - y1
    if fx:
        x1, x2 = tw - x2, tw - x1
    if t:
        x1, y1, x2, y2 = y1, x1, y2, x2
    r[:, 0], r[:, 1], r[:, 2], r[:, 3] = x1, y1, x2, y2
    return r


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-6)


def _queen_clusters(per_orientation: list[np.ndarray]) -> list[dict]:
    """Group Queen boxes that different orientations put in the same place."""
    clusters: list[dict] = []
    for i, rows in enumerate(per_orientation):
        q = rows[rows[:, 5] == QUEEN]
        for row in q[q[:, 4].argsort()[::-1]]:
            for c in clusters:
                if _iou(c["box"], row[None, :4])[0] >= 0.4:
                    c["conf"][i] = max(c["conf"].get(i, 0.0), float(row[4]))
                    if row[4] > c["best"]:
                        c["best"], c["box"] = float(row[4]), row[:4].copy()
                    break
            else:
                clusters.append({"box": row[:4].copy(), "best": float(row[4]), "conf": {i: float(row[4])}})
    for c in clusters:
        c["votes"] = len(c["conf"])
        c["score"] = sum(c["conf"].values()) / len(per_orientation)
    return sorted(clusters, key=lambda c: c["score"], reverse=True)


def _verify_queen(img: np.ndarray, box: np.ndarray) -> dict | None:
    """Re-examine a queen candidate from a tile in all eight orientations."""
    h, w = img.shape[:2]
    side = int(max(4 * max(box[2] - box[0], box[3] - box[1]), 200))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(np.clip(cx - side / 2, 0, max(w - side, 0)))
    y0 = int(np.clip(cy - side / 2, 0, max(h - side, 0)))
    crop = img[y0:y0 + side, x0:x0 + side]
    local = box - np.array([x0, y0, x0, y0])
    for c in _queen_clusters([_run_oriented(crop, o) for o in ORIENTATIONS]):
        if _iou(local, c["box"][None])[0] >= 0.4:
            c["box"] = c["box"] + np.array([x0, y0, x0, y0])
            return c
    return None


def _tiles(w: int, h: int, tile: int, overlap: float = 0.25):
    step = int(tile * (1 - overlap))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    ys = list(range(0, max(h - tile, 0) + 1, step))
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    for y in ys:
        for x in xs:
            yield max(x, 0), max(y, 0)


def _tile_pass(img: np.ndarray, tile: int) -> np.ndarray:
    h, w = img.shape[:2]
    rows = []
    for x, y in _tiles(w, h, tile):
        crop = img[y:y + tile, x:x + tile]
        r = _run(crop, x, y)
        # Drop boxes cut off by an inner tile edge; a neighbouring tile sees them whole.
        m = 4
        ch, cw = crop.shape[:2]
        cut = (
            ((r[:, 0] - x < m) & (x > 0)) | ((r[:, 1] - y < m) & (y > 0))
            | ((x + cw - r[:, 2] < m) & (x + cw < w)) | ((y + ch - r[:, 3] < m) & (y + ch < h))
        )
        rows.append(r[~cut])
    return np.concatenate(rows)


def _nms(rows: np.ndarray, iou: float) -> np.ndarray:
    if len(rows) == 0:
        return rows
    boxes = np.stack([rows[:, 0], rows[:, 1], rows[:, 2] - rows[:, 0], rows[:, 3] - rows[:, 1]], 1)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), MIN_CONF, iou)
    return rows[np.array(idx).reshape(-1)] if len(idx) else rows[:0]


def _size(rows: np.ndarray) -> np.ndarray:
    return np.sqrt((rows[:, 2] - rows[:, 0]) * (rows[:, 3] - rows[:, 1]))


def detect(img: np.ndarray, debug: dict | None = None) -> list[Detection]:
    """Find bees in a BGR image. At most one queen is returned."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    per_orientation = [_run_oriented(img, o) for o in ORIENTATIONS]
    candidates = _queen_clusters(per_orientation)
    rows = np.concatenate(per_orientation)

    # Bees that are small in the photo are lost when it is shrunk to 640 px,
    # so look again at tiles sized to make a typical bee about 70 px across.
    bees = _nms(rows[(rows[:, 5] != VARROA) & (rows[:, 4] >= 0.25)], NMS_IOU)
    typical = float(np.percentile(_size(bees), 30)) if len(bees) >= 3 else long_side / 20
    tile = long_side
    for _ in range(2):
        if typical >= tile / 9:
            break
        tile = int(np.clip(typical * INPUT_SIZE / 70, MIN_TILE, tile))
        if tile > long_side * 0.9:
            break
        found = _tile_pass(img, tile)
        rows = np.concatenate([rows, found])
        q = found[(found[:, 5] == QUEEN) & (found[:, 4] >= 0.3)]
        for row in q[q[:, 4].argsort()[::-1]][:2]:
            verified = _verify_queen(img, row[:4])
            if verified:
                candidates.append(verified)
        small = found[(found[:, 5] != VARROA) & (found[:, 4] >= 0.25)]
        if len(small) < 3:
            break
        typical = float(np.percentile(_size(small), 30))

    rows[:, [0, 2]] = rows[:, [0, 2]].clip(0, w)
    rows[:, [1, 3]] = rows[:, [1, 3]].clip(0, h)

    candidates.sort(key=lambda c: c["score"], reverse=True)
    if debug is not None:
        debug["queen_candidates"] = [
            {"score": round(c["score"], 3), "votes": c["votes"], "best": round(c["best"], 2),
             "box": [int(v) for v in c["box"]]} for c in candidates[:4]]
    queen = None
    if candidates and candidates[0]["score"] >= QUEEN_MIN_SCORE and candidates[0]["votes"] >= QUEEN_MIN_VOTES:
        queen = candidates[0]

    # Every other bee: anything the model called Queen elsewhere is counted as a worker.
    rows[rows[:, 5] == QUEEN, 5] = WORKER
    rows = _nms(rows, NMS_IOU)
    dets = []
    if queen is not None:
        qbox = np.clip(queen["box"], 0, [w, h, w, h])
        rows = rows[_iou(qbox, rows[:, :4]) < 0.45]
        dets.append(Detection("Queen", queen["score"], tuple(float(v) for v in qbox)))
    for x1, y1, x2, y2, conf, cls in rows:
        label = CLASS_NAMES[int(cls)]
        if conf >= CONF[label] and x2 - x1 > 2 and y2 - y1 > 2:
            dets.append(Detection(label, float(conf), (float(x1), float(y1), float(x2), float(y2))))
    return dets
