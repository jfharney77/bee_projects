"""Turn one hive photo into counts, a queen box and a comb breakdown."""
from __future__ import annotations

import base64
import time

import cv2
import numpy as np

from . import comb, detector

MAX_SIDE = 1920
FOOD = ("capped_honey", "nectar", "pollen")
BROOD = ("capped_brood", "open_brood")
# Overlay colours (RGB), matched by the front-end legend.
COLOURS = {
    "capped_honey": (240, 200, 60),
    "nectar": (60, 170, 230),
    "pollen": (230, 90, 40),
    "capped_brood": (150, 90, 50),
    "open_brood": (200, 80, 200),
    "empty": (90, 90, 90),
    "bee_cluster": (60, 200, 110),
}


class BadImage(ValueError):
    pass


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise BadImage("That file could not be read as an image. Try a JPEG or PNG.")
    h, w = img.shape[:2]
    if min(h, w) < 64:
        raise BadImage("The image is too small to analyze. Use a photo at least 64 pixels on each side.")
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def _overlay_png(labels: np.ndarray) -> str:
    rgba = np.zeros((*labels.shape, 4), np.uint8)
    for i, name in enumerate(comb.CLASSES):
        r, g, b = COLOURS[name]
        rgba[labels == i] = (b, g, r, 255)
    r, g, b = COLOURS["bee_cluster"]
    rgba[labels == comb.BEES] = (b, g, r, 255)
    ok, buf = cv2.imencode(".png", rgba)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def analyze(img: np.ndarray) -> dict:
    """Analyze a BGR image (already limited to MAX_SIDE)."""
    start = time.time()
    h, w = img.shape[:2]
    dets = detector.detect(img)
    bees = [d for d in dets if d.label != "Varroa"]
    queen = next((d for d in dets if d.label == "Queen"), None)

    result = comb.analyze(img, [d.box for d in bees])
    labels = result.pop("labels")
    result.pop("scale")
    crowd_px = result.pop("crowd_area_px")
    cover_image = result.pop("bee_cover_of_image")
    cover_comb = result.pop("bee_cover_of_comb")

    # Bees packed too tightly to separate: estimate from the area they cover.
    clustered = 0
    if bees and crowd_px:
        typical_box = float(np.median([(d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) for d in bees]))
        clustered = int(round(crowd_px / (0.6 * typical_box)))

    res = result["resources"]
    food = round(sum(res[k]["share"] for k in FOOD), 4)
    brood = round(sum(res[k]["share"] for k in BROOD), 4)
    return {
        "image": {"width": w, "height": h},
        "bees": {
            "detected": len(bees),
            "workers": sum(d.label == "Worker" for d in bees),
            "drones": sum(d.label == "Drone" for d in bees),
            "clustered_estimate": clustered,
            "total_estimate": len(bees) + clustered,
            # Area under bee outlines and bee clusters, as a share of the whole photo
            # and of the comb found in it.
            "coverage_of_image": cover_image,
            "coverage_of_comb": cover_comb,
        },
        "queen": {
            "present": queen is not None,
            "confidence": round(queen.confidence, 3) if queen else None,
            "box": [round(v, 1) for v in queen.box] if queen else None,
        },
        "detections": [d.to_dict() for d in bees],
        "comb": {
            **result,
            "food_share": food,
            "brood_share": brood,
            "empty_share": res["empty"]["share"],
        },
        "overlay": _overlay_png(labels),
        "colours": {k: "#%02x%02x%02x" % v for k, v in COLOURS.items()},
        "seconds": round(time.time() - start, 2),
    }


def analyze_bytes(data: bytes) -> dict:
    return analyze(decode(data))
