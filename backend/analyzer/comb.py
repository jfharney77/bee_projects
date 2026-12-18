"""Estimate what the visible comb holds, from colour and texture.

This is a rule-based estimate, not a trained model. Each small patch of comb
that is not hidden by a bee is put into one class:

    capped honey   pale, smooth wax cappings
    capped brood   tan/brown, smooth cappings
    open brood     pearly white larvae in open cells
    nectar         open cells with wet highlights (uncured honey)
    pollen         open cells packed with saturated yellow/orange/red
    empty          dark open cells with nothing visible

It also marks areas that look like a solid mass of bees, where the detector
cannot separate individuals, so the bee count can be corrected upward.
"""
from __future__ import annotations

import cv2
import numpy as np

CLASSES = ["capped_honey", "capped_brood", "open_brood", "nectar", "pollen", "empty"]
BACKGROUND, BEES = 255, 254  # label-map values that are not comb classes


def _odd(v: float) -> int:
    v = max(3, int(round(v)))
    return v if v % 2 else v + 1


def _frac(mask: np.ndarray, k: int) -> np.ndarray:
    """Share of pixels set in a k x k window around each pixel."""
    return cv2.blur(mask.astype(np.float32), (k, k))


def estimate_cell_size(img: np.ndarray, bee_sizes: list[float]) -> float:
    """Cell diameter in pixels: from bee size if bees were found, else from open cells."""
    if bee_sizes:
        # sqrt(box area) of a worker is close to two cell widths
        return float(np.clip(np.median(bee_sizes) / 1.9, 6, 200))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr, _ = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray < thr * 0.8).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas > 30]
    if len(areas) >= 10:
        return float(np.clip(np.sqrt(np.median(areas)) * 1.3, 6, 200))
    return max(img.shape[:2]) / 40


def analyze(img: np.ndarray, bee_boxes: list[tuple[float, float, float, float]]) -> dict:
    h, w = img.shape[:2]
    sizes = [float(np.sqrt((x2 - x1) * (y2 - y1))) for x1, y1, x2, y2 in bee_boxes]
    cell = estimate_cell_size(img, sizes)

    # Work at a scale where a cell is about 10 px wide; the rules only need that much.
    scale = min(1.0, 10.0 / cell)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    sh, sw = small.shape[:2]
    c = cell * scale
    win = _odd(1.6 * c)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L, A, B = (lab[..., i].astype(np.int16) for i in range(3))

    # Bees found by the detector hide the comb beneath them.
    bee_mask = np.zeros((sh, sw), np.uint8)
    for x1, y1, x2, y2 in bee_boxes:
        centre = (int((x1 + x2) / 2 * scale), int((y1 + y2) / 2 * scale))
        axes = (max(1, int((x2 - x1) / 2 * scale * 0.9)), max(1, int((y2 - y1) / 2 * scale * 0.9)))
        cv2.ellipse(bee_mask, centre, axes, 0, 0, 360, 1, -1)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (win, win))
    std = np.sqrt(np.clip(cv2.blur(gray * gray, (win, win)) - mean * mean, 0, None))

    # Wax, honey and brood cappings are yellow to brown: warm hue with some colour.
    waxy = (A >= 122) & (B >= 140) & (val > 60)
    dark = val < 75
    warm_frac = _frac(waxy, win)
    dark_frac = _frac(dark, win)
    bee_frac = _frac(bee_mask, win)
    # Comb is mostly wax-coloured, or dark cells separated by wax-coloured walls.
    # Bees stand on comb, so the area under detected bees counts as comb too.
    # Planed wood is wax-coloured but has no cell texture, so smooth areas are left out.
    comb = (warm_frac + dark_frac + bee_frac > 0.7) & ((warm_frac > 0.18) | (bee_frac > 0.3)) & (std > 10)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(3 * c), _odd(3 * c)))
    comb = cv2.morphologyEx(comb.astype(np.uint8), cv2.MORPH_OPEN, k)
    comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, k)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(comb, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        # Keep the frame being inspected; drop stray warm patches (hands, boxes, fences).
        for i in np.where(areas < max((8 * c) ** 2, 0.2 * areas.max()))[0]:
            comb[lbl == i + 1] = 0
    comb = comb.astype(bool)

    # A packed mass of bees: grey-brown with only a little colour, busy texture, not wax.
    beeish = ((sat >= 22) & (sat < 110) & (B >= 127) & ~waxy) | dark
    crowd = ((_frac(beeish, win) > 0.5) & (warm_frac < 0.35) & (dark_frac < 0.3) & (std > 22) & (mean > 60) & (mean < 150)
             & (cv2.blur(sat.astype(np.float32), (win, win)) > 24))
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(4 * c), _odd(4 * c)))
    # The rule is speckled at pixel level, so vote over a few cell widths first.
    crowd = (_frac(crowd, _odd(4 * c)) > 0.5).astype(np.uint8)
    crowd = cv2.morphologyEx(crowd, cv2.MORPH_OPEN, kc)
    # Only believe it next to comb or detected bees, and only in large patches.
    near = cv2.dilate((comb | (bee_mask > 0)).astype(np.uint8), kc, iterations=3)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(crowd, connectivity=8)
    for i in range(1, n):
        blob = lbl == i
        if stats[i, cv2.CC_STAT_AREA] < (12 * c) ** 2 or near[blob].mean() < 0.3:
            crowd[blob] = 0
    crowd = crowd.astype(bool) & (bee_mask == 0)
    comb = comb | crowd  # a mass of bees is sitting on comb we cannot see

    # --- classify the comb that can be seen -------------------------------
    visible = comb & (bee_mask == 0) & ~crowd
    white = (sat < 70) & (val > 170)                       # larvae, wet glints
    glint = (val > 225) & (sat < 90)
    vivid = (sat > 150) & (val > 110) & (hue >= 3) & (hue <= 28) & (B > 165)
    white_frac = _frac(white, win)
    glint_frac = _frac(glint, _odd(c))
    vivid_frac = _frac(vivid, _odd(c))
    # Brightness and colour of the non-dark part of each neighbourhood (the cappings or walls)
    lit = (~dark).astype(np.float32)
    lit_frac = np.maximum(cv2.blur(lit, (win, win)), 1e-3)
    L_lit = cv2.blur(L.astype(np.float32) * lit, (win, win)) / lit_frac
    S_lit = cv2.blur(sat.astype(np.float32) * lit, (win, win)) / lit_frac

    labels = np.full((sh, sw), BACKGROUND, np.uint8)
    labels[crowd] = BEES
    open_cells = dark_frac > 0.22
    capped = ~open_cells
    pale = (L_lit > 168) | ((L_lit > 150) & (S_lit < 95))
    cls = np.full((sh, sw), CLASSES.index("empty"), np.uint8)
    cls[capped & pale] = CLASSES.index("capped_honey")
    cls[capped & ~pale] = CLASSES.index("capped_brood")
    cls[open_cells & (glint_frac > 0.012)] = CLASSES.index("nectar")
    # Larvae sit in open cells away from bees (wings between bees are also white).
    cls[(white_frac > 0.2) & (dark_frac > 0.1) & (bee_frac < 0.15)] = CLASSES.index("open_brood")
    cls[(vivid_frac > 0.55) & (dark_frac > 0.05)] = CLASSES.index("pollen")
    # Smooth so that single cells do not flicker between classes.
    cls = cv2.medianBlur(cls, _odd(1.5 * c))
    labels[visible] = cls[visible]

    px_per_cell = 0.866 * c * c  # area of a hexagon with flat-to-flat width c
    comb_px = int(comb.sum())
    visible_px = int(visible.sum())
    resources = {}
    for i, name in enumerate(CLASSES):
        px = int((labels == i).sum())
        resources[name] = {
            "share": round(px / visible_px, 4) if visible_px else 0.0,
            "cells": int(round(px / px_per_cell)),
        }

    return {
        "cell_px": round(cell, 1),
        "comb_share_of_image": round(comb_px / (sh * sw), 4),
        "comb_hidden_by_bees": round(1 - visible_px / comb_px, 4) if comb_px else 0.0,
        "visible_cells": int(round(visible_px / px_per_cell)),
        "resources": resources,
        "crowd_area_px": float(crowd.sum() / (scale * scale)),
        "labels": labels,
        "scale": scale,
    }
