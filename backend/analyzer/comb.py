"""Estimate what the visible comb holds, from colour and texture.

This is a rule-based estimate, not a trained model. Each small patch of comb
that is not hidden by a bee is put into one class:

    capped honey   pale cappings in an unbroken sheet
    capped brood   tan cappings, or pale cappings dotted with open cells
    open brood     pearly white larvae in open cells
    nectar         dark open cells with wet highlights (uncured honey)
    pollen         cells packed with bright, warm-coloured stores: a regular,
                   high-contrast pattern without the dark holes of empty cells
    empty          open cells with nothing visible, dark or pale

Colour alone cannot separate brood cappings from honey cappings (both run from
cream to tan), so the brood rule leans on the scattered open cells of a brood
nest. A solid, pale patch of brood with no open cells will still read as honey.

It also marks areas that look like a solid mass of bees, where the detector
cannot separate individuals, so the bee count can be corrected upward.
"""
from __future__ import annotations

import cv2
import numpy as np

CLASSES = ["capped_honey", "capped_brood", "open_brood", "nectar", "pollen", "empty"]
BACKGROUND, BEES = 255, 254  # label-map values that are not comb classes
HONEY_MAX_HOLES = 0.035       # share of open cells above which pale cappings are brood


def _odd(v: float) -> int:
    v = max(3, int(round(v)))
    return v if v % 2 else v + 1


def _frac(mask: np.ndarray, k: int) -> np.ndarray:
    """Share of pixels set in a k x k window around each pixel."""
    return cv2.blur(mask.astype(np.float32), (k, k))


def _lattice(texture: np.ndarray, c: float, win: int) -> np.ndarray:
    """Strongest local self-similarity of `texture` when shifted by about one cell width."""
    h, w = texture.shape
    energy = cv2.blur(texture * texture, (win, win)) + 1e-3
    best = np.full((h, w), -1, np.float32)
    for lag in (0.87 * c, c, 1.15 * c):
        for angle in np.radians(np.arange(0, 180, 15)):
            shift = np.float32([[1, 0, lag * np.cos(angle)], [0, 1, lag * np.sin(angle)]])
            moved = cv2.warpAffine(texture, shift, (w, h), borderMode=cv2.BORDER_REFLECT)
            best = np.maximum(best, cv2.blur(texture * moved, (win, win)) / energy)
    return best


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


def analyze(img: np.ndarray, bee_boxes: list[tuple[float, float, float, float]],
            debug: dict | None = None) -> dict:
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
    seen = (bee_mask == 0).astype(np.float32)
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
    A_lit = cv2.blur(A.astype(np.float32) * lit, (win, win)) / lit_frac

    # Texture at the scale of one cell.
    # contrast: how strongly brightness swings from cell to cell, relative to the mean.
    # polarity: positive where thin bright walls surround darker cell interiors (open
    #           cells), negative where bright domes are separated by thin dark seams.
    # lattice:  how regularly the pattern repeats one cell width away.
    win3 = _odd(3 * c)
    hp = gray - cv2.GaussianBlur(gray, (0, 0), c)
    m2 = cv2.blur(hp * hp, (win3, win3))
    contrast = np.sqrt(m2) / (cv2.blur(gray, (win3, win3)) + 1)
    polarity = cv2.blur(hp ** 3, (win3, win3)) / (m2 ** 1.5 + 1e-3)
    fine = cv2.GaussianBlur(gray, (0, 0), 0.18 * c) - cv2.GaussianBlur(gray, (0, 0), 0.6 * c)
    lattice = _lattice(fine * lit * seen, c, _odd(4 * c))

    # Brood nests have scattered open cells (emerged or skipped); honey is capped solid.
    # Count dark holes over a wide neighbourhood, ignoring what bees hide.
    wide = _odd(12 * c)
    holes = cv2.blur(dark.astype(np.float32) * seen, (wide, wide)) / np.maximum(cv2.blur(seen, (wide, wide)), 1e-3)

    labels = np.full((sh, sw), BACKGROUND, np.uint8)
    labels[crowd] = BEES
    open_dark = dark_frac > 0.22
    # Open cells in pale new comb have light floors, so they are found by their pattern.
    open_light = ~open_dark & (polarity > -0.1) & (lattice > 0.4)
    # Stored pollen: bright, warm-coloured cell contents sunk between visible walls give
    # a very regular, high-contrast pattern without the dark holes of empty cells.
    packed = (dark_frac < 0.25) & (contrast > 0.33) & (lattice > 0.33) & (A_lit >= 138)
    # Decide patch by patch: a pollen store fills an area, single odd cells do not.
    packed = (_frac(packed, _odd(5 * c)) > 0.45) & (dark_frac < 0.3)
    capped = ~open_dark & ~open_light & ~packed
    # Honey cappings are pale and unbroken. Tan cappings, and pale cappings in a patch
    # dotted with open cells, are brood.
    pale = (L_lit > 168) | ((L_lit > 150) & (S_lit < 95))
    cls = np.full((sh, sw), CLASSES.index("empty"), np.uint8)
    cls[capped] = CLASSES.index("capped_brood")
    cls[capped & pale & (holes < HONEY_MAX_HOLES)] = CLASSES.index("capped_honey")
    cls[open_dark & (glint_frac > 0.012)] = CLASSES.index("nectar")
    # Larvae sit in open cells away from bees (wings between bees are also white).
    cls[(white_frac > 0.2) & (dark_frac > 0.1) & (bee_frac < 0.15)] = CLASSES.index("open_brood")
    cls[packed | ((vivid_frac > 0.55) & (dark_frac > 0.05))] = CLASSES.index("pollen")
    # Smooth so that single cells do not flicker between classes.
    cls = cv2.medianBlur(cls, _odd(1.5 * c))
    labels[visible] = cls[visible]
    if debug is not None:
        debug.update(scale=scale, contrast=contrast, polarity=polarity, lattice=lattice, holes=holes,
                     L_lit=L_lit, S_lit=S_lit, A_lit=A_lit, dark_frac=dark_frac, bee_mask=bee_mask, cls=cls)

    # Area under bees: their outlines, with the slivers between touching bees closed
    # up, plus any packed clusters.
    k_gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(c), _odd(c)))
    cover = (cv2.morphologyEx(bee_mask, cv2.MORPH_CLOSE, k_gap) > 0) | crowd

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
        "bee_cover_of_image": round(float(cover.mean()), 4),
        "bee_cover_of_comb": round(float((cover & comb).sum() / comb_px), 4) if comb_px else 0.0,
        "labels": labels,
        "scale": scale,
    }
