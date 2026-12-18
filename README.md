# Bee frame analyzer

Upload a photo of a hive frame and get:

- a count of the bees, each one boxed
- a box around the queen when she is visible
- an estimate of what the comb holds: capped honey, nectar, pollen, capped brood, open brood and empty cells, rolled up into food, brood and empty

The page also has 19 sample photos from Wikimedia Commons to try.

## How it works

**Bees and queen.** A YOLOv8s detector
([maryammeda/apiarist-honey-bee-detector](https://huggingface.co/maryammeda/apiarist-honey-bee-detector),
converted to ONNX) runs on the whole photo in eight flipped and rotated copies, then again on overlapping
tiles when the bees are small. A queen is reported only when at least three of the eight orientations agree
on her, and at most one queen is reported per photo. Code: `backend/analyzer/detector.py`.

**Tight clusters.** Where bees are packed too closely for the detector to separate, the area they cover is
measured and divided by the size of a typical bee. That estimate is shown separately from the counted bees.

**Comb contents.** Rule-based, from colour and cell-scale texture, on the comb that bees do not hide. There
is no trained model behind this part. Pollen stores are found by their regular, high-contrast pattern of
bright warm-coloured cells. Open cells in pale comb are found by their pattern of thin bright walls. Brood
and honey cappings overlap in colour, so pale cappings count as honey only where they form an unbroken
sheet; cappings dotted with open cells are brood. Code: `backend/analyzer/comb.py`.

**Bee coverage.** The area under the bee outlines and clusters, as a share of the whole photo and of the
comb found in it.

## Accuracy on the sample photos

Checked by eye against the 19 samples:

- Queen: found in 6 of the 8 photos that show one, with no false queens in the other 11. The two misses are
  `queen-marked` and `queen-9478`.
- Bee counts: close on photos where bees are separate. Low on tightly packed dark bees, where the cluster
  estimate takes over. The detector sometimes boxes things that are not bees (a glove, a fence board).
- Comb contents: a rough guide only. `frame-hive` (stored pollen) reads 40% pollen, 57% food; `brood-apis`
  (capped brood, no stores) reads 52% brood, 3% food. Known misreads: a solid pale patch of brood with no
  open cells reads as honey (`brood-new-comb`, the drone brood in `frame-corps`), wooden frame bars and hive
  boxes can be read as comb, and close-up photos with hardly any bees give poor cell counts.

## Run it

```bash
cd backend
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn main:app --port 8000
```

Open http://localhost:8000. Tests: `.venv/bin/pip install pytest httpx && .venv/bin/python -m pytest tests`.

`scripts/fetch_samples.py` re-downloads the sample photos.

## Deploy

The `Dockerfile` builds one container that serves the API and the page. `railway.json` points Railway at it.

## Credits and licences

- Sample photos: Wikimedia Commons, each under its own Creative Commons licence or in the public domain.
  Author, licence and source for every photo are in `backend/samples/attribution.json` and shown in the page.
- Detector weights: published by their author as Apache-2.0. They were trained with Ultralytics YOLOv8,
  whose own licence is AGPL-3.0; check both before commercial use.
