"""End-to-end checks against the bundled sample photos."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main  # noqa: E402

client = TestClient(main.app)
SAMPLES = main.SAMPLES


def analyze(slug):
    with open(SAMPLES / f"{slug}.jpg", "rb") as f:
        res = client.post("/api/analyze", files={"file": (f"{slug}.jpg", f, "image/jpeg")})
    assert res.status_code == 200
    return res.json()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union


# Queen positions read off the photos by eye (x1, y1, x2, y2 at 1920 px wide).
@pytest.mark.parametrize("slug,expected", [
    ("queen-43a", (715, 340, 1270, 760)),
    ("queen-carnica", (820, 340, 990, 745)),
    ("bees-27637267776", (595, 680, 720, 1045)),
])
def test_queen_is_boxed(slug, expected):
    result = analyze(slug)
    assert result["queen"]["present"]
    assert iou(result["queen"]["box"], expected) > 0.6
    assert sum(d["label"] == "Queen" for d in result["detections"]) == 1


def test_no_queen_on_empty_comb():
    result = analyze("brood-old-comb")
    assert not result["queen"]["present"]
    assert result["bees"]["detected"] <= 2


def test_counts_and_shares_are_consistent():
    result = analyze("queen-carnica")
    bees = result["bees"]
    assert 40 <= bees["detected"] <= 70  # about 55 bees are visible
    assert bees["total_estimate"] == bees["detected"] + bees["clustered_estimate"]
    comb = result["comb"]
    assert sum(r["share"] for r in comb["resources"].values()) == pytest.approx(1, abs=0.01)
    assert comb["food_share"] + comb["brood_share"] + comb["empty_share"] == pytest.approx(1, abs=0.01)
    assert result["overlay"].startswith("data:image/png;base64,")


def test_rejects_non_image():
    res = client.post("/api/analyze", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert res.status_code == 400
    assert "could not be read" in res.json()["detail"]


def test_samples_listed_with_credit():
    samples = client.get("/api/samples").json()
    assert len(samples) == 19
    assert all(s["license"] and s["source"].startswith("https://commons.wikimedia.org/") for s in samples)
    assert client.get("/api/samples/nope/analysis").status_code == 404
    assert client.get("/api/samples/queen-43a/thumb").headers["content-type"] == "image/jpeg"


def test_bee_coverage():
    crowded = analyze("queen-carnica")["bees"]   # bees fill most of the photo
    sparse = analyze("brood-old-comb")["bees"]   # bare comb
    assert 0.55 <= crowded["coverage_of_image"] <= 0.95
    assert sparse["coverage_of_image"] < 0.05
    assert 0 <= crowded["coverage_of_comb"] <= 1


def test_pollen_frame_reads_as_pollen():
    """frame-hive is a frame of stored pollen with a band of dark cells."""
    res = analyze("frame-hive")["comb"]["resources"]
    assert res["pollen"]["share"] == max(r["share"] for r in res.values())
    assert res["pollen"]["share"] > 0.35
    assert res["capped_brood"]["share"] < 0.25


def test_brood_frame_is_not_read_as_food():
    """brood-apis is capped brood with pale empty comb at the edges and no stores."""
    comb = analyze("brood-apis")["comb"]
    assert comb["food_share"] < 0.08
    assert comb["resources"]["capped_honey"]["share"] < 0.03
    assert comb["resources"]["capped_brood"]["share"] > 0.4
