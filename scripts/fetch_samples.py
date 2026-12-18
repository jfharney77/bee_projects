"""Download the sample hive photos from Wikimedia Commons.

Writes resized JPEGs to backend/samples/ and records author and licence for
each one in backend/samples/attribution.json.

    python scripts/fetch_samples.py
"""
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "bee-frame-analyzer/0.1 (sample image fetch)"
OUT = Path(__file__).resolve().parent.parent / "backend" / "samples"
WIDTH = 1600

# slug -> Commons file title
FILES = {
    "queen-carnica": "Apis Mellifera Carnica Queen Bee in the hive.jpg",
    "queen-43a": "Bienenkoenigin 43a.jpg",
    "queen-csiro": "CSIRO ScienceImage 7017 European honeybee Apis mellifera workers clustered round their queen.jpg",
    "queen-16": "Honeybee queen 16.jpg",
    "queen-marked": "Queen Bee (16545241268).jpg",
    "queen-gunnersbury": "Queen Bee Gunnersbury Triangle.JPG",
    "queen-9478": "Bienenkoenigin9478-1200.jpg",
    "bees-27637267776": "Honey Bees (27637267776).jpg",
    "brood-frame-italian": "Italian honeybee brood frame from Langstroth hive.jpg",
    "eggs-larvae-italian": "Italian honeybee eggs and larvae.jpg",
    "honey-frame-italian": "Italian honeybee honey frame from Langstroth hive.jpg",
    "brood-new-comb": "Newly Created Brood Comb with Capped Brood and Larva.JPG",
    "brood-apis": "Apis mellifera Bee brood.jpg",
    "frame-csiro-6586": "CSIRO ScienceImage 6586 A frame from a beehive at a cherry farm near Young New South Wales.jpg",
    "frame-csiro-6587": "CSIRO ScienceImage 6587 European honeybees Apis mellifera in a hive.jpg",
    "frame-hive": "Frame from hive of honey bee (apis mellifera).jpg",
    "frame-corps": "Cadre de corps de ruche.JPG",
    "frame-brood-honey": "Рам се леглом и медом.jpg",
    "brood-old-comb": "Brood Comb that has been used several times.JPG",
}


def get(url, tries=5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as exc:  # Commons throttles bursts; back off and retry
            if attempt == tries - 1:
                raise
            print(f"  retry after error: {exc}")
            time.sleep(10 * (attempt + 1))


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    attribution = {}
    for slug, title in FILES.items():
        dest = OUT / f"{slug}.jpg"
        query = urllib.parse.urlencode({
            "action": "query", "titles": f"File:{title}", "prop": "imageinfo",
            "iiprop": "url|extmetadata", "iiurlwidth": WIDTH, "format": "json",
        })
        data = json.loads(get(f"{API}?{query}"))
        page = next(iter(data["query"]["pages"].values()))
        if "imageinfo" not in page:
            print(f"missing on Commons: {title}")
            continue
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        if not dest.exists():
            dest.write_bytes(get(info.get("thumburl") or info["url"]))
            time.sleep(3)
        attribution[slug] = {
            "title": title,
            "author": strip_tags(meta.get("Artist", {}).get("value")),
            "license": meta.get("LicenseShortName", {}).get("value", ""),
            "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            "source": info.get("descriptionurl", ""),
        }
        print(f"{slug}: {dest.stat().st_size // 1024} KB")
        time.sleep(2)
    (OUT / "attribution.json").write_text(
        json.dumps(attribution, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
