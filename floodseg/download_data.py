"""Download the Sen1Floods11 hand-labelled subset from the public Google Cloud bucket (no gsutil needed).
Usage:  python download_data.py            -> data/HandLabeled/{S1Hand,LabelHand,JRCWaterHand}
Safe to re-run: finished files are skipped."""
import json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "sen1floods11"
PREFIX = "v1.1/data/flood_events/HandLabeled/"
DIRS = ("S1Hand", "LabelHand", "JRCWaterHand")
DEST = Path("data/HandLabeled")


def list_objects(prefix):
    token = None
    while True:
        q = {"prefix": prefix, "fields": "items(name,size),nextPageToken"}
        if token:
            q["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=60) as r:
            j = json.load(r)
        for it in j.get("items", []):
            if it["name"].lower().endswith(".tif"):
                yield it["name"], int(it["size"])
        token = j.get("nextPageToken")
        if not token:
            break


def fetch(item):
    name, size = item
    path = DEST / name[len(PREFIX):]
    if path.exists() and path.stat().st_size == size:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/" + urllib.parse.quote(name)
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, path)
            return True
        except Exception as e:
            time.sleep(2 * (attempt + 1))
    print("FAILED:", name)
    return False


if __name__ == "__main__":
    items = [o for d in DIRS for o in list_objects(f"{PREFIX}{d}/")]
    print(f"{len(items)} files, {sum(s for _, s in items) / 1e6:.0f} MB")
    ok = 0
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(fetch, items), 1):
            ok += bool(r)
            if i % 50 == 0 or i == len(items):
                print(f"  {i}/{len(items)}")
    n = len(list((DEST / "S1Hand").glob("*_S1Hand.tif")))
    print(f"Done. {n} S1 tiles in {DEST / 'S1Hand'} (expect 446). Failed files: {len(items) - ok}")

