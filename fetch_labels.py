import json
import threading
import time
from collections import Counter
from pathlib import Path

import requests

repo = "https://huggingface.co/"
root = "ink_9um/labels/native9-scrollprizeorg-21slices/"
bucket = "buckets/scrollprize/datasets/"
local = threading.local()


def get(url):
    if not hasattr(local, "s"):
        local.s = requests.Session()
    for j in range(5):
        try:
            r = local.s.get(url, timeout=18)
            r.raise_for_status()
            return r
        except Exception:
            if j == 4:
                raise
            time.sleep(2**j)


def files(w, k):
    pre = f"{root}{w}/{w}_{k}.zarr/0/"
    p = Path("cache") / w / k
    p.mkdir(exist_ok=True, parents=True)
    u = repo + "api/" + bucket + "tree/" + pre
    rows = []
    while u:
        r = get(u)
        rows.extend(r.json())
        u = r.links.get("next", {}).get("url")
    print(
        w, k, len(rows), Counter(x["xetHash"] for x in rows).most_common(1), flush=True
    )
    (p / "manifest.json").write_text(json.dumps(rows))
    return rows
