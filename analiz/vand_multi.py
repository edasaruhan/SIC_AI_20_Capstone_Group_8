"""Vandellòs plume size across many low-cloud Landsat 8/9 scenes (seasonality of the plume)."""
import csv, numpy as np
from concurrent.futures import ThreadPoolExecutor
from maplib import read, TOK
import json, urllib.request

def search_all(lon, lat, dt, cc=10):
    out, body = [], {"collections": ["landsat-c2-l2"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                     "datetime": dt, "query": {"eo:cloud_cover": {"lt": cc}, "platform": {"in": ["landsat-8", "landsat-9"]}}, "limit": 250}
    url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    while url:
        r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(r)); out += d["features"]
        nxt = [l for l in d.get("links", []) if l.get("rel") == "next"]
        url, body = (nxt[0]["href"], nxt[0]["body"]) if nxt and nxt[0].get("body") else (None, None)
    return out

vp = (0.866, 40.951); vb = (0.835, 40.928, 0.965, 40.995)
items = search_all(vp[0], vp[1], "2014-01-01/2025-12-31", cc=10)
print("scenes:", len(items), flush=True)

def proc(it):
    try:
        st = read(it, vb)
        if np.isfinite(st).mean() < 0.35:
            return None
        d = st - np.nanmedian(st)
        return {"id": it["id"], "date": it["properties"]["datetime"][:10],
                "dT_p995": float(np.nanpercentile(d, 99.5)), "dT_max": float(np.nanmax(d)),
                "area_gt1_km2": float((d > 1).sum() * 0.0009), "area_gt2_km2": float((d > 2).sum() * 0.0009),
                "bg_median_C": float(np.nanmedian(st))}
    except Exception:
        return None

with ThreadPoolExecutor(8) as ex:
    res = [r for r in ex.map(proc, items) if r]
res.sort(key=lambda r: r["date"])
with open("vandellos_multi.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
print("valid:", len(res), flush=True)
