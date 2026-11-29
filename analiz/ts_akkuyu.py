"""Akkuyu offshore SST time series from all low-cloud Landsat 8/9 scenes (2013-2026)."""
import json, urllib.request, numpy as np, rasterio, csv, time
from concurrent.futures import ThreadPoolExecutor
from rasterio.windows import from_bounds
from pyproj import Transformer

TOK = json.load(urllib.request.urlopen('https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2'))['token']
def search_all(lon, lat, dt):
    out, body = [], {"collections": ["landsat-c2-l2"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                     "datetime": dt, "query": {"eo:cloud_cover": {"lt": 20}, "platform": {"in": ["landsat-8", "landsat-9"]}}, "limit": 250}
    url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    while url:
        r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(r))
        out += d["features"]
        nxt = [l for l in d.get("links", []) if l.get("rel") == "next"]
        if nxt and nxt[0].get("body"):
            body = nxt[0]["body"]; url = nxt[0]["href"]
        else:
            url = None
    return out

# offshore box south of the plant (open water, no coast)
BOX = (33.47, 36.06, 33.62, 36.11)
def proc(it):
    try:
        vals = {}
        for b in ["lwir11", "qa_pixel"]:
            with rasterio.open(it["assets"][b]["href"] + "?" + TOK) as src:
                t = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                x0, y0 = t.transform(BOX[0], BOX[1]); x1, y1 = t.transform(BOX[2], BOX[3])
                w = from_bounds(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), src.transform)
                vals[b] = src.read(1, window=w)
        st = vals["lwir11"].astype(float) * 0.00341802 + 149.0 - 273.15
        qa = vals["qa_pixel"]
        ok = ((qa & (1 << 7)) > 0) & ((qa & ((1 << 1) | (1 << 3) | (1 << 4))) == 0) & (vals["lwir11"] > 0)
        frac = ok.mean()
        if frac < 0.5:
            return None
        v = st[ok]
        return {"id": it["id"], "date": it["properties"]["datetime"][:10], "platform": it["properties"]["platform"],
                "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "valid": float(frac)}
    except Exception as e:
        return None

items = search_all(33.541, 36.144, "2013-04-01/2026-11-20")
print("scenes:", len(items), flush=True)
t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    res = [r for r in ex.map(proc, items) if r]
res.sort(key=lambda r: r["date"])
with open("akkuyu_ts.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
print("valid scenes:", len(res), "in", round(time.time() - t0), "s", flush=True)
