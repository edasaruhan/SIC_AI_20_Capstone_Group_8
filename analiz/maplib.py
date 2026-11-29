import json, urllib.request, numpy as np, rasterio, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rasterio.windows import from_bounds
from pyproj import Transformer
TOK = json.load(urllib.request.urlopen('https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2'))['token']
def search(lon, lat, dt, cc=5):
    body = {"collections":["landsat-c2-l2"],"intersects":{"type":"Point","coordinates":[lon,lat]},"datetime":dt,
            "query":{"eo:cloud_cover":{"lt":cc},"platform":{"in":["landsat-8","landsat-9"]}},"limit":50,"sortby":[{"field":"datetime","direction":"desc"}]}
    r = urllib.request.Request("https://planetarycomputer.microsoft.com/api/stac/v1/search", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r))["features"]
def read(item, bbox):
    out = {}
    for b in ["lwir11", "qa_pixel"]:
        with rasterio.open(item["assets"][b]["href"] + "?" + TOK) as src:
            t = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            x0, y0 = t.transform(bbox[0], bbox[1]); x1, y1 = t.transform(bbox[2], bbox[3])
            w = from_bounds(min(x0,x1), min(y0,y1), max(x0,x1), max(y0,y1), src.transform)
            out[b] = src.read(1, window=w)
    st = out["lwir11"].astype(float) * 0.00341802 + 149.0 - 273.15
    qa = out["qa_pixel"]
    water = (qa & (1 << 7)) > 0          # Landsat QA bit 7 = su
    cloud = (qa & ((1 << 3) | (1 << 4) | (1 << 1))) > 0
    bad = (~water) | cloud | (out["lwir11"] == 0)
    for _ in range(3):  # kıyı kenarındaki kara+deniz karışık pikselleri at
        b = bad.copy(); b[1:] |= bad[:-1]; b[:-1] |= bad[1:]; b[:,1:] |= bad[:,:-1]; b[:,:-1] |= bad[:,1:]; bad = b
    st[bad] = np.nan
    return st
def plot(st, bbox, plant, title, sub, fname, vmin, vmax, label):
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=170)
    im = ax.imshow(st, cmap="inferno", vmin=vmin, vmax=vmax, extent=[bbox[0], bbox[2], bbox[1], bbox[3]])
    ax.set_facecolor("#d9d3c7")
    ax.plot(*plant, marker="^", ms=13, mfc="#22c3e6", mec="white", mew=1.8)
    ax.tick_params(labelsize=9); ax.set_xlabel("Boylam (°D)", fontsize=10); ax.set_ylabel("Enlem (°K)", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, shrink=0.9); cb.set_label(label, fontsize=11); cb.ax.tick_params(labelsize=9)
    fig.tight_layout(); fig.savefig(fname, facecolor="white", bbox_inches="tight"); plt.close(fig)
