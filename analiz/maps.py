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
# 1) Akkuyu, santral öncesi (yaz)
ak = (33.40, 36.05, 33.70, 36.20); akp = (33.541, 36.144)
it = [f for f in search(akp[0], akp[1], "2025-07-01/2025-09-30") ][0]
st = read(it, ak); d = it["properties"]["datetime"][:10]
print("Akkuyu", it["id"], d, "medyan", np.nanmedian(st), "p5-95", np.nanpercentile(st,5), np.nanpercentile(st,95))
plot(st, ak, akp, "Akkuyu önü, santral öncesi deniz yüzeyi sıcaklığı", f"Landsat 9 termal, {d} · 30 m · ▲ santral konumu", "akkuyu_baseline.png",
     np.nanpercentile(st,2), np.nanpercentile(st,98), "°C")
# 2) Barakah (çalışan santral) - ısı izi: sahne medyanına göre fark
bk = (52.15, 23.88, 52.40, 24.05); bkp = (52.255, 23.965)
cands = search(bkp[0], bkp[1], "2023-01-01/2025-12-31", cc=3)
best = None
for it in cands[:12]:
    st = read(it, bk)
    if np.isfinite(st).mean() < 0.3: continue
    dlt = st - np.nanmedian(st); score = np.nanpercentile(dlt, 99.5)
    if best is None or score > best[0]: best = (score, it, dlt)
score, it, dlt = best; d = it["properties"]["datetime"][:10]
print("Barakah", it["id"], d, "p99.5 ΔT", round(score,2), "max ΔT", round(np.nanmax(dlt),2), "ΔT>1°C alan km2", round((dlt>1).sum()*0.0009,1))
plot(dlt, bk, bkp, "Barakah (BAE), çalışan santralin ısı izi", f"Landsat termal, {d} · çevre denize göre sıcaklık farkı · ▲ santral", "barakah_plume.png",
     -1, max(3, np.nanpercentile(dlt,99.8)), "ΔT (°C)")
