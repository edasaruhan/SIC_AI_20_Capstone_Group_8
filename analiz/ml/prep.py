"""Veri hazırlama: GCNT-Plume ΔT görüntüleri + ısı izi maskeleri -> temiz sahne tablosu ve 60 m dizileri.

Girdi : <GCNT>/delta/delta_<santral>_<sensör>_<path-row>_<tarih>.tif   (tam ΔT alanı, kara/bulut = NaN)
        <GCNT>/extractWithLocation/extract50[_hard]_withLocation/annotation_<id>_<...>.tif  (ısı izi maskesi)
        <GCNT>/location.xlsx  (santral bilgileri)
Çıktı : out/scenes_raw.csv, out/scenes.csv (temizlenmiş), out/cleaning_log.csv, out/arrays.npz (60 m ΔT ve maske)
Kullanım: cd analiz/ml && python3 prep.py <GCNT-Plume klasörü>/
"""
import glob, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, rasterio

X = sys.argv[1] if len(sys.argv) > 1 else "../../veri/GCNT-Plume/"   # GCNT-Plume zip'inin açıldığı klasör (sonunda /)
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
PAT = re.compile(r"annotation_(\d+)_(.+)_(L[CTE]0\d)_(\d{6})_(\d{8})\.tif")


def pool2(a, how):
    """2×2 bloklarla 30 m -> 60 m. ΔT için NaN'a dayanıklı ortalama, maske için çoğunluk."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    b = a[:h, :w].reshape(h // 2, 2, w // 2, 2)
    if how == "mean":
        with np.errstate(all="ignore"):
            return np.nanmean(b, axis=(1, 3))
    return (b.mean(axis=(1, 3)) >= 0.5).astype(np.uint8)


def one(f):
    m = PAT.match(os.path.basename(f))
    idx, plant, sensor, pr, date = m.groups()
    subset = "hard" if "_hard_" in f else "normal"
    d = os.path.join(X, "delta", f"delta_{plant}_{sensor}_{pr}_{date}.tif")
    if not os.path.exists(d):
        return ("nodelta", plant)
    with rasterio.open(d) as s:
        dt = s.read(1).astype(np.float32); res = s.res[0]; b = s.bounds
    with rasterio.open(f) as s:
        mk = (s.read(1) > 0).astype(np.uint8)
    if dt.shape != mk.shape:
        return None
    lat = (b.top + b.bottom) / 2
    px_km2 = (res * 111.32 * np.cos(np.radians(lat))) * (res * 110.57)       # bir pikselin alanı (km²)
    valid = ~np.isnan(dt)
    v = dt[valid]
    rec = dict(plant=plant, sensor=sensor, pathrow=pr, date=pd.Timestamp(date), subset=subset, h=dt.shape[0], w=dt.shape[1],
               valid_frac=valid.mean(), dt_p1=np.percentile(v, 1) if v.size else np.nan, dt_p50=np.median(v) if v.size else np.nan,
               dt_p99=np.percentile(v, 99) if v.size else np.nan, plume_px=int(mk.sum()), area_km2=float(mk.sum() * px_km2),
               plume_dt_mean=float(np.nanmean(dt[mk > 0])) if mk.sum() and np.isfinite(dt[mk > 0]).any() else np.nan,
               plume_dt_max=float(np.nanmax(dt[mk > 0])) if mk.sum() and np.isfinite(dt[mk > 0]).any() else np.nan,
               px_km2=px_km2)
    arr = (pool2(dt, "mean").astype(np.float16), pool2(mk, "maj"))
    return rec, arr


if __name__ == "__main__":
    fs = sorted(glob.glob(X + "extractWithLocation/extract50_withLocation/annotation_*.tif") +
                glob.glob(X + "extractWithLocation/extract50_hard_withLocation/annotation_*.tif"))
    with Pool(4) as p:
        allr = p.map(one, fs, chunksize=32)
    miss = [r[1] for r in allr if r is not None and r[0] == "nodelta"]
    res = [r for r in allr if r is not None and r[0] != "nodelta"]
    print("ΔT dosyası olmayan sahne:", len(miss), sorted(set(miss)))
    recs = [r[0] for r in res]; arrs = [r[1] for r in res]
    df = pd.DataFrame(recs)
    loc = pd.read_excel(X + "location.xlsx")
    df = df.merge(loc, left_on="plant", right_on="Name", how="left")
    df["key"] = np.arange(len(df))
    df.to_csv(OUT + "scenes_raw.csv", index=False)

    # ---- temizleme ----
    n0 = len(df); log = [("ΔT görüntüsü bulunamayan maske", len(miss))]
    dup = df.duplicated(["plant", "pathrow", "date"], keep="first"); df = df[~dup]; log.append(("aynı sahnenin tekrarı", int(dup.sum())))
    c = df.valid_frac < 0.15; df = df[~c]; log.append(("geçerli piksel < %15 (bulut/kara)", int(c.sum())))
    c = df.dt_p50.abs() > 2; df = df[~c]; log.append(("arka plan ΔT medyanı |x| > 2 °C (referans kayması)", int(c.sum())))
    c = df.plume_dt_max > 20; df = df[~c]; log.append(("ısı izinde ΔT > 20 °C (sensör/bulut kenarı hatası)", int(c.sum())))
    c = df.Capacity.isna(); df = df[~c]; log.append(("santral bilgisi eksik", int(c.sum())))
    df.to_csv(OUT + "scenes.csv", index=False)
    pd.DataFrame(log, columns=["kural", "atılan"]).to_csv(OUT + "cleaning_log.csv", index=False)
    print("ham", n0, "temiz", len(df)); print(log)

    keep = df.key.values
    np.savez_compressed(OUT + "arrays.npz", keys=keep,
                        dt=np.array([arrs[k][0] for k in keep], dtype=object), mask=np.array([arrs[k][1] for k in keep], dtype=object))
    print("ok")
