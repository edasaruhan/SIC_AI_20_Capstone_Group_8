"""Ek çevresel öznitelikler (ERDDAP, anahtar gerektirmez):
  1) NOAA OISST v2.1 deniz yüzeyi sıcaklığı: her santralin en yakın deniz hücresinde 2011-2020 (10 günde bir) -> aylık klimatoloji
  2) ETOPO1 batimetri: santral çevresindeki (5 km) su derinliği
Çıktı: out/env/oisst_<santral>.csv, out/plant_env.csv
Kullanım: cd analiz/ml && python3 fetch_env.py <GCNT-Plume klasörü>/location.xlsx
"""
import csv, io, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

OI = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.csv"
ET = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv"
os.makedirs("out/env", exist_ok=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            txt = urllib.request.urlopen(url, timeout=300).read().decode()
            return list(csv.reader(io.StringIO(txt)))[2:]          # ilk iki satır: başlık ve birim
        except Exception as e:
            if k == tries - 1: raise
            time.sleep(5 * (k + 1))


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lat2 - lat1) * 110.57, (lon2 - lon1) * 111.32 * np.cos(np.radians(lat1)))


def one(r):
    name, lat, lon = r.Name, r.Lat, r.Lon
    out = dict(plant=name)
    # ---- batimetri: ±0,1° kutu, 1 yay dakikası ----
    rows = get(f"{ET}?altitude%5B({lat - 0.1}):1:({lat + 0.1})%5D%5B({lon - 0.1}):1:({lon + 0.1})%5D")
    a = np.array([[float(t[0]), float(t[1]), float(t[2])] for t in rows])
    d = km(lat, lon, a[:, 0], a[:, 1]); w = (a[:, 2] < 0) & (d <= 5)
    out["depth_med_5km"] = float(-np.median(a[w, 2])) if w.any() else np.nan     # metre, pozitif
    out["depth_max_5km"] = float(-a[w, 2].min()) if w.any() else np.nan
    out["water_frac_5km"] = float(w.sum() / max(1, (d <= 5).sum()))            # 5 km içindeki su oranı (kıyı şekli)
    # ---- OISST: en yakın geçerli deniz hücresi ----
    rows = get(f"{OI}?sst%5B(2010-08-01T12:00:00Z)%5D%5B(0.0)%5D%5B({lat - 0.75}):({lat + 0.75})%5D%5B({lon - 0.75}):({lon + 0.75})%5D")
    c = np.array([[float(t[2]), float(t[3]), float(t[4]) if t[4] not in ("", "NaN") else np.nan] for t in rows])
    c = c[np.isfinite(c[:, 2])]
    if not len(c):
        out["sst_cell_km"] = np.nan; return out
    j = int(np.argmin(km(lat, lon, c[:, 0], c[:, 1])))
    clat, clon = c[j, 0], c[j, 1]; out.update(sst_lat=clat, sst_lon=clon, sst_cell_km=float(km(lat, lon, clat, clon)))
    f = f"out/env/oisst_{name}.csv"
    if not os.path.exists(f):
        # 2011-2020 arası her 10 günde bir örnek: santral için aylık deniz sıcaklığı klimatolojisi (günlük dosyaların hepsini açmamak için seyrek)
        ser = [(t[0][:10], t[-1]) for t in get(f"{OI}?sst%5B(2011-01-01T12:00:00Z):10:(2020-12-31T12:00:00Z)%5D%5B(0.0)%5D%5B({clat})%5D%5B({clon})%5D") if t[-1] not in ("", "NaN")]
        pd.DataFrame(ser, columns=["date", "sst"]).to_csv(f, index=False)
    print(name, round(out["sst_cell_km"], 1), "km", flush=True)
    return out


if __name__ == "__main__":
    loc = pd.read_excel(sys.argv[1] if len(sys.argv) > 1 else "../../veri/GCNT-Plume/location.xlsx")
    loc = pd.concat([loc, pd.DataFrame([dict(Name="Akkuyu", Lat=36.144, Lon=33.541)])], ignore_index=True)
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, [r for r in loc.itertuples()]))
    pd.DataFrame(res).to_csv("out/plant_env.csv", index=False)
    print("bitti")
