"""Regresyon öznitelikleri (reg.py ortak modülü).

Kaynaklar: out/scenes.csv (GCNT-Plume sahneleri + location.xlsx), out/plant_env.csv ve out/env/oisst_*.csv (fetch_env.py).
Radius ve ısı izinin kendisinden ölçülen hiçbir değer kullanılmaz (sızıntı riski).
"""
import glob, os
import numpy as np, pandas as pd


def sst_climatology(env_dir="out/env/"):
    """Her santral için OISST 2011-2020 aylık ortalama deniz yüzeyi sıcaklığı (°C): {(santral, ay): sst}."""
    out = {}
    for f in glob.glob(env_dir + "oisst_*.csv"):
        p = os.path.basename(f)[6:-4]; d = pd.read_csv(f, parse_dates=["date"])
        for m, v in d.groupby(d.date.dt.month).sst.mean().items():
            out[(p, m)] = v
    return out


def make_features(d, env=None, clim=None):
    X = pd.DataFrame(index=d.index)
    X["log_capacity"] = np.log(d.Capacity)                         # ısıl yük ~ kurulu güç
    X["abs_lat"] = d.Lat.abs()                                     # iklim kuşağı
    m = d.date.dt.month + np.where(d.Lat < 0, 6, 0)                # güney yarımkürede mevsimi 6 ay kaydır
    X["season_sin"], X["season_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)   # döngüsel kodlama
    for loc in ["Open", "Bay", "Estuary", "Lake"]:
        X["loc_" + loc] = (d.Location == loc).astype(int)          # one-hot: kıyı tipi
    X["deep_outlet"] = (d.Drainage == "Deep").astype(int)          # derin / sığ deşarj
    X["sensor_tm"] = d.sensor.isin(["LT04", "LT05"]).astype(int)   # termal bant: TM 120 m
    X["sensor_etm"] = (d.sensor == "LE07").astype(int)             # ETM+ 60 m (referans: TIRS 100 m)
    X["year"] = d.date.dt.year
    X["plant_age"] = (d.date.dt.year - d.Start_date.dt.year).clip(lower=0)
    X["valid_frac"] = d.valid_frac                                 # gözlem koşulu: bulutsuz su oranı
    if env is not None:
        e = d[["plant"]].merge(env, on="plant", how="left").set_index(d.index)
        ok = e.sst_cell_km <= 40                                   # 40 km'den uzak OISST hücresi temsil etmez
        X["sst_clim"] = [clim.get((p, mm), np.nan) if o else np.nan for p, mm, o in zip(d.plant, d.date.dt.month, ok)]
        X["depth_med_5km"] = np.log1p(e.depth_med_5km)             # metre, log
        X["water_frac_5km"] = e.water_frac_5km                     # 5 km içindeki su oranı (kıyı şekli)
    return X


def load(path="out/scenes.csv"):
    df = pd.read_csv(path, parse_dates=["date", "Start_date"])
    env = pd.read_csv("out/plant_env.csv") if os.path.exists("out/plant_env.csv") else None
    X = make_features(df, env, sst_climatology() if env is not None else None)
    site = df.plant.str.replace(r"_\d$", "", regex=True).values      # aynı santralin deşarj noktaları tek grup
    return df, X, np.log(df.area_km2.values), site, env
