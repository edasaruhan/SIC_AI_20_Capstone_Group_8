"""TAHMİN ET: santral ve çevre özelliklerinden ısı izi alanı regresyonu, model keşfi ve ön Akkuyu tahmini.

Her satır bir Landsat sahnesidir; hedef log(alan_km²).
Doğrulama santral bazlı GroupKFold(5): test katındaki santral eğitimde hiç görülmez (Akkuyu için gerçekçi senaryo).
XGBoost hiperparametreleri iç içe (nested) çapraz doğrulamayla seçilir: dış 5 kat değerlendirme, iç 3 kat seçim.
Kullanım:  cd analiz/ml && python3 reg.py      (girdi: out/scenes.csv, out/plant_env.csv, out/env/)
"""
import itertools, json
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from reg_feats import load, make_features, sst_climatology

OUT = "out/"
df, X, y, g, env = load()          # g: santral (saha) grubu
po = df.plant.values                 # deşarj noktası

BASE = ["log_capacity", "abs_lat", "season_sin", "season_cos", "loc_Open", "loc_Bay", "loc_Estuary", "loc_Lake", "deep_outlet", "sensor_tm", "sensor_etm", "valid_frac"]
SETS = {"A": BASE + ["year", "plant_age"],                      # tüm üst veriler
        "B": BASE,                                              # fiziksel + gözlem (santrali "tanıtan" yıl ve yaş çıkarıldı)
        "C": BASE + ["sst_clim", "depth_med_5km", "water_frac_5km"],  # + çevre: deniz sıcaklığı iklimi ve batimetri
        "D": ["log_capacity", "season_sin", "season_cos"]}      # en sade: güç + mevsim
GRID = [dict(max_depth=d, min_child_weight=w, n_estimators=n, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8)
        for d, w, n in itertools.product([2, 3, 5], [20, 100], [200, 500])]


def xgb_model(p, cols):
    mono = tuple(1 if c == "log_capacity" else 0 for c in cols)       # fiziksel kısıt: güç arttıkça alan azalmaz
    return xgb.XGBRegressor(**p, monotone_constraints=mono, n_jobs=2, random_state=0, tree_method="hist")


def pick_xgb(Xt, yt, gt, cols):
    """İç GroupKFold(3): en düşük RMSE'yi veren hiperparametreler."""
    sc = [np.mean([mean_squared_error(yt[b], xgb_model(p, cols).fit(Xt.iloc[a], yt[a]).predict(Xt.iloc[b])) ** 0.5
                   for a, b in GroupKFold(3).split(Xt, yt, gt)]) for p in GRID]
    return GRID[int(np.argmin(sc))]


ridge = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
rf = lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=2, random_state=0))


def metrics(p):
    pl = pd.DataFrame(dict(g=po, y=y, p=p)).groupby("g").median()         # deşarj noktası düzeyi: sahne medyanları
    return dict(mae_log=mean_absolute_error(y, p), rmse_log=mean_squared_error(y, p) ** 0.5, r2=r2_score(y, p),
                medae_km2=float(np.median(np.abs(np.exp(y) - np.exp(p)))), plant_r2=r2_score(pl.y, pl.p),
                plant_mae_log=mean_absolute_error(pl.y, pl.p))


folds = list(GroupKFold(5).split(X, y, g))
oof, chosen, rows = {}, {}, []
for sn, cols in SETS.items():
    Xs = X[cols]
    o = {k: np.zeros(len(y)) for k in ["mean", "ridge", "rf", "xgb"]}; chosen[sn] = []
    for a, b in folds:
        o["mean"][b] = y[a].mean()
        o["ridge"][b] = ridge().fit(Xs.iloc[a], y[a]).predict(Xs.iloc[b])
        o["rf"][b] = rf().fit(Xs.iloc[a], y[a]).predict(Xs.iloc[b])
        p = pick_xgb(Xs.iloc[a], y[a], g[a], cols); chosen[sn].append(p)
        o["xgb"][b] = xgb_model(p, cols).fit(Xs.iloc[a], y[a]).predict(Xs.iloc[b])
    for k, v in o.items():
        oof[(sn, k)] = v; rows.append(dict(set=sn, model=k, **metrics(v)))
        print(sn, k, {a: round(b, 3) for a, b in rows[-1].items() if a not in ("set", "model")}, flush=True)
ex = pd.DataFrame(rows); ex.to_csv(OUT + "reg_explore.csv", index=False)

# ---- en iyi birleşim (sahne düzeyi MAE) ve son model ----
best = ex[ex.model != "mean"].sort_values("mae_log").iloc[0]
BS, BM = best.set, best.model; cols = SETS[BS]
cnt = pd.Series([json.dumps(c, sort_keys=True) for c in chosen[BS]]).value_counts(); P_X = json.loads(cnt.index[0])
final = {"ridge": ridge, "rf": rf}.get(BM, lambda: xgb_model(P_X, cols))().fit(X[cols], y)
groups = {"Kurulu güç": ["log_capacity"], "Mevsim": ["season_sin", "season_cos"], "Enlem": ["abs_lat"], "Kıyı tipi": ["loc_Open", "loc_Bay", "loc_Estuary", "loc_Lake"],
          "Deşarj derinliği": ["deep_outlet"], "Sensör": ["sensor_tm", "sensor_etm"], "Yıl": ["year"], "Santral yaşı": ["plant_age"],
          "Bulutsuz su oranı": ["valid_frac"], "Deniz sıcaklığı (iklim)": ["sst_clim"], "Batimetri": ["depth_med_5km", "water_frac_5km"]}
# XGBoost için TreeSHAP (planlanan model, açıklama hep bunun üzerinden), seçilen model doğrusal ise ayrıca katsayı katkıları
xf = xgb_model(P_X, cols).fit(X[cols], y)
contrib = pd.DataFrame(xf.get_booster().predict(xgb.DMatrix(X[cols]), pred_contribs=True)[:, :-1], columns=cols)
shap = {k: float(contrib[[c for c in v if c in cols]].sum(axis=1).abs().mean()) for k, v in groups.items() if any(c in cols for c in v)}
lin = None
if BM == "ridge":
    Xt = final[:-1].transform(X[cols]); co = pd.DataFrame(Xt * final[-1].coef_, columns=cols)
    lin = {k: float(co[[c for c in v if c in cols]].sum(axis=1).abs().mean()) for k, v in groups.items() if any(c in cols for c in v)}
    lin_coef = dict(zip(cols, final[-1].coef_.tolist()))

pd.DataFrame(dict(plant=po, site=g, Location=df.Location, y=y, **{f"oof_{k}": oof[(BS, k)] for k in ["mean", "ridge", "rf", "xgb"]})).to_csv(OUT + "reg_oof.csv", index=False)

# ---- ön Akkuyu tahmini ----
# Varsayımlar: 36,14° K, açık kıyı, sığ yüzey deşarjı, Landsat 8/9 (TIRS), 2027, santral yaşı 0, ortanca bulutsuz su oranı.
res_oof = y - oof[(BS, BM)]; q10, q90 = np.quantile(res_oof, [0.10, 0.90])       # santral dışı hata dağılımından %80 aralık
clim = sst_climatology(); ak = []
for cap in [1200, 4800]:
    for month in range(1, 13):
        d = pd.DataFrame(dict(plant=["Akkuyu"], Capacity=[cap], Lat=[36.144], date=[pd.Timestamp(2027, month, 15)], Location=["Open"], Drainage=["Shallow"],
                              sensor=["LC08"], Start_date=[pd.Timestamp(2027, 1, 1)], valid_frac=[df.valid_frac.median()]))
        p = final.predict(make_features(d, env, clim)[cols])[0]
        ak.append(dict(capacity=cap, month=month, area_km2=float(np.exp(p)), lo=float(np.exp(p + q10)), hi=float(np.exp(p + q90)),
                       sst=clim.get(("Akkuyu", month), np.nan)))
ak = pd.DataFrame(ak); ak.to_csv(OUT + "akkuyu_pred.csv", index=False)

pid = pd.Series(y).groupby(po).transform("mean"); pmo = pd.Series(y).groupby([po, df.date.dt.month.values]).transform("mean")
res = {"n": len(y), "n_sites": int(len(set(g))), "n_outlets": int(len(set(po))), "sets": SETS, "grid": GRID, "chosen": chosen, "best_set": BS, "best_model": BM, "xgb_params": P_X,
       "metrics": {k: metrics(oof[(BS, k)]) for k in ["mean", "ridge", "rf", "xgb"]}, "explore": rows,
       "var_plant": float(r2_score(y, pid)), "var_plant_month": float(r2_score(y, pmo)),
       "shap_mean_abs": shap, "linear_contrib": lin, "linear_coef": lin_coef if lin else None,
       "interval_q": [float(q10), float(q90)], "all_median_km2": float(np.median(np.exp(y))),
       "akkuyu": {str(c): dict(mean=float(ak[ak.capacity == c].area_km2.mean()), aug=ak[(ak.capacity == c) & (ak.month == 8)].iloc[0].to_dict(),
                               feb=ak[(ak.capacity == c) & (ak.month == 2)].iloc[0].to_dict(), peak=ak[ak.capacity == c].sort_values("area_km2").iloc[-1].to_dict())
                  for c in [1200, 4800]},
       "env_coverage": {"sst": float(X.sst_clim.notna().mean()), "depth": float(X.depth_med_5km.notna().mean())},
       "akkuyu_env": env[env.plant == "Akkuyu"].iloc[0].to_dict()}
print("en iyi:", BS, BM, P_X); print(ak.round(2).to_string())
json.dump(res, open(OUT + "reg_metrics.json", "w"), indent=1, default=float)
print("bitti")
