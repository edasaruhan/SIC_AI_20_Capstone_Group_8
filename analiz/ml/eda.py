"""Keşifsel veri analizi (EDA) şekilleri, Türkçe ve İngilizce. Girdi: out/scenes.csv, out/arrays.npz. Çıktı: out/fig/*.png"""
import os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr

os.makedirs("out/fig", exist_ok=True)
INK, SOFT, HAIR, ACC, GRID = "#111111", "#555555", "#c9c4b8", "#7a1f1f", "#ebe6dd"
LOC_C = {"Open": "#3567a8", "Bay": "#b84a32", "Estuary": "#2f8f70", "Lake": "#a98420"}     # doğrulanmış kategorik palet (sabit sıra)
SENS_C = {"TM": "#3567a8", "ETM+": "#b84a32", "OLI/TIRS": "#2f8f70"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "figure.dpi": 220, "savefig.bbox": "tight", "axes.edgecolor": HAIR,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False})

L = {"tr": dict(area="Isı izi alanı (km², log)", count="Sahne sayısı", median="medyan", cap="Kurulu güç (MW, log)", pm="Santral medyan alanı (km², log)",
                loc={"Open": "Açık kıyı", "Bay": "Körfez", "Estuary": "Haliç", "Lake": "Göl"}, month="Ay (güney yarımküre 6 ay kaydırıldı)",
                rel="Alan / santral medyanı", frac="Isı izi piksel oranı (%)", dens="Yoğunluk", bg="arka plan", pl="ısı izi", dt="ΔT (°C)", year="Yıl",
                months=["O", "Ş", "M", "N", "M", "H", "T", "A", "E", "E", "K", "A"], pooled="toplam oran", land="kara / bulut",
                a="(a)", b="(b)", c="(c)", d="(d)"),
     "en": dict(area="Plume area (km², log)", count="Scenes", median="median", cap="Installed capacity (MW, log)", pm="Plant median area (km², log)",
                loc={"Open": "Open coast", "Bay": "Bay", "Estuary": "Estuary", "Lake": "Lake"}, month="Month (southern hemisphere shifted by 6)",
                rel="Area / plant median", frac="Plume pixel share (%)", dens="Density", bg="background", pl="plume", dt="ΔT (°C)", year="Year",
                months=list("JFMAMJJASOND"), pooled="pooled share", land="land / cloud", a="(a)", b="(b)", c="(c)", d="(d)")}

df = pd.read_csv("out/scenes.csv", parse_dates=["date"])
df["m_adj"] = ((df.date.dt.month - 1 + np.where(df.Lat < 0, 6, 0)) % 12) + 1
df["rel"] = df.area_km2 / df.groupby("plant").area_km2.transform("median")
df["sens"] = df.sensor.map({"LT04": "TM", "LT05": "TM", "LE07": "ETM+", "LC08": "OLI/TIRS"})
Z = np.load("out/arrays.npz", allow_pickle=True); DT, MK = Z["dt"], Z["mask"]

# piksel istatistikleri (60 m): sahne başına ısı izi oranı ve ΔT dağılımları
rng = np.random.default_rng(0); fr, bgv, plv = [], [], []
for d, m in zip(DT, MK):
    d = d.astype(np.float32); v = np.isfinite(d); fr.append(100 * m[v].mean())
    b, p = d[v & (m == 0)], d[v & (m > 0)]
    bgv.append(rng.choice(b, min(300, b.size), replace=False)); plv.append(p)
fr = np.array(fr); bgv = np.concatenate(bgv); plv = np.concatenate(plv)
pooled = sum(int(m[np.isfinite(d.astype(np.float32))].sum()) for d, m in zip(DT, MK)) / sum(int(np.isfinite(d.astype(np.float32)).sum()) for d in DT)
stats = dict(n=len(df), plants=int(df.plant.nunique()), area_median=float(df.area_km2.median()), area_mean=float(df.area_km2.mean()),
             area_max=float(df.area_km2.max()), frac_median=float(np.median(fr)), pooled_pos=float(pooled),
             dt_plume_median=float(np.median(plv)), dt_bg_p99=float(np.percentile(bgv, 99)), dt_plume_p10=float(np.percentile(plv, 10)),
             by_loc=df.groupby("Location").area_km2.median().to_dict(), n_loc=df.Location.value_counts().to_dict(),
             sensors=df.sens.value_counts().to_dict(), years=[int(df.date.dt.year.min()), int(df.date.dt.year.max())])
pm = df.groupby("plant").agg(area=("area_km2", "median"), cap=("Capacity", "first"), loc=("Location", "first"), n=("area_km2", "size"))
rho, pv = spearmanr(pm.cap, pm.area); stats.update(spearman_cap=float(rho), spearman_p=float(pv))
mon = df.groupby("m_adj").rel.quantile([0.25, 0.5, 0.75]).unstack()
stats["season_peak_month"] = int(mon[0.5].idxmax()); stats["season_ratio"] = float(mon[0.5].max() / mon[0.5].min())
json.dump(stats, open("out/eda_stats.json", "w"), indent=1, default=float)
print(json.dumps(stats, indent=1, default=float))


def label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", color=INK, ha="right", va="bottom")


for lang, T in L.items():
    # ---------- Şekil: genel görünüm ----------
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw=dict(hspace=0.45, wspace=0.32))
    a = ax[0, 0]; bins = np.logspace(-2, 2, 41)
    a.hist(df.area_km2, bins=bins, color="#3567a8", edgecolor="white", linewidth=0.6); a.set_xscale("log")
    a.axvline(df.area_km2.median(), color=INK, lw=1, ls="--")
    a.text(0.03, 0.95, f"{T['median']} {df.area_km2.median():.2f} km²".replace(".", "," if lang == "tr" else "."), color=INK, fontsize=8, transform=a.transAxes, va="top")
    a.set_xlabel(T["area"]); a.set_ylabel(T["count"]); label(a, T["a"])
    a = ax[0, 1]
    for k, c in LOC_C.items():
        s = pm[pm["loc"] == k]; a.scatter(s.cap, s.area, s=26, color=c, edgecolor="white", linewidth=0.6, label=T["loc"][k], zorder=3)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(T["cap"]); a.set_ylabel(T["pm"])
    a.text(0.03, 0.95, f"Spearman ρ = {rho:.2f}".replace(".", "," if lang == "tr" else "."), transform=a.transAxes, color=INK, va="top", fontsize=8)
    a.set_ylim(0.025, 30); a.legend(fontsize=7.2, loc="upper left", bbox_to_anchor=(0.0, 0.9), ncol=2, handletextpad=0.1, columnspacing=0.8); label(a, T["b"])
    a = ax[1, 0]; order = list(LOC_C)
    bp = a.boxplot([df[df.Location == k].area_km2 for k in order], widths=0.55, patch_artist=True, showfliers=False,
                   medianprops=dict(color=INK, lw=1.3), whiskerprops=dict(color=SOFT), capprops=dict(color=SOFT))
    for p, k in zip(bp["boxes"], order): p.set_facecolor(LOC_C[k]); p.set_alpha(0.85); p.set_edgecolor("white")
    a.set_yscale("log"); a.set_xticks(range(1, 5)); a.set_xticklabels([f"{T['loc'][k]}\nn={stats['n_loc'][k]}" for k in order], fontsize=7.6)
    a.set_ylabel(T["area"]); label(a, T["c"])
    a = ax[1, 1]; x = mon.index.values
    a.fill_between(x, mon[0.25], mon[0.75], color="#3567a8", alpha=0.18, linewidth=0)
    a.plot(x, mon[0.5], color="#3567a8", lw=2, marker="o", ms=4)
    a.axhline(1, color=SOFT, lw=0.8, ls=":")
    a.set_xticks(x); a.set_xticklabels(T["months"]); a.set_xlabel(T["month"]); a.set_ylabel(T["rel"]); label(a, T["d"])
    fig.savefig(f"out/fig/eda_overview_{lang}.png"); plt.close(fig)

    # ---------- Şekil: sınıf dengesizliği, ΔT dağılımı, sensör kapsamı ----------
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.42))
    a = ax[0]; a.hist(fr, bins=np.linspace(0, 20, 41), color="#3567a8", edgecolor="white", linewidth=0.5)
    a.axvline(100 * pooled, color=INK, lw=1, ls="--")
    a.text(100 * pooled + 0.6, a.get_ylim()[1] * 0.9, f"{T['pooled']}\n%{100 * pooled:.1f}".replace(".", ",") if lang == "tr" else f"{T['pooled']}\n{100 * pooled:.1f}%", fontsize=7.4, color=INK, va="top")
    a.set_xlabel(T["frac"]); a.set_ylabel(T["count"]); label(a, T["a"])
    a = ax[1]; bb = np.linspace(-4, 10, 71)
    a.hist(bgv, bins=bb, density=True, color="#8a8f96", alpha=0.6, label=T["bg"]); a.hist(plv, bins=bb, density=True, color=ACC, alpha=0.7, label=T["pl"])
    a.set_xlabel(T["dt"]); a.set_ylabel(T["dens"]); a.legend(fontsize=7.4); label(a, T["b"])
    a = ax[2]; yc = df.groupby([df.date.dt.year, "sens"]).size().unstack(fill_value=0)[list(SENS_C)]
    bot = np.zeros(len(yc))
    for k, c in SENS_C.items():
        a.bar(yc.index, yc[k], bottom=bot, color=c, width=0.85, label=k, edgecolor="white", linewidth=0.3); bot += yc[k].values
    a.set_ylim(0, 560); a.set_xlabel(T["year"]); a.set_ylabel(T["count"]); a.legend(fontsize=6.8, loc="upper left", ncol=3, handlelength=1, columnspacing=0.7, handletextpad=0.3); label(a, T["c"])
    fig.savefig(f"out/fig/eda_pixels_{lang}.png"); plt.close(fig)

    # ---------- Şekil: örnek sahneler ----------
    pick = []
    for k in LOC_C:
        s = df[(df.Location == k) & (df.valid_frac > 0.5)]
        pick.append(s.iloc[(s.area_km2 - s.area_km2.quantile(0.8)).abs().argsort().iloc[0]].name)
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.06))
    cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("#d9d5cc")
    for a, i in zip(ax, pick):
        d = DT[i].astype(np.float32); m = MK[i]; h, w = d.shape; s = min(h, w, 110)
        d, m = d[h // 2 - s // 2:h // 2 + s // 2, w // 2 - s // 2:w // 2 + s // 2], m[h // 2 - s // 2:h // 2 + s // 2, w // 2 - s // 2:w // 2 + s // 2]
        im = a.imshow(d, cmap=cm, norm=TwoSlopeNorm(0, -3, 6), interpolation="nearest")
        a.contour(m, levels=[0.5], colors=INK, linewidths=0.9)
        a.plot(s / 2 - 0.5, s / 2 - 0.5, marker="^", color=INK, ms=5, mec="white", mew=0.6)
        r = df.loc[i]
        a.set_title(f"{r.plant.replace('_', ' ')}\n{r.date:%Y-%m-%d} · {T['loc'][r.Location]}", fontsize=7.4, color=INK)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values(): sp.set_visible(True); sp.set_color(HAIR)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label(T["dt"], fontsize=7.6); cb.ax.tick_params(labelsize=7)
    fig.savefig(f"out/fig/eda_examples_{lang}.png"); plt.close(fig)
print("bitti")
