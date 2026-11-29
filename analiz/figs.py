"""Figures for the Literature / Data / Technology report (bilingual axis labels)."""
import csv, json, re, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

BLUE, ORANGE, GRAY, INK, SOFT = "#257de0", "#f47230", "#8a8f96", "#1d232a", "#5b6670"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#c9c3b8", "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ebe6dd", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
POS = 28.9  # Posidonia LT50

# ---------- OISST daily ----------
rows = [(r["date"], float(r["sst"])) for r in csv.DictReader(open("oisst_akkuyu.csv"))]
yr = collections.defaultdict(list)
for d, v in rows: yr[int(d[:4])].append(v)
years = sorted(yr)
days = [sum(1 for x in yr[y] if x >= POS) for y in years]
amax = [max(yr[y]) for y in years]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, gridspec_kw={"hspace": 0.18})
a1.bar(years, days, color=BLUE, width=0.62)
for y, d in zip(years, days):
    if y in (2013, 2024): a1.annotate(f"{d}", (y, d), xytext=(0, 3), textcoords="offset points", ha="center", color=INK, fontsize=10, fontweight="bold")
a1.set_ylabel("≥ 28,9 °C gün sayısı\nDays ≥ 28.9 °C")
a2.plot(years, amax, color=BLUE, lw=2, marker="o", ms=5)
a2.axhline(POS, color=GRAY, lw=1.2, ls="--")
a2.text(years[-1] + 0.3, POS + 0.04, "Posidonia sınırı / limit 28,9 °C", color=SOFT, fontsize=9, va="bottom", ha="right")
a2.set_ylabel("Yıllık maksimum (°C)\nAnnual maximum (°C)")
a2.set_xticks(years); a2.set_xticklabels(years, rotation=0, fontsize=9)
fig.savefig("f_oisst.png"); plt.close(fig)

# ---------- Landsat scene medians vs OISST seasonal ----------
ls = [(r["date"], float(r["median"])) for r in csv.DictReader(open("akkuyu_ts.csv"))]
oi = dict(rows)
pairs = [(v, oi[d]) for d, v in ls if d in oi]
lv, ov = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
r = float(np.corrcoef(lv, ov)[0, 1]); bias = float(np.mean(lv - ov)); mae = float(np.mean(np.abs(lv - ov)))
mon = collections.defaultdict(list)
for d, v in rows: mon[int(d[5:7])].append(v)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.scatter([int(d[5:7]) + (int(d[8:10]) - 15) / 31 for d, v in ls], [v for d, v in ls], s=16, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.4,
           label=f"Landsat sahne medyanı / scene median (n={len(ls)})")
ax.plot(range(1, 13), [np.mean(mon[m]) for m in range(1, 13)], color=INK, lw=2, label="NOAA OISST aylık ortalama / monthly mean")
ax.axhline(POS, color=GRAY, lw=1.2, ls="--"); ax.text(12.4, POS + 0.15, "28,9 °C", color=SOFT, fontsize=9, ha="right")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Oca\nJan", "Şub\nFeb", "Mar\nMar", "Nis\nApr", "May\nMay", "Haz\nJun", "Tem\nJul", "Ağu\nAug", "Eyl\nSep", "Eki\nOct", "Kas\nNov", "Ara\nDec"], fontsize=8.5)
ax.set_ylabel("Deniz yüzeyi sıcaklığı (°C)\nSea surface temperature (°C)")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.savefig("f_landsat_season.png"); plt.close(fig)

# ---------- GCNT-Plume regions ----------
names = [l.split("/")[-1].replace("_occurrence99.tif", "") for l in open("gcnt_files.txt").read().splitlines() if l.endswith("_occurrence99.tif")]
R = {}
EA = "Changjiang Chinshan DayaBay-Lingao Fuqing Haiyang Hongyanhe Kuosheng Maanshan Ningde Qinshan-1 Qinshan-2 Sanmen Tianwan Yangjiang Fukushima-1_1 Fukushima-1_2 Fukushima-2_1 Fukushima-2_2 Genkai Hamaoka_1 Hamaoka_2 Ikata Kashiwazaki-Kariwa_1 Kashiwazaki-Kariwa_2 Ohi Onagawa Sendai Shimane Takahama Tokai Tomari Tsuruga Hanbit Hanul Kori Wolsong".split()
GL = "Big_Rock_Point Bruce_1 Bruce_2 Donald_Cook Enrico_Fermi_II Kewaunee Nine_Mile_Point Palisades Point_Beach Robert_E_Ginna Zion".split()
NAC = "Calivert_Cliffs Crystal_River Diablo_Canyon Millstone Pilgrim Laguna_Verde".split()
EU = "Barseback Dungeness Flamanville Gravelines Greifswald Heysham Hinkley-Point Hunterston Oskarshamn Sizewell Torness Wylfa".split()
MED = "Latina Vandellos".split()
SA = "Kudankulam_1 Kudankulam_2 Madras Tarapur_1 Tarapur_2".split()
OT = "Angra Koeberg".split()
LAB = [("Doğu Asya\nEast Asia", EA), ("Kuzey Avrupa\nNorthern Europe", EU), ("Büyük Göller\nGreat Lakes", GL), ("K. Amerika kıyısı\nN. American coast", NAC),
       ("Güney Asya\nSouth Asia", SA), ("Akdeniz\nMediterranean", MED), ("Diğer\nOther", OT)]
assigned = set(sum([l for _, l in LAB], []))
missing = [n for n in names if n not in assigned]
assert not missing, missing
preds = [l for l in open("gcnt_files.txt").read().splitlines() if l.startswith("prediction50_hard/") and l.endswith(".tif")]
per = collections.Counter()
for p in preds:
    m = re.match(r"prediction50_hard/pred50_\d+_(.+?)_L[CTE]0\d_", p)
    if m: per[m.group(1)] += 1
outlets = [len(l) for _, l in LAB]; imgs = [sum(per[n] for n in l) for _, l in LAB]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
yy = np.arange(len(LAB))[::-1]
cols = [ORANGE if "Akdeniz" in n else BLUE for n, _ in LAB]
a1.barh(yy, outlets, color=cols, height=0.62); a2.barh(yy, imgs, color=cols, height=0.62)
for y, v in zip(yy, outlets): a1.text(v + 0.6, y, str(v), va="center", fontsize=9, color=INK)
for y, v in zip(yy, imgs): a2.text(v + 40, y, f"{v:,}".replace(",", "."), va="center", fontsize=9, color=INK)
a1.set_yticks(yy); a1.set_yticklabels([n for n, _ in LAB], fontsize=8.5)
a1.set_xlabel("Çıkış noktası / outlets"); a2.set_xlabel("Görüntü / images")
a1.set_xlim(0, max(outlets) * 1.2); a2.set_xlim(0, max(imgs) * 1.22)
for a in (a1, a2): a.grid(axis="y", visible=False)
fig.savefig("f_gcnt_regions.png"); plt.close(fig)

# ---------- Bio-ORACLE decadal max SST ----------
base = [(2000, 29.19), (2010, 29.78)]
s245 = [(2020, 31.02), (2030, 31.04), (2040, 31.53), (2050, 31.82), (2060, 32.18), (2070, 32.37), (2080, 32.55), (2090, 32.66)]
s585 = [(2020, 30.88), (2030, 31.33), (2040, 31.83), (2050, 32.32), (2060, 32.82), (2070, 33.41), (2080, 34.27), (2090, 35.00)]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.plot(*zip(*base), color=INK, lw=2, marker="o", ms=6, label="Gözlem tabanlı / baseline 2000–2019")
ax.plot(*zip(*s245), color=BLUE, lw=2, marker="o", ms=5, label="SSP2-4.5")
ax.plot(*zip(*s585), color=ORANGE, lw=2, marker="o", ms=5, label="SSP5-8.5")
ax.axhline(POS, color=GRAY, lw=1.2, ls="--"); ax.set_ylim(28.4, 35.6); ax.text(2089, POS + 0.08, "Posidonia sınırı / limit 28,9 °C", color=SOFT, fontsize=9, ha="right", va="bottom")
ax.set_xticks(range(2000, 2100, 10)); ax.set_xticklabels([f"{d}s" for d in range(2000, 2100, 10)], fontsize=8.5)
ax.set_ylabel("On yıllık yaz maksimumu (°C)\nDecadal max SST (°C)")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.savefig("f_biooracle.png"); plt.close(fig)

# ---------- OBIS species by class ----------
ck = json.load(open("obis_checklist.json"))["results"]
sp = [x for x in ck if x.get("taxonRank") == "Species"]
cc = collections.Counter((x.get("class") or "?") for x in sp).most_common(9)
TR = {"Teleostei": "Kemikli balıklar / Bony fishes", "Aves": "Kuşlar / Birds", "Gastropoda": "Salyangozlar / Gastropods", "Globothalamea": "Foraminiferler / Forams",
      "Malacostraca": "Kabuklular / Crustaceans", "Bivalvia": "Çift kabuklular / Bivalves", "Mammalia": "Memeliler / Mammals", "Magnoliopsida": "Deniz çayırları vb. / Seagrasses etc.",
      "Dinophyceae": "Dinoflagellatlar / Dinoflagellates", "Elasmobranchii": "Köpekbalığı ve vatoz / Sharks & rays", "Testudines": "Kaplumbağalar / Turtles", "Reptilia": "Sürüngenler / Reptiles"}
fig, ax = plt.subplots(figsize=(7.2, 3.6))
yy = np.arange(len(cc))[::-1]
ax.barh(yy, [v for _, v in cc], color=BLUE, height=0.62)
for y, (_, v) in zip(yy, cc): ax.text(v + 0.8, y, str(v), va="center", fontsize=9, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([TR.get(k, k) for k, _ in cc], fontsize=8.5)
ax.set_xlabel("Tür sayısı / number of species"); ax.grid(axis="y", visible=False); ax.set_xlim(0, cc[0][1] * 1.15)
fig.savefig("f_obis.png"); plt.close(fig)

# ---------- plume maps composite ----------
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.6), gridspec_kw={"wspace": 0.04})
for a, f, t in [(axs[0], "c_barakah.png", "Barakah (BAE / UAE) · 10.08.2025"), (axs[1], "c_vandellos.png", "Vandellòs (İspanya / Spain) · 31.03.2025")]:
    a.imshow(plt.imread(f)); a.set_axis_off(); a.set_title(t, fontsize=9, color=INK, loc="left")
cb = fig.colorbar(ScalarMappable(Normalize(-1, 4), cmap="inferno"), ax=axs, fraction=0.025, pad=0.01)
cb.set_label("ΔT (°C)", fontsize=9); cb.ax.tick_params(labelsize=8)
fig.savefig("f_plumes.png"); plt.close(fig)


# ---------- Vandellòs plume size by month ----------
vr = list(csv.DictReader(open("vandellos_multi.csv")))
fig, ax = plt.subplots(figsize=(7.2, 3.6))
rng = np.random.default_rng(1)
xs = [int(x["date"][5:7]) + rng.uniform(-0.22, 0.22) for x in vr]; ys = [float(x["area_gt1_km2"]) for x in vr]
ax.scatter(xs, ys, s=14, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.4, label=f"Landsat sahnesi / scene (n={len(vr)})")
vm = collections.defaultdict(list)
for x in vr: vm[int(x["date"][5:7])].append(float(x["area_gt1_km2"]))
ax.plot(range(1, 13), [np.median(vm[m]) for m in range(1, 13)], color=INK, lw=2, marker="_", ms=14, label="Aylık medyan / monthly median")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Oca\nJan", "Şub\nFeb", "Mar\nMar", "Nis\nApr", "May\nMay", "Haz\nJun", "Tem\nJul", "Ağu\nAug", "Eyl\nSep", "Eki\nOct", "Kas\nNov", "Ara\nDec"], fontsize=8.5)
ax.set_ylabel("ΔT > 1 °C alan (km²)\nArea with ΔT > 1 °C (km²)")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.savefig("f_vandellos_season.png"); plt.close(fig)

stats = {"oisst_n": len(rows), "oisst_years": [years[0], years[-1]], "days_ge_289": dict(zip(years, days)), "annual_max": dict(zip(years, [round(x, 2) for x in amax])),
         "landsat_n": len(ls), "match_n": len(pairs), "r": round(r, 3), "bias": round(bias, 2), "mae": round(mae, 2),
         "landsat_min": round(min(v for _, v in ls), 2), "landsat_max": round(max(v for _, v in ls), 2),
         "monthly_mean": {m: round(float(np.mean(mon[m])), 2) for m in range(1, 13)},
         "outlets_by_region": dict(zip([n.split("\n")[1] for n, _ in LAB], outlets)), "images_by_region": dict(zip([n.split("\n")[1] for n, _ in LAB], imgs)),
         "total_images": sum(imgs), "obis_species": len(sp), "obis_classes": cc}
json.dump(stats, open("stats.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: stats[k] for k in ["landsat_n", "match_n", "r", "bias", "mae", "landsat_min", "landsat_max", "total_images", "outlets_by_region", "images_by_region", "obis_species"]}, ensure_ascii=False))
