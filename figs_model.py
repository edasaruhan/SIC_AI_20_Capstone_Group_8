"""Model keşfi şekilleri (TR ve EN): eğitim eğrileri, karışıklık matrisleri, ROC/PR, örnek tahminler, regresyon ve Akkuyu tahmini."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap

INK, SOFT, HAIR, ACC, GRID = "#111111", "#555555", "#c9c4b8", "#7a1f1f", "#ebe6dd"
C1, C2, C3, C4 = "#3567a8", "#b84a32", "#2f8f70", "#a98420"          # doğrulanmış kategorik palet, sabit sıra
LOC_C = {"Open": C1, "Bay": C2, "Estuary": C3, "Lake": C4}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "figure.dpi": 220, "savefig.bbox": "tight", "axes.edgecolor": HAIR,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False})
S = json.load(open("out/seg_metrics.json")); H = pd.read_csv("out/seg_history.csv")
R = json.load(open("out/reg_metrics.json")); O = pd.read_csv("out/reg_oof.csv"); A = pd.read_csv("out/akkuyu_pred.csv")
E = np.load("out/seg_examples.npz")
dec = lambda lang, s: s.replace(".", ",") if lang == "tr" else s

L = {"tr": dict(ep="Tur (epoch)", loss="Kayıp", tr="eğitim", va="doğrulama", score="Doğrulama skoru", pred="Tahmin", true="Gerçek",
                bg="arka plan", pl="ısı izi", fpr="Yanlış pozitif oranı", tpr="Doğru pozitif oranı (duyarlılık)", prec="Kesinlik", rec="Duyarlılık",
                unet="U-Net", dt="ΔT skoru", thr="Eşik + konum", test="Test (görülmemiş santraller)", med="Akdeniz testi", iou="IoU (havuzlanmış)",
                names={"thr1": "ΔT > 1 °C", "thr_best": "ΔT > en iyi eşik", "thr_best_loc": "Eşik + konum", "unet": "U-Net"},
                cols=["ΔT (°C)", "Etiket (GCNT-Plume)", "Eşik + konum", "U-Net"], area_t="Etiket alanı (km², log)", area_p="U-Net alanı (km², log)",
                models={"mean": "Ortalama", "ridge": "Ridge", "rf": "Random Forest", "xgb": "XGBoost"}, mae="MAE (log alan)", obs="Gözlenen medyan alan (km², log)",
                prd="Tahmin edilen medyan alan (km², log)", shap="Ortalama |SHAP| (log alan)", month="Ay", akarea="Beklenen ısı izi alanı (km²)",
                u1="1 ünite (1.200 MW)", u4="4 ünite (4.800 MW)", band="%80 aralık", allmed="eğitim sahnelerinin medyanı", test_s="Test", med_s="Akdeniz",
                short={"thr1": "ΔT > 1 °C", "thr_best": "En iyi eşik", "thr_best_loc": "Eşik + konum", "unet": "U-Net"},
                months=["O", "Ş", "M", "N", "M", "H", "T", "A", "E", "E", "K", "A"], groups=None),
     "en": dict(ep="Epoch", loss="Loss", tr="train", va="validation", score="Validation score", pred="Predicted", true="True",
                bg="background", pl="plume", fpr="False positive rate", tpr="True positive rate (recall)", prec="Precision", rec="Recall",
                unet="U-Net", dt="ΔT score", thr="Threshold + location", test="Test (unseen plants)", med="Mediterranean test", iou="IoU (pooled)",
                names={"thr1": "ΔT > 1 °C", "thr_best": "ΔT > best threshold", "thr_best_loc": "Threshold + location", "unet": "U-Net"},
                cols=["ΔT (°C)", "Label (GCNT-Plume)", "Threshold + location", "U-Net"], area_t="Label area (km², log)", area_p="U-Net area (km², log)",
                models={"mean": "Mean", "ridge": "Ridge", "rf": "Random Forest", "xgb": "XGBoost"}, mae="MAE (log area)", obs="Observed median area (km², log)",
                prd="Predicted median area (km², log)", shap="Mean |SHAP| (log area)", month="Month", akarea="Expected plume area (km²)",
                u1="1 unit (1,200 MW)", u4="4 units (4,800 MW)", band="80% range", allmed="median of training scenes", test_s="Test", med_s="Mediterranean",
                short={"thr1": "ΔT > 1 °C", "thr_best": "Best threshold", "thr_best_loc": "Thr. + location", "unet": "U-Net"},
                months=list("JFMAMJJASOND"),
                groups={"Kurulu güç": "Capacity", "Mevsim": "Season", "Enlem": "Latitude", "Kıyı tipi": "Coast type", "Deşarj derinliği": "Outlet depth",
                        "Sensör": "Sensor", "Yıl": "Year", "Santral yaşı": "Plant age", "Bulutsuz su oranı": "Clear-water share",
                        "Deniz sıcaklığı (iklim)": "Sea temperature", "Batimetri": "Bathymetry"})}
GR_TR = {"Deniz sıcaklığı (iklim)": "Deniz sıcaklığı"}


def label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", color=INK, ha="right", va="bottom")


def cm_plot(ax, cm, T, lang, title):
    cm = np.array(cm, float); n = cm / cm.sum(1, keepdims=True)
    ax.imshow(n, cmap=ListedColormap(plt.get_cmap("Blues")(np.linspace(0.05, 0.75, 256))), vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, dec(lang, f"{100 * n[i, j]:.1f}%") if lang == "en" else f"%{100 * n[i, j]:.1f}".replace(".", ","), ha="center", va="center",
                    color="white" if n[i, j] > 0.55 else INK, fontsize=8.5, fontweight="bold")
            ax.text(j, i + 0.22, f"{int(cm[i, j]):,}".replace(",", "." if lang == "tr" else ","), ha="center", va="center",
                    color="white" if n[i, j] > 0.55 else SOFT, fontsize=6.4)
    ax.set_xticks([0, 1]); ax.set_xticklabels([T["bg"], T["pl"]]); ax.set_yticks([0, 1]); ax.set_yticklabels([T["bg"], T["pl"]], rotation=90, va="center")
    ax.set_xlabel(T["pred"]); ax.set_ylabel(T["true"]); ax.grid(False); ax.set_title(title, fontsize=8.2, color=INK)
    for sp in ax.spines.values(): sp.set_visible(False)


for lang, T in L.items():
    # ---------- eğitim eğrileri ----------
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.3))
    a = ax[0]; a.plot(H.epoch, H.train_loss, color=C1, lw=2, label=T["tr"]); a.plot(H.epoch, H.val_loss, color=C2, lw=2, label=T["va"])
    a.set_xticks(range(2, len(H) + 1, 2)); a.set_xlabel(T["ep"]); a.set_ylabel(T["loss"]); a.legend(fontsize=7.5); label(a, "(a)")
    a = ax[1]; a.plot(H.epoch, H.val_iou, color=C1, lw=2, label="IoU"); a.plot(H.epoch, H.val_f1, color=C3, lw=2, label="F1")
    b = int(H.val_f1.idxmax()); a.plot(H.epoch[b], H.val_f1[b], "o", color=C3, ms=6, mec="white")
    a.set_xticks(range(2, len(H) + 1, 2)); a.set_xlabel(T["ep"]); a.set_ylabel(T["score"]); a.legend(fontsize=7.5, loc="center right"); label(a, "(b)")
    fig.savefig(f"out/fig/seg_curves_{lang}.png"); plt.close(fig)

    # ---------- değerlendirme: karışıklık matrisleri, ROC, PR, IoU özeti, alan ----------
    M = S["metrics"]; cu = S["curves"]
    fig = plt.figure(figsize=(7.4, 5.0)); gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.62)
    cm_plot(fig.add_subplot(gs[0, 0]), M["thr_best_loc"]["test"]["cm"], T, lang, T["thr"]); label(fig.axes[-1], "(a)")
    cm_plot(fig.add_subplot(gs[0, 1]), M["unet"]["test"]["cm"], T, lang, "U-Net"); label(fig.axes[-1], "(b)")
    a = fig.add_subplot(gs[0, 2]); names = ["thr1", "thr_best", "thr_best_loc", "unet"]; y = np.arange(len(names))
    a.barh(y - 0.19, [M[n]["test"]["iou"] for n in names], height=0.36, color=C1, label=T["test_s"])
    a.barh(y + 0.19, [M[n]["med"]["iou"] for n in names], height=0.36, color=C4, label=T["med_s"])
    for k, n in enumerate(names):
        for off, s in [(-0.19, "test"), (0.19, "med")]:
            a.text(M[n][s]["iou"] + 0.01, k + off, dec(lang, f"{M[n][s]['iou']:.2f}"), va="center", fontsize=6.6, color=INK)
    a.set_yticks(y); a.set_yticklabels([T["short"][n] for n in names], fontsize=7.2); a.invert_yaxis(); a.set_xlim(0, 1)
    a.set_xlabel(T["iou"]); a.legend(fontsize=6.6, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, handlelength=1, columnspacing=0.8); a.grid(axis="y", visible=False); label(a, "(c)")
    a = fig.add_subplot(gs[1, 0])
    a.plot(cu["unet"]["fpr"], cu["unet"]["tpr"], color=C1, lw=2, label=dec(lang, f"U-Net (AUC {cu['unet']['auc']:.3f})"))
    a.plot(cu["dt"]["fpr"], cu["dt"]["tpr"], color=C2, lw=2, label=dec(lang, f"{T['dt']} (AUC {cu['dt']['auc']:.3f})"))
    a.plot([0, 1], [0, 1], color=SOFT, lw=0.8, ls=":"); a.set_xlabel(T["fpr"]); a.set_ylabel(T["tpr"], fontsize=7.6); a.legend(fontsize=6.6, loc="lower right"); label(a, "(d)")
    a = fig.add_subplot(gs[1, 1])
    a.plot(cu["unet"]["recall"], cu["unet"]["precision"], color=C1, lw=2, label=dec(lang, f"U-Net (AP {cu['unet']['ap']:.3f})"))
    a.plot(cu["dt"]["recall"], cu["dt"]["precision"], color=C2, lw=2, label=dec(lang, f"{T['dt']} (AP {cu['dt']['ap']:.3f})"))
    a.axhline(S["test_pos_frac"], color=SOFT, lw=0.8, ls=":"); a.set_xlabel(T["rec"]); a.set_ylabel(T["prec"]); a.legend(fontsize=6.6, loc="lower left"); label(a, "(e)")
    a = fig.add_subplot(gs[1, 2]); ar = pd.read_csv("out/seg_area.csv")
    for s, c in [("test", C1), ("med", C4)]:
        d = ar[ar.split == s]; a.scatter(d.area_true, d.area_unet.clip(lower=0.004), s=7, color=c, alpha=0.55, linewidth=0, label=T[s])
    a.plot([0.004, 60], [0.004, 60], color=SOFT, lw=0.8, ls=":"); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.004, 60); a.set_ylim(0.004, 60)
    a.set_xlabel(T["area_t"]); a.set_ylabel(T["area_p"]); a.legend(fontsize=6.4, loc="upper left", markerscale=1.8); label(a, "(f)")
    fig.savefig(f"out/fig/seg_eval_{lang}.png"); plt.close(fig)

    # ---------- örnek tahminler ----------
    ids = sorted({k.rsplit("_", 1)[0] for k in E.files})
    def iou_of(k):
        u, v, m = E[k + "_unet"] > S["unet_threshold"], E[k + "_valid"], E[k + "_mask"] > 0
        return (u & m & v).sum() / max(1, ((u | m) & v).sum())
    pick = []
    for grp in ["test", "med"]:                    # her gruptan medyan ve iyi örnek (en zayıf örnek dışarıda)
        pick += sorted([k for k in ids if k.startswith(grp)], key=iou_of)[1:]
    cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("#d9d5cc")
    fig, ax = plt.subplots(len(pick), 4, figsize=(7.0, 1.85 * len(pick)), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for r, k in enumerate(pick):
        d, v, m, u, t = E[k + "_dt"], E[k + "_valid"], E[k + "_mask"], E[k + "_unet"], E[k + "_thr"]
        h, w = d.shape; s = min(h, w, 120); sl = (slice(h // 2 - s // 2, h // 2 + s // 2), slice(w // 2 - s // 2, w // 2 + s // 2))
        dd = np.where(v, d, np.nan)[sl]; land = np.where(v[sl], np.nan, 1)
        for c, img in enumerate([dd, m[sl], t[sl], (u[sl] > S["unet_threshold"])]):
            a = ax[r, c]
            if c == 0:
                im = a.imshow(dd, cmap=cm, norm=TwoSlopeNorm(0, -3, 6), interpolation="nearest")
            else:
                a.imshow(np.where(v[sl], img, np.nan), cmap=ListedColormap(["#ffffff", ACC]), vmin=0, vmax=1, interpolation="nearest")
                a.imshow(land, cmap=ListedColormap(["#d9d5cc"]), interpolation="nearest")
                if c > 1: a.contour(m[sl], levels=[0.5], colors=INK, linewidths=0.6)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values(): sp.set_visible(True); sp.set_color(HAIR)
            if r == 0: a.set_title(T["cols"][c], fontsize=7.8, color=INK)
        i = int(k.split("_")[1]); sc = pd.read_csv("out/scenes.csv", usecols=["plant", "date"]).iloc[i]
        iou = ((u > S["unet_threshold"]) & v & (m > 0)).sum() / max(1, (((u > S["unet_threshold"]) | (m > 0)) & v).sum())
        ax[r, 0].set_ylabel(f"{sc.plant.replace('_', ' ')}\n{sc.date}\nIoU {iou:.2f}".replace(".", ",") if lang == "tr" else f"{sc.plant.replace('_', ' ')}\n{sc.date}\nIoU {iou:.2f}", fontsize=7, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015, location="right"); cb.ax.tick_params(labelsize=6.5); cb.set_label(T["cols"][0], fontsize=7.2)
    fig.savefig(f"out/fig/seg_examples_{lang}.png"); plt.close(fig)

    # ---------- regresyon ----------
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(wspace=0.72, width_ratios=[1, 1.1, 1.0]))
    a = ax[0]; ms = ["mean", "ridge", "rf", "xgb"]; vals = [R["metrics"][m]["mae_log"] for m in ms]
    a.barh(range(4), vals, color=[HAIR, C1, C1, C1], height=0.6)
    for k, v in enumerate(vals): a.text(v + 0.01, k, dec(lang, f"{v:.3f}"), va="center", fontsize=6.8, color=INK)
    a.set_yticks(range(4)); a.set_yticklabels([T["models"][m] for m in ms], fontsize=7.4); a.invert_yaxis()
    a.set_xlim(min(vals) * 0.9, max(vals) * 1.06); a.set_xlabel(T["mae"]); a.grid(axis="y", visible=False); label(a, "(a)")
    a = ax[1]; best = R["best_model"]; pl = O.groupby("plant").agg(y=("y", "median"), p=("oof_" + best, "median"), loc=("Location", "first"))
    for k, c in LOC_C.items():
        d = pl[pl["loc"] == k]; a.scatter(np.exp(d.y), np.exp(d.p), s=16, color=c, edgecolor="white", linewidth=0.5, zorder=3)
    a.plot([0.02, 8], [0.02, 8], color=SOFT, lw=0.8, ls=":"); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.02, 8); a.set_ylim(0.02, 8)
    a.set_xlabel(T["obs"], fontsize=7.4); a.set_ylabel(T["prd"], fontsize=7.4); label(a, "(b)")
    a.text(0.04, 0.95, dec(lang, f"{T['models'][best]}\nR² = {R['metrics'][best]['plant_r2']:.2f}"), transform=a.transAxes, va="top", fontsize=7, color=INK)
    a = ax[2]; sh = pd.Series(R["linear_contrib"] or R["shap_mean_abs"]).sort_values()   # son modelin katkıları (doğrusal modelde SHAP = katsayı × standart değer)
    sh.index = [(T["groups"] or GR_TR).get(k, k) for k in sh.index]
    a.barh(range(len(sh)), sh.values, color=C1, height=0.6); a.set_yticks(range(len(sh))); a.set_yticklabels(sh.index, fontsize=7)
    a.set_xlabel(T["shap"], fontsize=7.4); a.grid(axis="y", visible=False); label(a, "(c)")
    fig.savefig(f"out/fig/reg_eval_{lang}.png"); plt.close(fig)

    # ---------- ön Akkuyu tahmini ----------
    fig, a = plt.subplots(figsize=(5.0, 2.5))
    for cap, c, nm in [(1200, C1, T["u1"]), (4800, C2, T["u4"])]:
        d = A[A.capacity == cap]
        a.fill_between(d.month, d.lo, d.hi, color=c, alpha=0.13, linewidth=0)
        a.plot(d.month, d.area_km2, color=c, lw=2, marker="o", ms=4, label=nm)
    a.axhline(R["all_median_km2"], color=SOFT, lw=1.0, ls=":", label=T["allmed"])
    a.set_xticks(range(1, 13)); a.set_xticklabels(T["months"]); a.set_xlabel(T["month"]); a.set_ylabel(T["akarea"])
    a.set_ylim(0, None); a.legend(fontsize=7.2, loc="upper left", ncol=2)
    fig.savefig(f"out/fig/akkuyu_pred_{lang}.png"); plt.close(fig)
print("bitti")
