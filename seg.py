"""BUL: ısı izi bölütleme. Eşik tabanlı baseline'lar + küçük U-Net (CPU).

Bölme santral bazındadır: aynı santralin sahneleri hem eğitimde hem testte olamaz.
Akdeniz santralleri (Vandellòs, Latina) ayrı bir Akdeniz testi olarak tamamen dışarıda tutulur.
Kullanım:  cd analiz/ml && python3 seg.py      (girdi: out/scenes.csv, out/arrays.npz)
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from unet import UNet

torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_num_threads(4)
OUT = "out/"
import os
CROP, EPOCHS, BATCH, PX_KM = 128, int(os.environ.get("EPOCHS", 14)), 16, 0.06
SMOKE = os.environ.get("SMOKE") == "1"

# ---------- 1. veri ----------
df = pd.read_csv(OUT + "scenes.csv")
Z = np.load(OUT + "arrays.npz", allow_pickle=True)
DT, MK = Z["dt"], Z["mask"]
assert len(DT) == len(df)

MED = ["Vandellos", "Latina"]
# Bölme santral (saha) bazında: Bruce_1 ve Bruce_2 gibi aynı santralin farklı deşarj noktaları aynı kümede kalır
df["site"] = df.plant.str.replace(r"_\d$", "", regex=True)
plants = sorted(set(df.site) - set(MED))
rng.shuffle(plants)
n_scene = df.groupby("site").size()
test_p, val_p, acc = [], [], 0
for p in plants:                                   # sahnelerin ~%20'si test, ~%10'u doğrulama olacak şekilde santral seç
    if acc < 0.20 * n_scene[plants].sum():
        test_p.append(p); acc += n_scene[p]
    elif acc < 0.30 * n_scene[plants].sum():
        val_p.append(p); acc += n_scene[p]
train_p = [p for p in plants if p not in test_p + val_p]
split = np.where(df.site.isin(MED), "med", np.where(df.site.isin(test_p), "test", np.where(df.site.isin(val_p), "val", "train")))
df["split"] = split
print({s: int((split == s).sum()) for s in ["train", "val", "test", "med"]})
print("test santralleri:", sorted(test_p)); print("doğrulama santralleri:", sorted(val_p))


def features(dt):
    """Ham ΔT (NaN = kara/bulut) -> 3 kanallı girdi: ölçeklenmiş ΔT, geçerlilik maskesi, merkeze uzaklık."""
    dt = dt.astype(np.float32)
    valid = np.isfinite(dt)
    x0 = np.clip(np.nan_to_num(dt, nan=0.0), -5, 10) / 5.0            # -5..10 °C  ->  -1..2
    h, w = dt.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) * PX_KM / 5.0   # santrale uzaklık, 5 km = 1
    return np.stack([x0, valid.astype(np.float32), dist.astype(np.float32)]), valid


def pad_to(x, m, v, H, W):
    """Görüntüyü ortalayarak en az H×W olacak şekilde sıfırla doldur (dolgu pikselleri geçersiz sayılır)."""
    h, w = m.shape
    ph, pw = max(0, H - h), max(0, W - w)
    t, l = ph // 2, pw // 2
    x = np.pad(x, ((0, 0), (t, ph - t), (l, pw - l)))
    if ph or pw:  # dolgu bölgesinde uzaklık kanalını da doğru değerle doldur
        hh, ww = m.shape[0] + ph, m.shape[1] + pw
        yy, xx = np.mgrid[0:hh, 0:ww]
        x[2] = np.hypot(yy - (hh - 1) / 2, xx - (ww - 1) / 2) * PX_KM / 5.0
    return x, np.pad(m, ((t, ph - t), (l, pw - l))), np.pad(v, ((t, ph - t), (l, pw - l)))


S = []
for i in range(len(df)):
    x, v = features(DT[i])
    m = MK[i].astype(np.float32)
    S.append((x, m, v))
tr = np.where(split == "train")[0]
pos = sum(S[i][1][S[i][2]].sum() for i in tr); tot = sum(S[i][2].sum() for i in tr)
PW = float(min(10.0, np.sqrt((tot - pos) / pos)))
print(f"eğitimde ısı izi piksel oranı: %{100 * pos / tot:.2f}  -> pos_weight={PW:.2f}")


def crop(i):
    """Santrale yakın rastgele 128×128 kesit + rastgele çevirme/döndürme."""
    x, m, v = pad_to(*S[i], CROP, CROP)
    h, w = m.shape
    cy = int(np.clip(h // 2 + rng.integers(-24, 25) - CROP // 2, 0, h - CROP))
    cx = int(np.clip(w // 2 + rng.integers(-24, 25) - CROP // 2, 0, w - CROP))
    x, m, v = x[:, cy:cy + CROP, cx:cx + CROP], m[cy:cy + CROP, cx:cx + CROP], v[cy:cy + CROP, cx:cx + CROP]
    k = int(rng.integers(4)); x, m, v = np.rot90(x, k, (1, 2)), np.rot90(m, k), np.rot90(v, k)
    if rng.random() < 0.5: x, m, v = x[:, :, ::-1], m[:, ::-1], v[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(m), np.ascontiguousarray(v)


def loss_fn(logit, y, v):
    """Geçerli piksellerde ağırlıklı BCE + yumuşak Dice (sınıf dengesizliğine karşı)."""
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(PW), reduction="none")
    bce = (bce * v).sum() / v.sum().clamp(min=1)
    p = torch.sigmoid(logit) * v
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * v).sum() + 1)
    return bce + dice


@torch.inference_mode()
def predict(model, i):
    """Tam görüntüde tahmin (tam evrişimli ağ; boyut 8'in katına tamamlanır)."""
    x, m, v = S[i]
    h, w = m.shape
    H, W = -(-h // 8) * 8, -(-w // 8) * 8
    xp, _, _ = pad_to(x, m, v, H, W)
    t, l = (H - h) // 2, (W - w) // 2
    p = torch.sigmoid(model(torch.from_numpy(xp)[None]))[0, 0].numpy()
    return p[t:t + h, l:l + w]


def pooled(pred_fn, idx):
    tp = fp = fn = tn = 0; ious = []
    for i in idx:
        _, m, v = S[i]
        p = pred_fn(i) & v; y = (m > 0) & v
        a, b, c = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
        tp += a; fp += b; fn += c; tn += (v & ~p & ~y).sum()
        ious.append(a / max(1, a + b + c))
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return dict(iou=tp / max(1, tp + fp + fn), f1=2 * P * R / max(1e-9, P + R), precision=P, recall=R,
                scene_iou=float(np.mean(ious)), cm=[[int(tn), int(fp)], [int(fn), int(tp)]], n=len(idx))


def near_center(b, r_km=1.0):
    """Konum kısıtı: yalnız santrale r_km yakınlıktaki bileşenlere bağlı pikseller."""
    lab, n = ndimage.label(b)
    if n == 0: return b
    h, w = b.shape; yy, xx = np.mgrid[0:h, 0:w]
    disk = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) * PX_KM <= r_km
    keep = np.unique(lab[disk & b]); keep = keep[keep > 0]
    return np.isin(lab, keep)


if __name__ == "__main__":
    va, te, me = (np.where(split == s)[0] for s in ["val", "test", "med"])
    if SMOKE:
        tr, va, te, me = tr[:200], va[:40], te[:40], me[:30]; OUT = "out/smoke_"
    res = {"split": {s: int((split == s).sum()) for s in ["train", "val", "test", "med"]},
           "plants": {"test": sorted(test_p), "val": sorted(val_p), "train": sorted(train_p), "med": MED}, "pos_weight": PW,
           "pos_frac_train": float(pos / tot)}

    # ---------- 2. eşik baseline'ları ----------
    dtv = lambda i: S[i][0][0] * 5.0          # ölçeklenmiş kanaldan ΔT'ye geri dön
    grid = np.arange(0.25, 3.01, 0.25)
    sub = rng.choice(tr, min(600, len(tr)), replace=False)
    f1s = [pooled(lambda i, t=t: dtv(i) > t, sub)["f1"] for t in grid]
    T_BEST = float(grid[int(np.argmax(f1s))])
    res["threshold_grid"] = {"grid": grid.tolist(), "f1_train": [float(f) for f in f1s], "best": T_BEST}
    print("eğitim kümesinde en iyi eşik:", T_BEST)
    base = {"thr1": lambda i: dtv(i) > 1.0, "thr_best": lambda i: dtv(i) > T_BEST,
            "thr_best_loc": lambda i: near_center(dtv(i) > T_BEST)}

    # ---------- 3. U-Net eğitimi ----------
    model = UNet(c=16); opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    hist, best = [], -1
    for ep in range(EPOCHS):
        model.train(); t0 = time.time(); order = rng.permutation(tr); L = []
        for b in range(0, len(order), BATCH):
            xs, ms, vs = zip(*[crop(i) for i in order[b:b + BATCH]])
            x = torch.from_numpy(np.stack(xs)); y = torch.from_numpy(np.stack(ms))[:, None]; v = torch.from_numpy(np.stack(vs).astype(np.float32))[:, None]
            l = loss_fn(model(x), y, v); opt.zero_grad(); l.backward(); opt.step(); L.append(l.item())
        sched.step(); model.eval()
        vl, tp, fp, fn = [], 0, 0, 0
        with torch.inference_mode():                       # doğrulama: tek geçişte kayıp ve F1 (her 2. doğrulama sahnesi)
            for i in va[::2]:
                x, m, v = S[i]; h, w = m.shape; H, W = -(-h // 8) * 8, -(-w // 8) * 8
                x, m, v = pad_to(x, m, v, H, W)
                lg = model(torch.from_numpy(x)[None])
                vl.append(loss_fn(lg, torch.from_numpy(m)[None, None], torch.from_numpy(v.astype(np.float32))[None, None]).item())
                p = (lg[0, 0].numpy() > 0) & v; y = (m > 0) & v
                tp += (p & y).sum(); fp += (p & ~y).sum(); fn += (~p & y).sum()
        mv = dict(iou=tp / (tp + fp + fn), f1=2 * tp / (2 * tp + fp + fn))
        hist.append(dict(epoch=ep + 1, train_loss=float(np.mean(L)), val_loss=float(np.mean(vl)), val_iou=mv["iou"], val_f1=mv["f1"], sec=time.time() - t0))
        print(hist[-1], flush=True)
        if mv["f1"] > best:
            best = mv["f1"]; torch.save(model.state_dict(), OUT + "unet.pt")
    pd.DataFrame(hist).to_csv(OUT + "seg_history.csv", index=False)
    model.load_state_dict(torch.load(OUT + "unet.pt")); model.eval()
    P = {i: predict(model, i) for i in np.concatenate([va, te, me])}

    # olasılık eşiği doğrulama kümesinde seçilir
    tg = np.arange(0.3, 0.91, 0.05)
    vf = [pooled(lambda i, t=t: P[i] > t, va)["f1"] for t in tg]
    T_U = float(tg[int(np.argmax(vf))]); res["unet_threshold"] = T_U
    models = dict(base, unet=lambda i: P[i] > T_U)

    # ---------- 4. değerlendirme ----------
    for name, fn in models.items():
        for s, idx in [("val", va), ("test", te), ("med", me)]:
            res.setdefault("metrics", {}).setdefault(name, {})[s] = pooled(fn, idx)
        for sub_name in ["normal", "hard"]:
            res["metrics"][name]["test_" + sub_name] = pooled(fn, te[df.subset.values[te] == sub_name])
        print(name, {k: round(v["iou"], 3) for k, v in res["metrics"][name].items()})

    # ROC ve PR eğrileri (test pikselleri, örneklem)
    ys, su, sd = [], [], []
    for i in te:
        _, m, v = S[i]; ys.append(m[v]); su.append(P[i][v]); sd.append(dtv(i)[v])
    ys, su, sd = np.concatenate(ys), np.concatenate(su), np.concatenate(sd)
    k = rng.choice(len(ys), min(len(ys), 2_000_000), replace=False)
    curves = {}
    for nm, sc in [("unet", su[k]), ("dt", sd[k])]:
        fpr, tpr, _ = roc_curve(ys[k], sc); pr, rc, _ = precision_recall_curve(ys[k], sc)
        j = np.linspace(0, len(fpr) - 1, 400).astype(int); jj = np.linspace(0, len(pr) - 1, 400).astype(int)
        curves[nm] = dict(fpr=fpr[j].tolist(), tpr=tpr[j].tolist(), precision=pr[jj].tolist(), recall=rc[jj].tolist(),
                          auc=float(roc_auc_score(ys[k], sc)), ap=float(average_precision_score(ys[k], sc)))
    res["curves"] = curves; res["test_pixels"] = int(len(ys)); res["test_pos_frac"] = float(ys.mean())

    # Isı izi alanı: etiket vs U-Net (test + Akdeniz)
    rows = []
    for i in np.concatenate([te, me]):
        _, m, v = S[i]; a = PX_KM ** 2
        rows.append(dict(key=int(i), plant=df.plant[i], split=split[i], area_true=float(((m > 0) & v).sum() * a),
                         area_unet=float(((P[i] > T_U) & v).sum() * a), area_thr=float(((dtv(i) > T_BEST) & v).sum() * a)))
    pd.DataFrame(rows).to_csv(OUT + "seg_area.csv", index=False)

    # örnek tahminler (şekil için)
    ex = {}
    for nm, idx in [("test", te), ("med", me)]:
        sc = [(pooled(lambda i: P[i] > T_U, [i])["iou"], i) for i in idx if S[i][1].sum() > 40]
        sc.sort(); pick = [sc[int(q * (len(sc) - 1))][1] for q in (0.25, 0.5, 0.9)]
        for i in pick:
            ex[f"{nm}_{i}_dt"] = dtv(i).astype(np.float32); ex[f"{nm}_{i}_valid"] = S[i][2]; ex[f"{nm}_{i}_mask"] = S[i][1]
            ex[f"{nm}_{i}_unet"] = P[i].astype(np.float32); ex[f"{nm}_{i}_thr"] = base["thr_best_loc"](i)
    np.savez_compressed(OUT + "seg_examples.npz", **ex)
    df[["key", "plant", "site", "split"]].to_csv(OUT + "seg_split.csv", index=False)
    json.dump(res, open(OUT + "seg_metrics.json", "w"), indent=1, default=float)
    print("bitti")
