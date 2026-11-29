from maplib import *
vb = (0.835, 40.928, 0.965, 40.995); vp = (0.866, 40.951)
cands = search(vp[0], vp[1], "2022-05-01/2025-10-31", cc=3)
print("aday sahne:", len(cands))
best = None
for it in cands[:20]:
    try: st = read(it, vb)
    except Exception as e: continue
    if np.isfinite(st).mean() < 0.25: continue
    dlt = st - np.nanmedian(st); score = np.nanpercentile(dlt, 99.7)
    if best is None or score > best[0]: best = (score, it, dlt)
score, it, dlt = best; d = it["properties"]["datetime"][:10]
print("Vandellos", it["id"], d, "p99.7 ΔT", round(score,2), "max", round(np.nanmax(dlt),2), "ΔT>1°C km2", round((dlt>1).sum()*0.0009,2))
plot(dlt, vb, vp, "", "", "vandellos_plume.png", -1, max(3, np.nanpercentile(dlt,99.8)), "ΔT (°C)")
