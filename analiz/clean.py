"""Axis-free, dark-background thermal renders for the redesigned deck."""
from maplib import *
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt

LAND = "#10161d"

def render(arr, bbox, fname, vmin, vmax, w_px, h_px, plant=None):
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(LAND)
    ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax,
              extent=[bbox[0], bbox[2], bbox[1], bbox[3]], aspect="auto", interpolation="bilinear")
    if plant:
        ax.plot(*plant, marker="o", ms=10, mfc="none", mec="#5fb4c9", mew=2.5)
        ax.plot(*plant, marker="o", ms=3, mfc="#5fb4c9", mec="none")
    ax.set_xlim(bbox[0], bbox[2]); ax.set_ylim(bbox[1], bbox[3]); ax.axis("off")
    fig.savefig(fname, facecolor=LAND); plt.close(fig)

def by_id(lon, lat, scene_id, dt):
    for f in search(lon, lat, dt, cc=10):
        if f["id"] == scene_id:
            return f
    raise SystemExit("scene not found " + scene_id)

# Akkuyu, absolute SST (cover and demo)
akp = (33.541, 36.144)
it = by_id(akp[0], akp[1], "LC08_L2SP_176035_20250921_02_T1", "2025-09-20/2025-09-22")
ak_cover = (33.40, 36.02, 33.68, 36.205)
st = read(it, ak_cover)
render(st, ak_cover, "c_akkuyu_cover.png", 26.7, 27.9, 1100, 1080, plant=akp)
ak_wide = (33.40, 36.05, 33.70, 36.20)
st2 = read(it, ak_wide)
render(st2, ak_wide, "c_akkuyu_wide.png", 26.7, 27.9, 1600, 800, plant=akp)
print("akkuyu ok", np.nanmedian(st2))

# Barakah ΔT
bkp = (52.255, 23.965); bk = (52.17, 23.93, 52.37, 24.05)
it = by_id(bkp[0], bkp[1], "LC09_L2SP_162043_20250810_02_T1", "2025-08-09/2025-08-11")
st = read(it, bk); d = st - np.nanmedian(st)
render(d, bk, "c_barakah.png", -1, 4, 800, 480, plant=bkp)
print("barakah ok")

# Vandellòs ΔT
vp = (0.866, 40.951); vb = (0.835, 40.928, 0.965, 40.995)
it = by_id(vp[0], vp[1], "LC09_L2SP_198032_20250331_02_T1", "2025-03-30/2025-04-01")
st = read(it, vb); d = st - np.nanmedian(st)
render(d, vb, "c_vandellos.png", -1, 4, 800, 480, plant=vp)
print("vandellos ok")
