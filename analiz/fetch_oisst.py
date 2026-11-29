"""NOAA OISST v2.1 günlük deniz yüzeyi sıcaklığı, Akkuyu önü (36.125 K, 33.625 D), ERDDAP üzerinden.
Çıktı: oisst_akkuyu.csv (date, sst). İstekler zaman aşımına düşmesin diye 4 yıllık parçalar halinde."""
import csv, io, sys, urllib.request

BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.csv"
LAT, LON = 36.125, 33.625
START, END = int(sys.argv[1]) if len(sys.argv) > 1 else 2013, int(sys.argv[2]) if len(sys.argv) > 2 else 2025

rows = []
for y in range(START, END + 1, 4):
    a, b = f"{y}-01-01", f"{min(y + 3, END)}-12-31"
    q = f"?sst%5B({a}T12:00:00Z):({b}T12:00:00Z)%5D%5B(0.0)%5D%5B({LAT})%5D%5B({LON})%5D"
    txt = urllib.request.urlopen(BASE + q, timeout=300).read().decode()
    r = list(csv.reader(io.StringIO(txt)))[2:]          # ilk iki satır başlık ve birim
    rows += [(t[0][:10], t[-1]) for t in r if t[-1] not in ("", "NaN")]
    print(a, b, len(r), "gün")

with open("oisst_akkuyu.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["date", "sst"]); w.writerows(rows)
print("toplam", len(rows), "gün -> oisst_akkuyu.csv")
