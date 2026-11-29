"""OBIS tür listesi: Akkuyu çevresi (32.5–34.5 D, 35.5–36.8 K). Çıktı: obis_checklist.json"""
import json, urllib.request
G = "POLYGON((32.5%2035.5,34.5%2035.5,34.5%2036.8,32.5%2036.8,32.5%2035.5))"
d = json.load(urllib.request.urlopen(f"https://api.obis.org/v3/checklist?geometry={G}&size=1000", timeout=120))
json.dump(d, open("obis_checklist.json", "w"), ensure_ascii=False)
print(d.get("total"), "takson ->", "obis_checklist.json")
