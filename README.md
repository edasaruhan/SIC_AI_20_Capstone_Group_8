# Akkuyu Isı İzi Gözlemevi · Akkuyu Thermal Plume Observatory

**SIC (Samsung Innovation Campus) AI 20 · Capstone · Ayberk Koç**

Uydudan çalışan bir "deniz termometresi". Akkuyu Nükleer Santrali'nin soğutma suyu denize sıcak su bırakacak. Bu proje o sıcak su izini (ısı izi, *thermal plume*) açık uydu verisiyle bulmayı, santral açılmadan önce büyüklüğünü tahmin etmeyi ve açıldıktan sonra deniz canlılarının yaşam alanlarıyla birlikte izlemeyi amaçlıyor.

| İş | Ne yapar | Yöntem |
|---|---|---|
| **1. Bul** | Landsat görüntüsünde santral ısı izini otomatik bulur | U-Net |
| **2. Tahmin et** | Akkuyu'nun ısı izini, 66 santralin gerçek uydu gözlemlerinden öğrenerek önceden tahmin eder | Ridge / XGBoost |
| **3. İzle** | Santral öncesi ile sonrasını karşılaştırır; kaplumbağa, deniz çayırı ve balık alanlarını üstüne koyar | Streamlit |

**SKA / SDG:** 14 (ana), 7, 13, 16

**Özgünlük:** Santral açılmadan ısı izi tahmini ÇED'lerde de yapılıyor, ama işletmecinin hidrodinamik modelleriyle. Bu projenin farkı, tahminin işletmeciden bağımsız ve gerçek uydu gözlemlerinden öğrenen bir modelden gelmesi, santral açılınca uydudan doğrulanabilmesi ve yaşam alanı verisiyle birleşmesi. Akkuyu için uyduya dayalı bir ısı izi çalışması bulunamadı.

## Klasörler

| Klasör | İçerik |
|---|---|
| `belgeler/` | Fikir önerisi (EN), Literatür / Veri / Teknoloji incelemesi (TR + EN), Proje Kaynakları (TR), Konsept Notu ve Uygulama Planı (TR + EN), Veri Hazırlama ve Model Keşfi (TR + EN). Her biri PDF + DOCX. |
| `sunum/` | 5 dakikalık sunumun PDF'i (10 slayt + ek). |
| `analiz/` | Veri çekme, harita ve grafik kodları; çekilmiş veriler; `sekiller/` altında üretilen haritalar ve grafikler. |
| `analiz/ml/` | Veri hazırlama, öznitelikler, U-Net ve alan regresyonu kodları; `out/` altında metrikler, eğitilmiş U-Net (`unet.pt`) ve şekiller. |

## Veri kaynakları (hepsi açık, hesap gerekmez)

| Veri | Kullanım | Bağlantı |
|---|---|---|
| GCNT-Plume (Wei ve ark. 2023, CC-BY) | 66 santral / 74 çıkış, eğitim etiketleri | https://zenodo.org/records/8144425 |
| Landsat 8/9 C2 L2 yüzey sıcaklığı | 30 m termal görüntü | https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2 |
| NOAA OISST v2.1 | Günlük deniz sıcaklığı, doğrulama | https://www.ncei.noaa.gov/products/optimum-interpolation-sst |
| Bio-ORACLE v3 | 2050'ler iklim senaryoları | https://bio-oracle.org/ |
| OBIS · GBIF | Bölgedeki türler | https://obis.org/ · https://www.gbif.org/ |

## Analiz kodları (`analiz/`)

Kurulum: `pip install -r requirements.txt`. Kodlar çıktılarını çalıştırıldıkları klasöre yazar; `analiz/` içinden çalıştırın.

| Dosya | Ne yapar | Çıktı |
|---|---|---|
| `maplib.py` | Ortak fonksiyonlar: Landsat sahnesi arama, termal bandı °C'ye çevirme, bulut/kara maskesi, harita çizimi | — |
| `maps.py` | Akkuyu santral öncesi sıcaklık haritası, Barakah ısı izi haritası | `akkuyu_baseline.png`, `barakah_plume.png` |
| `vandellos.py` | Vandellòs (İspanya, Akdeniz) ısı izi haritası | `vandellos_plume.png` |
| `clean.py` | Sunumdaki eksensiz koyu haritalar | `c_*.png` |
| `ts_akkuyu.py` | Akkuyu önündeki tüm Landsat sahnelerinin deniz sıcaklığı istatistikleri (2013–2025) | `akkuyu_ts.csv` (256 sahne) |
| `vand_multi.py` | Vandellòs ısı izi alanı, 200 sahne | `vandellos_multi.csv` |
| `fetch_oisst.py` | NOAA OISST günlük sıcaklık, Akkuyu önü | `oisst_akkuyu.csv` (4.731 gün) |
| `fetch_obis.py` | OBIS tür listesi, Akkuyu çevresi | `obis_checklist.json` |
| `ziplist.py` | 1,7 GB'lık GCNT-Plume zip'ini indirmeden dosya listesini okur | `gcnt_files.txt` |
| `figs.py` | İncelemedeki grafikler ve özet sayılar (`clean.py` çıktılarını da kullanır) | `f_*.png`, `stats.json` |

**Yöntem:**
- **Sıcaklık:** Landsat C2 L2 `lwir11` bandı, `°C = DN × 0.00341802 + 149.0 − 273.15`.
- **Maske:** QA bandında su olmayan (bit 7) ve bulutlu (bit 1, 3, 4) pikseller atılır; kıyıda 3 piksel tampon bırakılır.
- **ΔT:** Her piksel, aynı sahnedeki deniz piksellerinin medyanından çıkarılır.
- **Alan:** ΔT > 1 °C olan piksel sayısı × 900 m².

## Model kodları (`analiz/ml/`)

Veri: GCNT-Plume zip'ini (Zenodo, 1,7 GB) `veri/GCNT-Plume/` altına açın (git'e eklenmez). Komutlar `analiz/ml/` içinden, bu sırayla çalışır; 4 çekirdekli CPU'da toplam yaklaşık 1,5 saat (GPU gerekmez).

| Adım | Dosya | Ne yapar | Çıktı (`out/`) |
|---|---|---|---|
| 1 | `prep.py <GCNT>/` | ΔT görüntüsü ile maskeyi eşleştirir, temizler (7.211 → 7.156 sahne), 60 m'ye indirger | `scenes.csv`, `cleaning_log.csv`, `arrays.npz` (git dışı) |
| 2 | `fetch_env.py <GCNT>/location.xlsx` | Her santral ve Akkuyu için NOAA OISST aylık iklim, ETOPO1 derinlik (ERDDAP, anahtarsız) | `plant_env.csv`, `env/oisst_*.csv` |
| 3 | `eda.py` | Keşifsel veri analizi şekilleri ve özet sayılar | `eda_stats.json`, `fig/eda_*` |
| 4 | `seg.py` (`unet.py`) | Eşik kuralları + küçük U-Net; santral bazlı bölme (yaklaşık 45 dk) | `seg_metrics.json`, `seg_history.csv`, `seg_split.csv`, `unet.pt` |
| 5 | `reg.py` (`reg_feats.py`) | Isı izi alanı regresyonu: ortalama, Ridge, Random Forest, XGBoost; santral bazlı iç içe çapraz doğrulama; Akkuyu tahmini | `reg_metrics.json`, `reg_explore.csv`, `reg_oof.csv`, `akkuyu_pred.csv` |
| 6 | `figs_model.py` | Model değerlendirme şekilleri (TR + EN) | `fig/seg_*`, `fig/reg_*`, `fig/akkuyu_pred_*` |

**İlk sonuçlar** (ayrıntı: `belgeler/Akkuyu_Data_Preparation_Model_Exploration.pdf`):
- **Bölütleme (14 görülmemiş santral, 1.402 sahne):** U-Net IoU 0,610 / F1 0,758; en iyi eşik + konum kuralı IoU 0,392; sabit 1 °C eşiği 0,311. Akdeniz testinde (Vandellòs, Latina) U-Net IoU 0,623, eşik kuralı 0,209.
- **Alan tahmini (66 santral, santral bazlı GroupKFold):** en iyisi Ridge (kurulu güç + mevsim + kıyı tipi + deniz sıcaklığı + batimetri), log alanda MAE 0,990; ortalama tahminciye göre %7,4 daha az hata. Santral kimliği varyansın yalnızca %36'sını açıklıyor; kalanı rüzgâr, akıntı gibi anlık koşullara bağlı. XGBoost bu veri boyutunda santralleri ezberliyor.
- **Ön Akkuyu tahmini:** tek Landsat geçişinde beklenen ısı izi 1 ünite (1.200 MW) için 0,31–0,51 km², 4 ünite (4.800 MW) için 0,69–1,12 km²; %80 aralık yaklaşık 5 kat geniş.
- **Not:** Etiketler GCNT-Plume yazarlarının yayımladığı U-Net maskeleridir, bağımsız saha ölçümü değildir.

## Öne çıkan bulgular

- Akkuyu önünde deniz yüzeyi 28,9 °C'yi (*Posidonia oceanica* için stres sınırı) geçen gün sayısı: 2013'te 1, 2024'te 65 (OISST).
- Landsat ile OISST uyumu: r = 0,97, sapma −0,13 °C, MAE 0,66 °C (231 eşleşen sahne).
- Vandellòs'ta 1 °C'den sıcak alan: medyan 1,85 km², %90'lık dilim 5,6 km², en fazla 13,4 km².
- Bio-ORACLE 2050'ler yaz maksimumu: 31,8 °C (SSP2-4.5) / 32,3 °C (SSP5-8.5).
- OBIS'te bölgede 187 tür kaydı.
- **Sınırlılık:** GCNT-Plume'daki 2.432 tahmin görüntüsünün yalnızca 17'si (%0,7) Akdeniz'den. Etiketli (maskeli) sahnelerde bu oran %3,6 (7.211 sahnenin 256'sı, 2 santral: Vandellòs ve Latina).

## Temel kaynaklar

- Wei ve ark. 2023, *Remote Sensing of Environment* 295. https://doi.org/10.1016/j.rse.2023.113707
- Gafoor ve ark. 2025, SPIE (Barakah). https://doi.org/10.1117/12.3046095
- Marrone ve ark. 2025, *JMSE* 13(3). https://doi.org/10.3390/jmse13030475
- Marín-Guirao ve ark. 2016, *Scientific Reports*. https://doi.org/10.1038/srep28615
- Szymański 2025, SSRN ön baskı. https://doi.org/10.2139/ssrn.5108520
- Assis ve ark. 2024, Bio-ORACLE v3. https://doi.org/10.1111/geb.13813

Tam liste: `belgeler/Akkuyu_Proje_Kaynaklari.pdf`.
