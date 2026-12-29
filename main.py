
# L12M90 – Model V26 güncel (regresyon, politika faizi ayarlı) · Kodlar
# Çalıştırmadan önce: df_raw.xlsx, defterle aynı klasörde olmalı.
# Hücre hücre çalıştırmak için: "Kod 1"den "Kod 38"e kadar her "Kod" başlığının altındaki bölümü sırayla ayrı bir hücreye yapıştırın.
# Tek seferde çalıştırmak için: belgenin tamamını seçip tek hücreye yapıştırın. Başlıklar # ile başladığı için kod sayılmaz.
# Değiştirilecek ayarlar yalnız Kod 2, 3 ve 4'tedir (Bölüm 2.1, 2.2 ve 2.3). Çalışması yaklaşık 5 dakika sürer.
# Politika faizi: Kod 2'deki "MAKRO" ayarı True ise faiz değişimi iki modele de eklenir, False ise V25 güncel ile aynı modeller çıkar.
# Gerekli paketler: pandas (1.4 ve üstü), openpyxl, numpy, scipy, scikit-learn, statsmodels, matplotlib, threadpoolctl, jinja2
# 1 - Kütüphaneler
# Kod 1 / 38
# 1 - KÜTÜPHANELER
import io  # slayt resimleri bellekte tutulur
import warnings  # istatistik testlerinin bilgi uyarılarını susturur
from collections import Counter, namedtuple  # sayaç; model tanımı
from itertools import combinations  # aday girdi grupları; işaret denemeleri
 
import numpy as np  # dizi hesapları
import pandas as pd  # tablo işlemleri
import matplotlib.pyplot as plt  # grafikler
import matplotlib.dates as mdates  # tarih ekseni
import statsmodels.api as sm  # HAC standart hatası (istatistik testleri)
from IPython.display import Image, Markdown, display  # tablo, yazı ve slayt gösterir
from matplotlib import font_manager, patheffects  # slaytların yazı tipi ve yazı çerçevesi
from matplotlib.backends.backend_pdf import PdfPages  # slaytları PDF'e kaydeder
from matplotlib.lines import Line2D  # lejant çizgisi
from matplotlib.patches import Patch  # lejant kutusu
from matplotlib.text import Text  # slayt yazıları
from matplotlib.ticker import FuncFormatter, MultipleLocator  # eksen sayı biçimi ve aralığı
from pandas.io.formats.style import Styler  # tablo renklendirme
from scipy import stats  # istatistik testleri
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge  # çözücünün sağlaması
from statsmodels.stats.diagnostic import acorr_ljungbox  # hatalar birbirini izliyor mu?
from threadpoolctl import threadpool_limits
 
threadpool_limits(1)  # matrisler küçük; tek iş parçacığı daha hızlı
pd.set_option("display.max_columns", 60, "display.width", 250)  # geniş tablolar kesilmeden görünsün
if tuple(int(x) for x in pd.__version__.split(".")[:2]) < (1, 4):
   raise ImportError(f"pandas 1.4 ya da üstü gerekir; kurulu sürüm {pd.__version__}.")
if not hasattr(Styler, "map"):  # tablo renklendirmenin adı pandas 2.1'den önce applymap idi
   Styler.map = Styler.applymap
# 2 - Ayarlar
# 2.1 Ayarlar
# Kod 2 / 38
# 2.1 AYARLAR
CONFIG = {
   # --- Veri ---
   "VERI_DOSYASI": "df_raw.xlsx",   # Dataiku dışında okunan dosya
   "BILGI_AYI": "2026-12",          # içinde bulunulan ay; bu ay ve sonrası bilinmiyor sayılır. Yeni ayda bir ilerletin
 
   # --- Makro değişken ---
   "MAKRO": True,                   # True → politika faizi değişimi (ΔFaiz) iki modele de eklenir; False → makrosuz model
   "FAIZ_PENCERE": (9, 12),         # ΔFaiz = modelin ayındaki faiz − 9 ve 12 ay önceki faizlerin ortalaması (puan)
   "FAIZ_PENCERE_DENEME": ((6,), (9,), (12,), (6, 12)),  # duyarlılıkta denenen öteki pencereler (Bölüm 14)
 
   # --- Eğitim, validasyon ve OOT ---
   "BASLANGIC": 202306,             # eğitimin başladığı kohort (yyyyaa)
   "MIN_TRAIN": 7,                  # her fold'da en az bu kadar sonucu belli kohortla eğitim
   "MIN_TRAIN_ALT": 4,              # validasyona yeterli kohort kalmazsa MIN_TRAIN en çok buraya kadar kısalır
   "VAL_AY": None,                  # validasyondaki kohort sayısı; None → eğitimden OOT'ye kadar olanların hepsi
   "FOLD_AY": 3,                    # bir validasyon fold'unda tahmin edilen ay sayısı
   "MIN_FOLD": 3,                   # validasyonda en az fold sayısı; az kalırsa FOLD_AY kendiliğinden kısalır
   "OOT_AY": 6,                     # OOT: sonucu belli son 6 kohort, seçimde kullanılmaz
 
   # --- Regresyon modelleri ve aday havuzu ---
   "MODEL_AYLARI": (2, 4),          # iki modelin kullanabileceği en geç öncül ayı (2 ile 6 arası, küçükten büyüğe)
   # Girdi sınırları MODEL_AYLARI sırasıyla: (2 aylık, 4 aylık model). Tek sayı ikisine de uygulanır. ΔFaiz sayılmaz
   "MIN_GIRDI": (2, 2),             # en az farklı girdi sayısı (katsayısı sıfır olan girdi sayılmaz)
   "MAX_GIRDI": (3, 3),             # en çok girdi sayısı (None → sınırsız, çok yavaş); en az biri öncül, en çok biri metrik
   "ORTALAMA_3AY": True,            # başvuru metriklerinin 3 aylık ortalamaları da (KKB3, MM3, PD3, LIMIT3) aday olsun mu?
   "HARIC_GIRDILER": (),            # havuzdan çıkarılacak girdiler; örnek: ("75_4", "KKB", "KKB3")
   "AILELER": ("Doğrusal", "Ridge", "Lasso", "ElasticNet"),  # denenecek regresyon aileleri
   "CEZALAR": (0.03, 0.1, 0.3, 1.0),  # katsayıları küçülten ceza seçenekleri (doğrusal regresyonda ceza yoktur)
   "LOG_DONUSUM": False,            # False → 90_12 = sabit + katsayı₁ × girdi₁ + …; True → sabit × girdi₁^üs₁ × …
 
   # --- Karar skoru (düşük iyi); ağırlıkların toplamı 1 ---
   "AGIRLIK": {
       "WMAPE": 0.40,               # validasyon hatası
       "TREND_KAYBI": 0.30,         # yön ve değişim ne kadar kaçırıldı
       "EN_KOTU": 0.15,             # validasyonun kötü yarısındaki hata
       "MUTLAK_SAPMA": 0.10,        # ortalama yüksek ya da düşük tahmin
       "OYNAKLIK_FARKI": 0.05,      # gerçekten fazla ya da az oynama
   },
   "KOMSU_PAYI": 0.5,               # skorun yarısı komşu düzenlerden (başlangıç ±1 ay, fold ±1 ay); 0 → komşusuz
   "YAKINLIK": 0.5,                 # en iyi skora bu kadar yakın adaylardan en sadesi seçilir
 
   # --- Karar kuralları: aday bunları validasyonda sağlamalı (None → kural kapalı) ---
   "KURALLAR": {
       "TEK_GIRDI_PAYI_MAX": 80.0,  # en etkili girdinin payı en çok %80; tek girdiye bağımlılık olmasın
       "ASIRI_UYUM_MAX": 2.0,       # fold hatası, eğitim hatasının en çok 2 katı
       "ARALIK_KATI_MAX": 2.0,      # hiçbir tahmin, eğitimde görülen en yüksek değerin 2 katını aşmaz
       "NAIFTEN_IYI": True,         # geçmiş ortalamasını tekrarlamaktan iyi (None → aranmaz)
       "YON_MIN": 60.0,             # aylık yön isabeti en az %60
       "KOR_MIN": 50.0,             # aylık değişim korelasyonu en az 0,50 (yüzde olarak)
       "KOTU_YARI_MAX": 15.0,       # validasyonun kötü yarısında hata en çok %15
       "SINIR_ICI_MIN": 80.0,       # kohortların en az %80'i kabul sınırının içinde
       "IYILESME_MIN": 5.0,         # hata, güncel modelinkinden en az %5 düşük (OOT kontrolünde de aranır)
   },
   "KABUL_SINIRI": 15.0,            # bir kohortta kabul edilen en büyük fark: ±%15
   "OOT_KONTROLU": True,            # seçilen model OOT'de bir kez sınansın mı?
 
   # --- Modeli sabitleme (aylık kullanım) ---
   "DONDUR": False,                 # False → model ayarlara göre yeniden seçilir. True → DONUK'taki model kullanılır
   "DONUK": {                       # 28.12.2026'da seçilenler: MAKRO → model ayı → (girdiler, aile, ceza)
       True: {2: (["30_2", "PD", "ΔFaiz_2"], "Ridge", 0.3), 4: (["30_3", "45_3", "45_4", "ΔFaiz_4"], "Ridge", 1.0)},
       False: {2: (["30_2", "PD3"], "Ridge", 0.03), 4: (["20_2", "60_4", "PD"], "Doğrusal", 0.0)},
   },
   "CANLI_BASLANGIC": 202512,       # hiçbir seçime girmemiş ilk kohort; canlı sınav buradan başlar
 
   # --- Testler ve puan ---
   "GECME_NOTU": 80,                # puan kartında geçme notu (100 üzerinden)
   "TOHUM": 25,                     # rastgele sayı tohumu; aynı sayı aynı sonucu verir
   "TEKRAR": 200,                   # hedef karıştırma ve kararlılık testlerinin tekrar sayısı
   "SAHTE_ARAMA": 100,              # sahte girdilerle baştan yapılan arama sayısı
   "BLOK_AY": 2,                    # yardımcı testlerdeki blok çapraz doğrulamanın blok uzunluğu
   "BLOK_MIN_TRAIN": 6,             # yardımcı testlerde en az eğitim kohortu
   "DUZEN_DENEME": {                # seçilen model bu düzenlerin bütün birleşimlerinde sınanır (Bölüm 14)
       "BASLANGIC": (202301, 202302, 202303, 202304, 202305, 202306, 202307),
       "FOLD_AY": (2, 3, 4, 5),
       "OOT_AY": (4, 5, 6, 7, 8, 9, 10, 11, 12),
   },
   "MIN_TREND_KOHORT": 8,           # bundan az kohortta trend ölçülmez; validasyon da en az bu kadar olmalı
   "YON_TOLERANSI": 0.0005,         # 0,05 puandan küçük aylık değişim "yatay" sayılır
 
   # --- Mail özeti ve sunum ---
   "KIYAS_BASLANGIC": 202302,       # mail özetinde eğitim bu aydan başlasaydı OOT hatası kaç olurdu? (None → kapalı)
   "SUNUM_PDF": "L12M90_sunum_faizli.pdf",  # slaytların kaydedileceği dosya (None → kaydedilmez)
}
# 2.2 Elle güncellenen tablolar
# Kod 3 / 38
# 2.2 ELLE GÜNCELLENEN TABLOLAR
GUNCEL_MODEL = {  # bugün kullanılan modelin tahminleri (%): yıl → ocaktan başlayarak aylar
   2023: [1.54, 1.86, 1.95, 1.71, 1.83, 1.87, 2.25, 2.23, 2.06, 2.08, 2.08, 2.03],
   2024: [1.9, 1.8, 1.8, 1.58, 2.13, 2.35, 2.48, 2.3, 2.01, 2.26, 2.24, 1.78],
   2025: [1.59, 1.54, 1.76, 1.91, 1.76, 1.78, 1.93, 2.09, 2.05, 2.13, 1.87, 1.81],
   2026: [1.83, 1.65, 1.69, 1.77, 1.92, 2.09, 2.84],
}
FAIZ_KARAR = {  # TCMB 1 hafta vadeli repo faizi: karar ayı → yeni oran (%)
   "2020-01": 11.25, "2020-02": 10.75, "2020-03": 9.75, "2020-04": 8.75, "2020-05": 8.25, "2020-09": 10.25,
   "2020-11": 15, "2020-12": 17, "2021-03": 19, "2021-09": 18, "2021-10": 16, "2021-11": 15, "2021-12": 14,
   "2022-08": 13, "2022-09": 12, "2022-10": 10.5, "2022-11": 9, "2023-02": 8.5, "2023-06": 15, "2023-07": 17.5,
   "2023-08": 25, "2023-09": 30, "2023-10": 35, "2023-11": 40, "2023-12": 42.5, "2024-01": 45, "2024-03": 50,
   "2024-12": 47.5, "2025-01": 45, "2025-03": 42.5, "2025-04": 46, "2025-07": 43, "2025-09": 40.5,
   "2025-10": 39.5, "2025-12": 38, "2026-01": 37, "2026-10": 36,
}
# 2.3 Puan kartı
# Kod 4 / 38
# 2.3 PUAN KARTI: (grup, ölçü, ağırlık, tam puan sınırı, sıfır puan sınırı, tür)
PUAN_KARTI = [
   ("Hata", "Validasyon WMAPE", 8, 10, 20, "doğrusal"),
   ("Hata", "OOT WMAPE", 8, 10, 20, "doğrusal"),
   ("Hata", "Validasyonun kötü yarısının WMAPE'si", 4, 15, 25, "doğrusal"),
   ("Hata", "Kabul sınırı içinde kalan kohort (%)", 6, 80, 50, "doğrusal"),
   ("Hata", "Blok CV WMAPE", 4, 10, 20, "doğrusal"),
   ("Trend", "Dönüş noktası isabeti (%)", 6, 75, 50, "doğrusal"),
   ("Trend", "1 aylık yön isabeti (%)", 4, 75, 50, "doğrusal"),
   ("Trend", "3 aylık yön isabeti (%)", 4, 75, 50, "doğrusal"),
   ("Trend", "1 aylık değişim korelasyonu", 3, 80, 30, "doğrusal"),
   ("Trend", "3 aylık değişim korelasyonu", 3, 80, 30, "doğrusal"),
   ("Trend", "Aylık değişim hatası (D1W)", 3, 45, 90, "doğrusal"),
   ("Trend", "Oynaklık farkı", 2, 15, 50, "doğrusal"),
   ("Güncel modele karşı", "Validasyonda iyileşme (%)", 5, 10, -10, "doğrusal"),
   ("Güncel modele karşı", "OOT'de iyileşme (%)", 5, 10, -10, "doğrusal"),
   ("Güncel modele karşı", "Diebold-Mariano p", 5, 0.10, 0.50, "doğrusal"),
   ("İstatistik", "Pesaran-Timmermann p", 4, 0.05, 0.10, "basamak"),
   ("İstatistik", "Beceri: bilinen kohort ortalamasına karşı", 4, 0.50, 0, "doğrusal"),
   ("İstatistik", "Ortalama sapma p", 3, 0.05, 0.01, "basamak"),
   ("İstatistik", "Mincer-Zarnowitz p", 4, 0.05, 0.01, "basamak"),
   ("Sağlamlık", "Hedef karıştırma p", 3, 0.05, 0.10, "basamak"),
   ("Sağlamlık", "Sahte girdilerle arama p", 4, 0.05, 0.10, "basamak"),
   ("Sağlamlık", "Seçim kararlılığı (%)", 3, 50, 20, "doğrusal"),
   ("Sağlamlık", "Duyarlılık: en büyük artış (puan)", 3, 2, 8, "doğrusal"),
   ("Sağlamlık", "OOT − validasyon farkı (puan)", 2, 2, 10, "doğrusal"),
]
# 2.4 Sabitler ve küçük yardımcılar
# Kod 5 / 38
# 2.4 SABİTLER VE YARDIMCILAR
KURAL = CONFIG["KURALLAR"]
 
# Öncül kodu: "20_2" = ilk 2 ayda 20+ gün gecikmeye düşen tutarın oranı
TUM_ONCULLER = ["20_2", "30_2", "45_2", "20_3", "30_3", "45_3", "60_3", "20_4", "30_4", "45_4", "60_4", "75_4",
               "30_5", "45_5", "60_5", "30_6", "45_6", "60_6"]
HEDEF_KODU = "90_12"  # hedef: 12. ayda 90+ gün gecikme
LIMIT_USD = "TOPLAM_ONAYLANAN_LIMIT_USD"
# Başvuru anında bilinen metrikler; sonunda "3" olan, 3 aylık ortalamasıdır
METRIK_KOLON = {"KKB": "KKB_SKOR_O0120", "MM": "MM_SKOR", "PD": "KALIBRE_PD_AGIRLIKLI", "LIMIT": "ORTALAMA_LIMIT"}
TUM_METRIKLER = {**METRIK_KOLON, **{f"{k}3": f"{v}_ORT3" for k, v in METRIK_KOLON.items()}}
# Beklenen katsayı yönü: öncül ve PD artınca 90_12 artar, KKB skoru artınca düşer; MM ve limitte yön aranmaz
BEKLENEN_YON = {**{k: 1 for k in TUM_ONCULLER}, "KKB": -1, "KKB3": -1, "PD": 1, "PD3": 1}
# Regresyon aileleri: cezanın L1 (katsayıyı sıfırlayabilen) kısmının payı; kalanı L2 (katsayıyı küçülten)
L1_PAYI = {"Doğrusal": 0.0, "Ridge": 0.0, "Lasso": 1.0, "ElasticNet": 0.5}
 
 
def sart(kosul, mesaj):
   """Koşul sağlanmıyorsa defteri açık bir mesajla durdurur."""
   if not kosul:
       raise ValueError(mesaj)
 
 
def oncul_ay(kod):
   """Öncül kodundan bilindiği ay: '20_2' → 2."""
   return int(kod.split("_")[1])
 
 
def model_basina(ayar):
   """Girdi sınırını modellere dağıtır: {model ayı: sınır}. Tek sayı iki modele de uygulanır; None → sınırsız."""
   v = CONFIG[ayar]
   v = tuple(v) if isinstance(v, (tuple, list)) else (v, v)
   sart(len(v) == 2, f"{ayar} tek sayı ya da iki sayı olmalı: (2 aylık model, 4 aylık model) gibi.")
   return {b: np.inf if s is None else s for b, s in zip(CONFIG["MODEL_AYLARI"], v)}
 
 
def ayar_kontrol():
   """Hatalı ayarı en başta yakalar."""
   c = CONFIG
   aylar = tuple(c["MODEL_AYLARI"])
   girdiler = {*TUM_ONCULLER, *TUM_METRIKLER}
   sart(np.isclose(sum(c["AGIRLIK"].values()), 1), "AGIRLIK toplamı 1 olmalı.")
   sart(sum(s[2] for s in PUAN_KARTI) == 100, "PUAN_KARTI ağırlıklarının toplamı 100 olmalı.")
   sart(len(aylar) == 2 and 2 <= aylar[0] < aylar[1] <= 6, "MODEL_AYLARI iki farklı ay olmalı: (2, 4) gibi, 2-6 arası.")
   sart(c["FOLD_AY"] >= 1 and c["OOT_AY"] >= 3 and c["MIN_TRAIN"] >= 4,
        "FOLD_AY en az 1, OOT_AY en az 3, MIN_TRAIN en az 4 olmalı.")
   sart(c["MIN_FOLD"] >= 1, "MIN_FOLD en az 1 olmalı.")
   sart(c["VAL_AY"] is None or c["VAL_AY"] >= c["MIN_TREND_KOHORT"],
        f"VAL_AY None ya da en az {c['MIN_TREND_KOHORT']} olmalı (daha kısası için MIN_TREND_KOHORT'u da düşürün).")
   sart(4 <= c["MIN_TRAIN_ALT"] <= c["MIN_TRAIN"],
        "MIN_TRAIN_ALT 4 ile MIN_TRAIN arası olmalı (MIN_TRAIN'e eşitse eğitim kısaltılmaz).")
   en_az, en_cok = model_basina("MIN_GIRDI"), model_basina("MAX_GIRDI")
   sart(all(1 <= en_az[b] <= en_cok[b] and en_az[b] < np.inf for b in aylar),
        "Her modelde 1 ≤ MIN_GIRDI ≤ MAX_GIRDI olmalı (yalnız MAX_GIRDI None olabilir → sınırsız).")
   sart(isinstance(c["MAKRO"], bool), "MAKRO True ya da False olmalı.")
   sart(not (c["MAKRO"] and c["LOG_DONUSUM"]), "LOG_DONUSUM açıkken MAKRO kullanılamaz (ΔFaiz eksi olabilir).")
   pencereler = [c["FAIZ_PENCERE"], *c["FAIZ_PENCERE_DENEME"]]
   sart(all(isinstance(p, tuple) and p and min(p) >= 1 for p in pencereler), "Faiz penceresi (9, 12) gibi yazılmalı.")
   sart(isinstance(c["ORTALAMA_3AY"], bool), "ORTALAMA_3AY True ya da False olmalı.")
   sart(1 not in en_cok.values() or c["KURALLAR"]["TEK_GIRDI_PAYI_MAX"] is None,
        "Tek girdili model denemek için TEK_GIRDI_PAYI_MAX da None olmalı.")
   sart(c["AILELER"] and set(c["AILELER"]) <= set(L1_PAYI), f"AILELER şunlardan seçilmeli: {list(L1_PAYI)}")
   sart(all(v > 0 for v in c["CEZALAR"]), "CEZALAR sıfırdan büyük olmalı.")
   sart(0 <= c["KOMSU_PAYI"] <= 1, "KOMSU_PAYI 0 ile 1 arasında olmalı.")
   sart(set(c["HARIC_GIRDILER"]) <= girdiler, f"HARIC_GIRDILER şunlardan seçilmeli: {sorted(girdiler)}")
   sart(c["MIN_TREND_KOHORT"] >= 6, "MIN_TREND_KOHORT en az 6 olmalı.")
 
 
ayar_kontrol()
MODEL_AY = {f"{b} aylık": b for b in CONFIG["MODEL_AYLARI"]}  # model adı → en geç öncül ayı
ERKEN, GEC = MODEL_AY  # "2 aylık", "4 aylık"
MIN_GIRDI, MAX_GIRDI = model_basina("MIN_GIRDI"), model_basina("MAX_GIRDI")  # model ayı → en az, en çok girdi
SON_AY = max(MODEL_AY.values())
OLGUNLASMA_AY = oncul_ay(HEDEF_KODU)  # hedefin kesinleştiği ay: 12
ONCUL_KODLARI = [k for k in TUM_ONCULLER if oncul_ay(k) <= SON_AY]  # modelin ayından sonraki öncül hiç okunmaz
ILK_AY = min(map(oncul_ay, ONCUL_KODLARI))  # en erken öncül ayı
MAKRO = CONFIG["MAKRO"]
FAIZ_KODLARI = [f"ΔFaiz_{b}" for b in range(ILK_AY, SON_AY + 1)] if MAKRO else []  # ΔFaiz_2: 2. aydaki faiz değişimi
GIRDI_AYI = {**{k: oncul_ay(k) for k in [*ONCUL_KODLARI, *FAIZ_KODLARI]}, **{k: 0 for k in TUM_METRIKLER}}  # bilindiği ay
BEKLENEN_YON.update({k: 1 for k in FAIZ_KODLARI})  # faiz hızla artınca gecikme artar
# aday havuzu
ADAY_ONCUL = [k for k in ONCUL_KODLARI if k not in CONFIG["HARIC_GIRDILER"]]
ADAY_METRIK = [k for k in (TUM_METRIKLER if CONFIG["ORTALAMA_3AY"] else METRIK_KOLON) if k not in CONFIG["HARIC_GIRDILER"]]
 
 
def oncul_kolon(kod):
   """Öncül kodunun verideki kolon adı."""
   return f"KK_TAKIP_{kod}_TUTARSAL"
 
 
def kolon_adi(kod):
   """Girdi kodunun (öncül, başvuru metriği ya da faiz) verideki kolon adı."""
   if kod in FAIZ_KODLARI:
       return f"FAIZ_{oncul_ay(kod)}"
   return TUM_METRIKLER[kod] if kod in TUM_METRIKLER else oncul_kolon(kod)
 
 
def faizsiz(girdiler):
   """Girdi listesi, ΔFaiz çıkarılmış hâliyle; girdi sayısı sınırları faizi saymaz."""
   return [g for g in girdiler if g not in FAIZ_KODLARI]
 
 
HEDEF = oncul_kolon(HEDEF_KODU)
RENK = {
   "GERCEK": "#14213D", "GUNCEL": "#C8102E", "TURUNCU": "#B4581A", "MOR": "#6E4BA8", "OOT": "#F6E3D3",
   "EGITIM": "#B9CBEA", "BOSLUK": "#E6D5BA", ERKEN: "#2F6DB5", GEC: "#22805F"  # 2 aylık model mavi, 4 aylık model yeşil
}
 
 
def tr(v, basamak=1, isaret=False):
   """Sayıyı Türkçe yazar: 12.3 → '12,3' (isaret=True ise başına + konur)."""
   return f"{v:{'+' if isaret else ''}.{basamak}f}".replace("-", "−").replace(".", ",")
 
 
def yuzde(v, basamak=2):
   """Oranı yüzde olarak yazar: 0.0171 → '%1,71'; değer yoksa '-'."""
   return "-" if pd.isna(v) else f"%{tr(v * 100, basamak)}"
 
 
def p_yaz(v):
   """p değerini yazar; 0,0005'ten küçükse '< 0,001'."""
   return "< 0,001" if v < 0.0005 else tr(v, 3)
 
 
def binlik(v):
   """Binlik ayraçlı sayı: 15480 → '15.480'."""
   return f"{v:,.0f}".replace(",", ".")
 
 
def sayi(kolonlar, basamak=1, isaret=False):
   """Tablo kolonları için sayı biçimi (tablo() ile kullanılır)."""
   return {k: (lambda v: tr(v, basamak, isaret)) for k in kolonlar}
 
 
def tablo(t, bicim=None, bos=None):
   """Tabloyu satır numarası olmadan, verilen sayı biçimiyle gösterir."""
   display(t.style.format(bicim, na_rep=bos).hide(axis="index"))
 
 
def girdi_siniri_yaz(sinirlar):
   """Girdi sınırının yazılışı: iki modelde aynıysa '3', farklıysa '2 aylık 3, 4 aylık 4'."""
   yazi = ["sınırsız" if s == np.inf else str(s) for s in sinirlar.values()]
   return yazi[0] if len(set(yazi)) == 1 else ", ".join(f"{ad} {s}" for ad, s in zip(MODEL_AY, yazi))
 
 
def rastgele():
   """Sabit tohumlu rastgele sayı üreteci."""
   return np.random.default_rng(CONFIG["TOHUM"])
 
 
print(f"Regresyon modelleri: {ERKEN} ve {GEC} | aileler:", *CONFIG["AILELER"])
print("Aday öncüller:", *ADAY_ONCUL, "| Aday metrikler:", *ADAY_METRIK)
print("Politika faizi değişimi:", "iki modele de eklenir" if MAKRO else "kapalı")
# 2.5 Karar ayarlarının tablosu
# Kod 6 / 38
# 2.5 KARAR AYARLARININ TABLOSU
AGIRLIK_ANLAMI = {
   "WMAPE": "Validasyon hatası",
   "TREND_KAYBI": "Kaçırılan trend: 1 ve 3 aylık değişimin yönü ve büyüklüğü",
   "EN_KOTU": "Validasyonun kötü yarısındaki hata",
   "MUTLAK_SAPMA": "Sürekli yüksek ya da sürekli düşük tahmin",
   "OYNAKLIK_FARKI": "Gerçekten fazla ya da az oynama",
}
KURAL_ANLAMI = {  # ayar → (açıklama, sınırın yazılışı)
   "ASIRI_UYUM_MAX": ("Fold hatası ÷ eğitim hatası", "en çok {} kat"),
   "ARALIK_KATI_MAX": ("Tahmin ÷ eğitimde görülen en yüksek değer", "en çok {} kat"),
   "TEK_GIRDI_PAYI_MAX": ("En etkili girdinin tahmindeki payı (her fold'da)", "en çok %{}"),
   "NAIFTEN_IYI": ("Geçmiş ortalamasını tekrarlamaktan iyi", "aranır"),
   "YON_MIN": ("Aylık yön isabeti", "en az %{}"),
   "KOR_MIN": ("Aylık değişim korelasyonu", "en az %{}"),
   "KOTU_YARI_MAX": ("Validasyonun kötü yarısındaki hata", "en çok %{}"),
   "SINIR_ICI_MIN": ("Kabul sınırının içinde kalan kohortların payı", "en az %{}"),
   "IYILESME_MIN": ("Güncel modele göre daha düşük hata", "en az %{}"),
}
 
 
def karar_tablolari():
   """Karar skorunun ağırlıkları, karar kuralları ve kararı etkileyen öteki ayarlar."""
   agirliklar = [{"AYAR": k, "NEYİ ÖLÇER?": AGIRLIK_ANLAMI[k], "AĞIRLIK": f"%{v * 100:g}"}
                 for k, v in CONFIG["AGIRLIK"].items()]
   sinirlar = [{"AYAR": k, "KURAL": KURAL_ANLAMI[k][0],
                "SINIR": "kapalı" if v is None or v is False else KURAL_ANLAMI[k][1].format(f"{v:g}")}
               for k, v in KURAL.items()]
   sabit = ["Katsayıların yönü her fold'da beklendiği gibi",
            "Başvuru metriği validasyonun iki yarısında da hatayı düşürür"]
   sinirlar += [{"AYAR": "(sabit)", "KURAL": k, "SINIR": "kapatılamaz"} for k in sabit]
   oteki = [
       ("MAKRO", "Politika faizi değişimi (ΔFaiz) iki modele de eklenir", "açık" if MAKRO else "kapalı"),
       ("MIN_GIRDI", "En az farklı girdi (faiz hariç); katsayısı hiçbir fold'da sıfır değil", girdi_siniri_yaz(MIN_GIRDI)),
       ("MAX_GIRDI", "En çok girdi (faiz hariç)", girdi_siniri_yaz(MAX_GIRDI)),
       ("ORTALAMA_3AY", "Metriklerin 3 aylık ortalamaları da aday", "açık" if CONFIG["ORTALAMA_3AY"] else "kapalı"),
       ("KABUL_SINIRI", "Bir kohortta kabul edilen en büyük fark", f"±%{CONFIG['KABUL_SINIRI']:g}"),
       ("KOMSU_PAYI", "Skorda komşu düzenlerin payı", f"%{CONFIG['KOMSU_PAYI'] * 100:g}"),
       ("YAKINLIK", "En iyi skora bu kadar yakın adayların en sadesi seçilir", f"{tr(CONFIG['YAKINLIK'])} puan"),
       ("OOT_KONTROLU", "Seçilen model OOT'de bir kez sınanır", "açık" if CONFIG["OOT_KONTROLU"] else "kapalı"),
       ("GECME_NOTU", "Puan kartında geçme notu; seçimi etkilemez", f"{CONFIG['GECME_NOTU']} / 100"),
   ]
   return agirliklar, sinirlar, [dict(zip(("AYAR", "ANLAMI", "DEĞER"), s)) for s in oteki]
 
 
for baslik_yazisi, satirlar in zip(("Karar skorunun ağırlıkları", "Karar kuralları", "Kararı etkileyen öteki ayarlar"),
                                  karar_tablolari()):
   print(baslik_yazisi)
   tablo(pd.DataFrame(satirlar))
# 3 - Veri çekme
# Kod 7 / 38
# 3 - VERİ ÇEKME (VERI_DOSYASI değişirse çekirdeği yeniden başlatın; bellekte df varsa yeniden okunmaz)
if "df" not in globals():
   df = pd.read_excel(CONFIG["VERI_DOSYASI"])
df = df.drop(columns=df.filter(regex="_ADETSEL$").columns)
print(f"{df.shape[0]} dönem, {df.shape[1]} kolon")
with pd.option_context("display.max_columns", 12):
   display(df.head())
# 4 - Veri hazırlama
# Kod 8 / 38
# 4 - VERİ HAZIRLAMA: her satır bir başvuru ayı (kohort)
BILGI = pd.Period(CONFIG["BILGI_AYI"], "M")
 
# 4.1 Dönemleri kontrol et ve sırala
kaynak = df[df["DONEM"].notna()].copy()
donem_metni = kaynak["DONEM"].astype("string").str.strip()
sart(donem_metni.str.fullmatch(r"\d{6}").all()
    and pd.to_datetime(donem_metni, format="%Y%m", errors="coerce").notna().all(),
    "DONEM yyyyaa biçiminde olmalı (örnek: 202306).")
kaynak["DONEM_1"] = donem_metni.astype(int)
sart(not kaynak["DONEM_1"].duplicated().any(), "Aynı döneme ait birden fazla satır var.")
kaynak = kaynak.sort_values("DONEM_1").reset_index(drop=True)
 
# 4.2 Başvuru metrikleri: başvuru başına limit ve 3 aylık ortalamalar
adet = pd.to_numeric(kaynak["BASVURU_ADEDI"])
kaynak["ORTALAMA_LIMIT"] = pd.to_numeric(kaynak[LIMIT_USD]) / adet.where(adet > 0)
for kolon in METRIK_KOLON.values():
   kaynak[f"{kolon}_ORT3"] = pd.to_numeric(kaynak[kolon]).rolling(3).mean()
 
# 4.3 Gereken kolonlar
ONCUL_KOLONLARI = [oncul_kolon(k) for k in ONCUL_KODLARI]
METRIK_KOLONLARI = list(TUM_METRIKLER.values())
gerekli = ["DONEM_1", HEDEF, *ONCUL_KOLONLARI, *METRIK_KOLONLARI, LIMIT_USD, "BASVURU_ADEDI"]
sart(set(gerekli) <= set(kaynak.columns), f"Eksik kolon: {sorted(set(gerekli) - set(kaynak.columns))}")
sart(not any("_90_" in k for k in [*ONCUL_KOLONLARI, *METRIK_KOLONLARI]), "90+ alanı girdi olamaz.")
 
 
# 4.4 Politika faizi: ay ay seri; karar olmayan ayda önceki oran sürer, bilgi ayı ve sonrası yoktur
FAIZ = pd.Series({pd.Period(ay, "M"): float(oran) for ay, oran in FAIZ_KARAR.items()})
FAIZ = FAIZ.reindex(pd.period_range(FAIZ.index[0], BILGI - 1, freq="M")).ffill()
FAIZ_KOLONLARI = [kolon_adi(k) for k in FAIZ_KODLARI]
 
 
def faiz_ekle(veri, faiz=FAIZ, pencere=CONFIG["FAIZ_PENCERE"]):
   """Tabloya ΔFaiz kolonlarını ekler (puan): modelin ayındaki faiz − pencere ay önceki faizlerin ortalaması."""
   dizi = faiz.to_numpy()
   for kod in FAIZ_KODLARI:
       sira = np.array([(ay - faiz.index[0]).n for ay in veri["AY"]]) + oncul_ay(kod)  # modelin ayının serideki yeri
       sart(sira.min() >= max(pencere), "FAIZ_KARAR tablosu daha eski aylardan başlamalı.")
       dolu = sira < len(dizi)  # henüz yaşanmamış ay boş kalır
       onceki = np.mean([dizi[sira[dolu] - w] for w in pencere], axis=0)
       veri[kolon_adi(kod)] = np.nan
       veri.loc[dolu, kolon_adi(kod)] = dizi[sira[dolu]] - onceki
   return veri
 
 
def kohort_tablosu(baslangic):
   """Verilen dönemden başlayan kohort tablosu; bugün bilinmeyen her değer boştur."""
   t = kaynak.loc[kaynak["DONEM_1"] >= baslangic, gerekli].reset_index(drop=True)
   sart(len(t) and t["DONEM_1"].iloc[0] == baslangic, f"Veride {baslangic} dönemi yok.")
   t[gerekli[1:]] = t[gerekli[1:]].apply(pd.to_numeric, errors="raise").astype(float)
   t["AY"] = pd.to_datetime(t["DONEM_1"].astype(str), format="%Y%m").dt.to_period("M")
   sart((t["AY"].astype("int64").diff().iloc[1:] == 1).all(), "Eksik kohort var: aylar ardışık olmalı.")
   sart(t["AY"].max() >= BILGI - 1, f"Veri eski: son kohort {t['AY'].max()}, BILGI_AYI {BILGI}.")
   t = t[t["AY"] < BILGI].copy()
 
   # Bugün bilinmeyen değerleri sil (veri sızıntısına karşı)
   t["BIRIKEN"] = t[HEDEF]  # bugüne kadar biriken 90+: yalnız uyarı içindir, modele girmez
   t["HEDEF_ERISIM"] = t["AY"] + OLGUNLASMA_AY  # hedefin kesinleştiği ay
   t["OLGUN"] = t["HEDEF_ERISIM"] < BILGI  # sonucu belli kohort
   t["GOZLENEN_AY"] = t["AY"].apply(lambda ay: (BILGI - ay).n) - 1  # kohortun dolan ay sayısı
   hatali = t["OLGUN"] & ~t[HEDEF].between(0, 1, inclusive="right")
   sart(not hatali.any(), f"12 ayı dolduğu hâlde hedefi geçersiz kohort: {t.loc[hatali, 'DONEM_1'].tolist()}")
   t.loc[~t["OLGUN"], HEDEF] = np.nan
   for kod in ONCUL_KODLARI:
       t.loc[t["AY"] + oncul_ay(kod) >= BILGI, oncul_kolon(kod)] = np.nan
   oncul = t[ONCUL_KOLONLARI]
   sart(not ((oncul <= 0) | (oncul > 1)).any().any(), "0-1 dışında öncül oranı var.")
   sart(not t.loc[t["OLGUN"], ONCUL_KOLONLARI + METRIK_KOLONLARI].isna().any().any(),
        f"{baslangic} başlangıcında, sonucu belli kohortlarda boş girdi var.")
   return faiz_ekle(t)
 
 
kohortlar = kohort_tablosu(CONFIG["BASLANGIC"])
sart(not CONFIG["LOG_DONUSUM"] or not (kohortlar[METRIK_KOLONLARI] <= 0).any().any(),
    "LOG_DONUSUM için bütün girdiler sıfırdan büyük olmalı.")
 
# 4.5 Sık kullanılan diziler (kohortlar ardışık ay olduğu için satır sırası = ay sırası)
DONEM = kohortlar["DONEM_1"].to_numpy()  # 202306, 202307, ...
Y = kohortlar[HEDEF].to_numpy(float)  # gerçekleşen 90_12 (sonucu belli olmayanlarda boş)
OLGUN_NO = np.flatnonzero(kohortlar["OLGUN"])  # sonucu belli kohortların satır numaraları
YENI_NO = np.flatnonzero(~kohortlar["OLGUN"])  # sonucu henüz belli olmayanlar
print(f"Sonucu belli: {len(OLGUN_NO)} kohort ({DONEM[OLGUN_NO[0]]}-{DONEM[OLGUN_NO[-1]]})"
     f" | sonucu beklenen: {len(YENI_NO)} kohort ({DONEM[YENI_NO[0]]}-{DONEM[YENI_NO[-1]]})")
 
# Güncel modelin tahminleri, kohort sırasıyla
guncel_oran = {yil * 100 + ay: v / 100 for yil, dizi in GUNCEL_MODEL.items() for ay, v in enumerate(dizi, 1)}
GUNCEL = np.array([guncel_oran.get(k, np.nan) for k in DONEM])
 
 
def veri_kontrolu():
   """Veri kalitesi: boş değer, dağılım, aykırı kohort ve yeni kohortlarda aralık dışı değer sayısı."""
   satirlar = []
   for ad, kolon in [("90_12 (hedef)", HEDEF), *[(k, kolon_adi(k)) for k in [*ONCUL_KODLARI, *METRIK_KOLON]]]:
       tumu = kohortlar[kolon].to_numpy(float) * (1 if ad in ("KKB", "LIMIT") else 100)  # oranlar yüzde
       v = tumu[OLGUN_NO]  # sonucu belli kohortlar
       y = tumu[YENI_NO][np.isfinite(tumu[YENI_NO])]  # yeni kohortlar
       uzaklik = np.abs(np.log(v) - np.median(np.log(v))) / (1.4826 * stats.median_abs_deviation(np.log(v)))
       satirlar.append({
           "ALAN": ad, "BOŞ": int(np.isnan(v).sum()), "EN DÜŞÜK": v.min(),
           "ORTANCA": np.median(v), "EN YÜKSEK": v.max(),
           "AYKIRI KOHORT": ", ".join(str(DONEM[i]) for i in OLGUN_NO[uzaklik > 3]) or "-",
           "YENİ KOHORTTA ARALIK DIŞI": f"{int(((y < v.min()) | (y > v.max())).sum())}/{len(y)}"
       })
   return pd.DataFrame(satirlar)
 
 
tablo(veri_kontrolu(), sayi(("EN DÜŞÜK", "ORTANCA", "EN YÜKSEK"), 2))
if MAKRO:
   v = kohortlar[FAIZ_KOLONLARI[-1]].to_numpy()
   fig, ax = plt.subplots(figsize=(16, 3))
   ax.bar(range(len(v)), v, color=np.where(v >= 0, "#B4581A", "#2F6DB5"))
   ax.set_xticks(range(0, len(v), 3), DONEM[::3])
   ax.set_title(f"ΔFaiz: politika faizinin {' ve '.join(map(str, CONFIG['FAIZ_PENCERE']))} ay öncesine göre değişimi"
                f" (puan, kohortun {SON_AY}. ayında)", loc="left", fontweight="bold")
   ax.spines[["top", "right"]].set_visible(False)
   plt.show()
# 5 - Eğitim, validasyon ve OOT
# Kod 9 / 38
# 5 - EĞİTİM / VALİDASYON / OOT
GEL = OLGUN_NO[:-CONFIG["OOT_AY"]]  # geliştirme dönemi: ilk eğitim + validasyon
OOT = OLGUN_NO[-CONFIG["OOT_AY"]:]  # seçimde kullanılmayan son aylar
 
 
def bilinen(kohort_no, b, veri=None):
   """b. ay modelinin tahmin gününde (kohort + b + 1. ay başı) sonucu gerçekten bilinen kohortlar.
   Eğitim ile tahmin arasındaki boşluk buradan doğar; elle verilmez."""
   veri = kohortlar if veri is None else veri
   tahmin_gunu = veri["AY"].iloc[kohort_no] + b + 1
   return np.flatnonzero(veri["OLGUN"] & (veri["HEDEF_ERISIM"] < tahmin_gunu))
 
 
def foldlar(satirlar, fold_ay=None):
   """Kohortları sırayla FOLD_AY uzunluğunda fold'lara böler."""
   n = fold_ay or FOLD_AY
   return [satirlar[i:i + n] for i in range(0, len(satirlar), n)]
 
 
def egitime_uy():
   """En az eğitim: MIN_TRAIN; validasyona yeterli kohort kalmıyorsa gerektiği kadar kısası."""
   bilinen_sayisi = np.array([len(bilinen(k, ILK_AY)) for k in GEL])
   gereken = max(CONFIG["VAL_AY"] or 0, CONFIG["MIN_TREND_KOHORT"])
   for n in range(CONFIG["MIN_TRAIN"], CONFIG["MIN_TRAIN_ALT"], -1):
       if (bilinen_sayisi >= n).sum() >= gereken:
           return n
   return CONFIG["MIN_TRAIN_ALT"]
 
 
MIN_TRAIN = egitime_uy()  # bütün walk-forward sınavları bunu kullanır
if MIN_TRAIN < CONFIG["MIN_TRAIN"]:
   print(f"UYUM: validasyona yeterli kohort kalsın diye en az eğitim {CONFIG['MIN_TRAIN']} kohorttan"
         f" {MIN_TRAIN} kohorta indirildi.")
 
 
def val_kohortlari(gelistirme, veri=None):
   """Validasyon: en az MIN_TRAIN kohortla eğitilebilen kohortlar (VAL_AY verildiyse son o kadarı)."""
   uygun = [k for k in gelistirme if len(bilinen(k, ILK_AY, veri)) >= MIN_TRAIN]
   return np.array(uygun[-CONFIG["VAL_AY"]:] if CONFIG["VAL_AY"] else uygun, int)
 
 
VAL = val_kohortlari(GEL)
sart(len(VAL) >= CONFIG["MIN_TREND_KOHORT"],
    f"En az eğitim {MIN_TRAIN} kohortken validasyonda {len(VAL)} kohort kaldı; en az {CONFIG['MIN_TREND_KOHORT']} gerekir."
    " BASLANGIC'ı öne alın ya da OOT_AY'i küçültün.")
sart(not CONFIG["VAL_AY"] or len(VAL) == CONFIG["VAL_AY"], f"VAL_AY en çok {len(VAL)} olabilir (bu ayarlarla).")
sart(len(VAL) >= CONFIG["MIN_FOLD"], f"MIN_FOLD en çok {len(VAL)} olabilir (validasyondaki kohort sayısı).")
# fold uzunluğu: FOLD_AY; en az MIN_FOLD fold çıkmıyorsa gerektiği kadar kısası
FOLD_AY = next(n for n in range(CONFIG["FOLD_AY"], 0, -1) if len(foldlar(VAL, n)) >= CONFIG["MIN_FOLD"])
if FOLD_AY < CONFIG["FOLD_AY"]:
   print(f"UYUM: validasyonda en az {CONFIG['MIN_FOLD']} fold olsun diye fold uzunluğu {CONFIG['FOLD_AY']} aydan"
         f" {FOLD_AY} aya indirildi.")
VO = np.r_[VAL, OOT]  # validasyon + OOT
FOLDLAR = foldlar(VAL) + foldlar(OOT)
eksik = [int(DONEM[k]) for k in VO if np.isnan(GUNCEL[k])]
sart(not eksik, f"GUNCEL_MODEL tablosunda (Bölüm 2.2) şu kohortların tahmini eksik: {eksik}")
 
 
def aralik(s):
   """Kohort grubunun adı: ilk ve son dönem, örn. '202407-202411'."""
   return f"{DONEM[s[0]]}-{DONEM[s[-1]]}"
 
 
def egitim_takvimi():
   """Her fold'un eğitimi, boşluğu ve tahmin günü. Eğitimdeki son sonuç tahmin gününden önce belli olmalı."""
   satirlar = []
   for ad, b in MODEL_AY.items():
       for fold in FOLDLAR:
           e = bilinen(fold[0], b)
           gun = kohortlar["AY"].iloc[fold[0]] + b + 1
           sart(kohortlar["HEDEF_ERISIM"].iloc[e[-1]] < gun, "Sızıntı: sonucu bilinmeyen kohort eğitime girmiş.")
           satirlar.append({
               "MODEL": ad, "BÖLGE": "OOT" if fold[0] in OOT else "Validasyon", "TAHMİN EDİLEN": aralik(fold),
               "EĞİTİM": aralik(e), "EĞİTİM KOHORTU": len(e), "BOŞLUK (KOHORT)": int(fold[0] - e[-1] - 1),
               "EĞİTİMDEKİ SON SONUÇ": str(kohortlar["HEDEF_ERISIM"].iloc[e[-1]]), "TAHMİN GÜNÜ": f"{gun} başı"
           })
   return pd.DataFrame(satirlar)
 
 
print(f"İlk eğitim {aralik(np.arange(VAL[0]))} | validasyon {aralik(VAL)} ({len(VAL)} kohort, {len(foldlar(VAL))} fold)"
     f" | OOT {aralik(OOT)} ({len(OOT)} kohort)")
tablo(egitim_takvimi())
 
 
def takvim_grafigi(ax, ad, b):
   """Her fold'da eğitim (mavi), sonucu o gün bilinmeyenler (bej) ve tahmin edilen aylar."""
   for i, fold in enumerate(FOLDLAR):
       e = bilinen(fold[0], b)
       ax.barh(i, len(e), left=e[0], color=RENK["EGITIM"], height=0.7)
       ax.barh(i, fold[0] - e[-1] - 1, left=e[-1] + 1, color=RENK["BOSLUK"], height=0.7)
       ax.barh(i, len(fold), left=fold[0], color=RENK["MOR"] if fold[0] in OOT else RENK["TURUNCU"], height=0.7)
       ax.text(e[0] + len(e) / 2, i, f"{len(e)} kohort", ha="center", va="center", fontsize=9)
   ax.set_yticks(range(len(FOLDLAR)), [("OOT " if k[0] in OOT else "Fold ") + aralik(k) for k in FOLDLAR], fontsize=9)
   ax.set_xticks(OLGUN_NO[::4], DONEM[OLGUN_NO][::4], fontsize=8)
   ax.invert_yaxis()
   ax.set_title(f"{ad} model", loc="left", fontweight="bold")
   ax.spines[["top", "right"]].set_visible(False)
 
 
fig, eksen = plt.subplots(1, 2, figsize=(16, 1.6 + 0.55 * len(FOLDLAR)))
for ax, (ad, b) in zip(eksen, MODEL_AY.items()):
   takvim_grafigi(ax, ad, b)
fig.legend(handles=[Patch(color=RENK[r], label=y) for r, y in (
   ("EGITIM", "Eğitim"), ("BOSLUK", "Boşluk: sonucu o gün bilinmeyen"), ("TURUNCU", "Validasyon"), ("MOR", "OOT"))],
   loc="lower center", ncol=4, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.show()
# 6 - Regresyon motoru
# Kod 10 / 38
# 6 - REGRESYON MOTORU
# girdi: girdi listesi. Taramada hız için birden çok girdi listesi verilir; hepsi tek seferde çözülür.
Model = namedtuple("Model", "girdi aile ceza")
 
 
def coklu(model):
   """Model tek bir yapı mı, aday listesi mi?"""
   return isinstance(model.girdi[0], list)
 
 
def yapilar(model):
   """Modeldeki girdi listeleri (tek modelde bir tane)."""
   return model.girdi if coklu(model) else [model.girdi]
 
 
def model_ayi(model):
   """Modelin ayı: girdilerinin en geç bilindiği ay. Tahmin bu ayın sonunda yapılır, boşluk buna göre belirlenir."""
   return max(GIRDI_AYI[g] for g in yapilar(model)[0])
 
 
def olcek(v):
   """LOG_DONUSUM açıksa logaritma alır, kapalıysa değeri olduğu gibi bırakır."""
   return np.log(v) if CONFIG["LOG_DONUSUM"] else v
 
 
def girdi_hazirla(model, veri):
   """Girdi değerleri: aday x kohort x girdi."""
   kodlar = [*ONCUL_KODLARI, *TUM_METRIKLER, *FAIZ_KODLARI]
   sira = [[kodlar.index(k) for k in g] for g in yapilar(model)]
   return olcek(veri[[kolon_adi(k) for k in kodlar]].to_numpy(float))[:, sira].transpose(1, 0, 2)
 
 
def coz(G, g, l1, l2):
   """Cezalı en küçük kareler. G: girdilerin korelasyonları (aday x p x p), g: girdi-hedef korelasyonları (aday x p)."""
   p = g.shape[1]
   G = G + (l2 + 1e-10) * np.eye(p)
   if l1 == 0:
       return np.linalg.solve(G, g[..., None])[..., 0]
   # L1 cezası (Lasso, ElasticNet): birkaç adımda hangi katsayının sıfır, artı ya da eksi olduğu bulunur (koordinat
   # inişi), sonra o işaretlerle kesin çözüm hesaplanır. Çözüm koşulunu sağlayan aday biter, ötekiler sürer
   b, acik = np.zeros(g.shape), np.arange(len(g))
   for _ in range(2000):
       x, Ga, ga = b[acik], G[acik], g[acik]
       for k in [*range(p)] * 3:
           kalan = ga[:, k] - (Ga[:, k] * x).sum(axis=1) + Ga[:, k, k] * x[:, k]
           x[:, k] = np.sign(kalan) * np.maximum(np.abs(kalan) - l1, 0) / Ga[:, k, k]
       s, var = np.sign(x), x != 0
       A = Ga * var[:, :, None] * var[:, None] + np.eye(p) * ~var[:, None]
       kesin = np.linalg.solve(A, ((ga - l1 * s) * var)[..., None])[..., 0]
       artik = ga - (Ga @ kesin[..., None])[..., 0]
       bitti = (kesin * s >= 0).all(axis=1) & (np.abs(artik - l1 * s) <= l1 * ~var + 1e-9).all(axis=1)
       b[acik] = np.where(bitti[:, None], kesin, x)
       acik = acik[~bitti]
       if not len(acik):
           return b
   raise ValueError("Cezalı regresyon çözülemedi; CEZALAR değerlerini kontrol edin.")
 
 
def ogren(model, X, y, egitim):
   """Eğitim kohortlarından öğrenir. Dönen: (sabit, katsayılar, standart katsayılar); aday başına bir satır."""
   x, t = X[:, egitim], olcek(y[egitim])
   x_ort, x_sapma = x.mean(axis=1), x.std(axis=1)
   x_sapma = np.where(x_sapma > 1e-12, x_sapma, 1)  # eğitimde hiç değişmeyen girdi (sahte faizde olabilir): katsayı 0
   z, h = (x - x_ort[:, None]) / x_sapma[:, None], (t - t.mean()) / t.std()
   l1 = model.ceza * L1_PAYI[model.aile]
   standart = coz(np.einsum("ani,anj->aij", z, z) / len(egitim), np.einsum("ani,n->ai", z, h) / len(egitim),
                  l1, model.ceza - l1)
   katsayi = standart * t.std() / x_sapma
   return t.mean() - (katsayi * x_ort).sum(axis=1), katsayi, standart
 
 
def tahmin_et(model, X, y, egitim, satir):
   """Eğitim kohortlarından öğrenir, istenen kohortları (satir) tahmin eder."""
   sabit, katsayi, _ = ogren(model, X, y, egitim)
   p = sabit[:, None] + np.einsum("ani,ai->an", X[:, satir], katsayi)
   return np.exp(p) if CONFIG["LOG_DONUSUM"] else p
 
 
def sinav_yap(model, satirlar, fold_ay, veri, egitim_bul, min_train):
   """Kohortları fold fold tahmin eder; her fold'un eğitimini egitim_bul verir. Yetersiz eğitimde fold boş kalır."""
   veri = kohortlar if veri is None else veri
   X, y = girdi_hazirla(model, veri), veri[HEDEF].to_numpy(float)
   p = np.full(X.shape[:2], np.nan)
   for fold in foldlar(satirlar, fold_ay):
       egitim = egitim_bul(fold, veri)
       if len(egitim) >= min_train:
           p[:, fold] = tahmin_et(model, X, y, egitim, fold)
   return p if coklu(model) else p[0]
 
 
def wf_egitimi(model, egitim_sec=bilinen):
   """Walk-forward eğitimi: fold'un ilk kohortunun tahmin gününde sonucu bilinen kohortlar."""
   return lambda fold, veri: egitim_sec(fold[0], model_ayi(model), veri)
 
 
def blok_egitimi(satirlar, ambargo=0):
   """Blok çapraz doğrulama eğitimi: tahmin edilen blok ve ambargo ayları dışındaki kohortlar."""
   return lambda fold, veri: np.array([j for j in satirlar if j < fold[0] - ambargo or j > fold[-1] + ambargo], int)
 
 
def ileri(model, satirlar, fold_ay=None, veri=None, egitim_sec=bilinen):
   """Walk-forward tahmin: her fold'da yalnız o gün bilinenle eğitilir."""
   return sinav_yap(model, satirlar, fold_ay, veri, wf_egitimi(model, egitim_sec), MIN_TRAIN)
 
 
def blok_cv(model, satirlar, fold_ay=None, ambargo=0):
   """Blok çapraz doğrulama: her blok sırayla dışarıda bırakılır (yalnız hata bandı ve yardımcı testler için)."""
   return sinav_yap(model, satirlar, fold_ay or CONFIG["BLOK_AY"], None, blok_egitimi(satirlar, ambargo),
                    CONFIG["BLOK_MIN_TRAIN"])
 
 
def val_oot_tahmin(model):
   """Validasyon ve OOT kohortlarının walk-forward tahmini."""
   p = ileri(model, VAL)
   p[OOT] = ileri(model, OOT)[OOT]
   return p
 
 
def cozucu_saglamasi(ceza=0.1):
   """Yukarıdaki çözücü ile scikit-learn katsayıları arasındaki en büyük fark (0 olmalı)."""
   n, girdi = len(GEL), ADAY_ONCUL[:2]
   z = stats.zscore(olcek(kohortlar.loc[GEL, [kolon_adi(k) for k in girdi]].to_numpy(float)))
   sklearn = {"Doğrusal": LinearRegression(), "Ridge": Ridge(ceza * n), "Lasso": Lasso(ceza, tol=1e-12, max_iter=10**6),
              "ElasticNet": ElasticNet(ceza, l1_ratio=0.5, tol=1e-12, max_iter=10**6)}
   return max(np.abs(m.fit(z, stats.zscore(olcek(Y[GEL]))).coef_
                     - ogren(Model(girdi, aile, 0.0 if aile == "Doğrusal" else ceza),
                             girdi_hazirla(Model(girdi, aile, ceza), kohortlar), Y, GEL)[2][0]).max()
              for aile, m in sklearn.items())
 
 
sart(cozucu_saglamasi() < 1e-6, "Çözücü scikit-learn ile aynı sonucu vermiyor.")
print(f"Çözücü sağlaması: scikit-learn ile en büyük katsayı farkı {cozucu_saglamasi():.0e}")
# 7 - Ölçüler ve karar skoru
# Kod 11 / 38
# 7 - ÖLÇÜLER VE KARAR SKORU
def wmape(y, p):
   """Toplam mutlak hata / toplam gerçekleşen (%). Kohort yoksa boş (nan)."""
   return np.abs(p - y).sum(axis=-1) / (y.sum() or np.nan) * 100
 
 
def korelasyon(a, b):
   """a'nın her satırı ile b arasındaki korelasyon (%). Hiç değişmeyen seride boş (nan)."""
   a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean()
   payda = np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum())
   return (a * b).sum(axis=-1) / np.where(payda > 0, payda, np.nan) * 100
 
 
def olc(p, satirlar, veri=None, trend=None):
   """Bir modelin ya da (satır satır) birçok modelin ölçüleri. Az kohortta trend ölçüleri ve skor hesaplanmaz."""
   y = (Y if veri is None else veri[HEDEF].to_numpy(float))[satirlar]
   t = p[..., satirlar]
   hata = np.abs(t / y - 1) * 100  # kohort başına yüzde hata
   s = {
       "WMAPE": wmape(y, t), "MAKS": hata.max(axis=-1),
       "SINIR_ICI": (hata <= CONFIG["KABUL_SINIRI"]).mean(axis=-1) * 100,
       "SAPMA": (t - y).mean(axis=-1) / y.mean() * 100
   }
   if not (len(satirlar) >= CONFIG["MIN_TREND_KOHORT"] if trend is None else trend):
       return s
   s["EN_KOTU"] = np.max([wmape(y[i], t[..., i]) for i in np.array_split(np.arange(len(y)), 2)], axis=0)
   for k in (1, 3):  # 1 ve 3 aylık değişimler
       dy, dt = y[k:] - y[:-k], t[..., k:] - t[..., :-k]
       buyuk = np.abs(dy) > CONFIG["YON_TOLERANSI"]  # yatay aylar yön hesabına girmez
       s[f"YON{k}"] = (np.sign(dy) == np.sign(dt))[..., buyuk].mean(axis=-1) * 100
       s[f"KOR{k}"] = korelasyon(dt, dy)
   s["D1W"] = np.abs(np.diff(t) - np.diff(y)).sum(axis=-1) / np.abs(np.diff(y)).sum() * 100
   s["TREND_KAYBI"] = 100 - np.mean([s["YON1"], s["KOR1"], s["YON3"], s["KOR3"]], axis=0)
   s["MUTLAK_SAPMA"] = np.abs(s["SAPMA"])
   s["OYNAKLIK_FARKI"] = np.abs(t.std(axis=-1) / y.std() * 100 - 100)
   s["SKOR"] = sum(w * s[k] for k, w in CONFIG["AGIRLIK"].items())
   return s
 
 
def fold_olculeri(model, p, satirlar, egitim_bul, gelistirme, veri=None, fold_ay=None):
   """Aday listesinin fold fold ölçüleri. Dönen: (ölçüler, naif tahmin, naifin fold sapması).
   ASIRI_UYUM: fold hatası / eğitim hatası (fold'ların ortancası).
   ARALIK_DISI: sıfırın altında ya da eğitimin en yüksek değerinin ARALIK_KATI_MAX katından büyük tahmin sayısı.
   FOLD_SAPMA: fold'ların ortalama sapmasının büyüklüğü; artı ve eksi hatalar birbirini götürmez.
   YON: katsayı yönleri | AKTIF: katsayısı sıfır olmayan girdi sayısı (faiz hariç) | PAY: en etkili girdinin payı (%);
   üçü de her fold'da ve bütün geliştirme döneminde bakılır, en kötüsü alınır.
   Naif tahmin: eğitim kohortlarının ortalaması."""
   veri = kohortlar if veri is None else veri
   X, y = girdi_hazirla(model, veri), veri[HEDEF].to_numpy(float)
   naif, uyum, disi, sapma, naif_sapma = np.full(len(y), np.nan), [], [], [], []
   egitimler = [egitim_bul(fold, veri) for fold in foldlar(satirlar, fold_ay)]
   for fold, egitim in zip(foldlar(satirlar, fold_ay), egitimler):
       ust_sinir = (KURAL["ARALIK_KATI_MAX"] or np.inf) * y[egitim].max()
       naif[fold] = y[egitim].mean()
       egitim_hatasi = wmape(y[egitim], tahmin_et(model, X, y, egitim, egitim))
       uyum.append(wmape(y[fold], p[:, fold]) / np.maximum(egitim_hatasi, 1e-9))
       disi.append(((p[:, fold] < 0) | (p[:, fold] > ust_sinir)).sum(axis=1))
       sapma.append(np.abs((p[:, fold] - y[fold]).mean(axis=1)))
       naif_sapma.append(abs((naif[fold] - y[fold]).mean()))
   beklenen = np.array([[BEKLENEN_YON.get(k, 0) for k in g] for g in yapilar(model)])
   k = np.stack([ogren(model, X, y, e)[2] for e in [*egitimler, gelistirme]])  # eğitim x aday x girdi
   toplam, n = np.abs(k).sum(axis=2), len(faizsiz(yapilar(model)[0]))  # ΔFaiz girdilerin sonuncusudur
   olculer = {
       "ASIRI_UYUM": np.median(uyum, axis=0), "ARALIK_DISI": np.sum(disi, axis=0), "FOLD_SAPMA": np.mean(sapma, axis=0),
       "YON": (k * beklenen >= 0).all(axis=(0, 2)), "AKTIF": (np.abs(k[..., :n]) > 1e-9).sum(axis=2).min(axis=0),
       "PAY": (np.abs(k).max(axis=2) / np.where(toplam > 0, toplam, np.nan)).max(axis=0) * 100
   }
   return olculer, naif, np.mean(naif_sapma)
 
 
def donus_noktasi(p, satirlar):
   """Gerçekleşenin aylık yönü değiştiğinde modelin yeni yönü kaç kez bildiği: (bilinen, toplam)."""
   dy, dt = np.diff(Y[satirlar]), np.diff(p[satirlar])
   donus = np.flatnonzero((np.sign(dy[1:]) != np.sign(dy[:-1])) & (np.abs(dy[1:]) > CONFIG["YON_TOLERANSI"])) + 1
   return int((np.sign(dy[donus]) == np.sign(dt[donus])).sum()), len(donus)
# 8 - Aday taraması
# Kod 12 / 38
# 8 - ADAY TARAMASI (OOT'ye bakılmaz)
def aday_gruplari():
   """Bütün adaylar. Birlikte çözülebilenler (aynı ay, girdi sayısı, aile ve ceza) tek Model'de toplanır."""
   en_cok = min(max(MAX_GIRDI.values()), len(ADAY_ONCUL) + 1)
   gruplar = [list(g) for n in range(1, int(en_cok) + 1) for g in combinations(ADAY_ONCUL, n)]
   gruplar += [[*g, m] for g in gruplar if len(g) < en_cok for m in ADAY_METRIK]
   ayri = {}
   for g in gruplar:
       if not any(max(GIRDI_AYI[k] for k in g) <= b and len(g) <= n for b, n in MAX_GIRDI.items()):
           continue  # hiçbir modelin kullanamayacağı grup
       if MAKRO:
           g = [*g, f"ΔFaiz_{max(GIRDI_AYI[k] for k in g)}"]
       for aile in CONFIG["AILELER"]:
           for ceza in (0.0,) if aile == "Doğrusal" else CONFIG["CEZALAR"]:
               ayri.setdefault((max(GIRDI_AYI[k] for k in g), len(g), aile, ceza), []).append(g)
   return [Model(liste, aile, ceza) for (_, _, aile, ceza), liste in ayri.items()]
 
 
def yapi_adi(g):
   """Girdi grubunun okunur adı: '30_2 + MM3'."""
   return " + ".join(g)
 
 
TARAMA_OLCULERI = ("SKOR", "WMAPE", "EN_KOTU", "SINIR_ICI", "YON1", "KOR1", "ASIRI_UYUM", "ARALIK_DISI", "YON", "AKTIF",
                  "PAY")
 
 
def tara(gruplar, veri=None, satirlar=None, gelistirme=None, blok=False, yalniz_skor=False, fold_ay=None):
   """Her aday aynı sınava girer. Dönen: (aday tablosu, tahminler).
   satirlar: sınav kohortları (varsayılan validasyon) | gelistirme: katsayı yönünün ayrıca bakıldığı dönem
   blok: walk-forward yerine blok çapraz doğrulama | yalniz_skor: kuralların ek ölçüleri hesaplanmaz."""
   satirlar = VAL if satirlar is None else satirlar
   gelistirme = GEL if gelistirme is None else gelistirme
   fold_ay = CONFIG["BLOK_AY"] if blok else fold_ay
   min_train = CONFIG["BLOK_MIN_TRAIN"] if blok else MIN_TRAIN
   yarilar = dict(zip(("ILK_YARI", "SON_YARI"), np.array_split(satirlar, 2)))
   y = Y if veri is None else veri[HEDEF].to_numpy(float)
   tablolar, tahminler = [], []
   for m in gruplar:
       egitim_bul = blok_egitimi(satirlar) if blok else wf_egitimi(m)
       p = sinav_yap(m, satirlar, fold_ay, veri, egitim_bul, min_train)
       o = olc(p, satirlar, veri, trend=True)
       parca = {
           "YAPI": [yapi_adi(g) for g in m.girdi], "AILE": m.aile, "CEZA": m.ceza, "BILGI_AY": model_ayi(m),
           "GIRDI_N": len(faizsiz(m.girdi[0])), "METRIK": ["".join(k for k in g if k in TUM_METRIKLER) for g in m.girdi]
       }
       if not yalniz_skor:
           fold_o, naif, naif_sapma = fold_olculeri(m, p, satirlar, egitim_bul, gelistirme, veri, fold_ay)
           n = olc(naif, satirlar, veri, trend=True)
           o.update(fold_o)
           parca["NAIF_OK"] = ((o["WMAPE"] < n["WMAPE"]) & (o["EN_KOTU"] < n["EN_KOTU"]) &
                               (o["FOLD_SAPMA"] < naif_sapma))
       parca.update({k: o[k] for k in TARAMA_OLCULERI if k in o})
       parca.update({ad: wmape(y[yari], p[:, yari]) for ad, yari in yarilar.items()})
       tablolar.append(pd.DataFrame(parca))
       tahminler.append(p)
   t = pd.concat(tablolar, ignore_index=True)
   # Başvuru metriği, aynı modelin metriksiz hâline göre sınavın İKİ yarısında da hatayı düşürmeli
   yalin = t[t["METRIK"] == ""].set_index(["YAPI", "AILE", "CEZA"])[list(yarilar)]
   metriksiz = [" + ".join(k for k in ad.split(" + ") if k not in TUM_METRIKLER) for ad in t["YAPI"]]
   referans = yalin.reindex(pd.MultiIndex.from_arrays([metriksiz, t["AILE"], t["CEZA"]]))
   t["METRIK_OK"] = (t["METRIK"] == "") | (t[list(yarilar)].to_numpy() < referans.to_numpy()).all(axis=1)
   return t, np.concatenate(tahminler)
 
 
def duzen(baslangic):
   """Eğitim verilen aydan başlarsa tara() seçenekleri: kohort tablosu, validasyon ve geliştirme. OOT ayları aynı kalır."""
   veri = kohort_tablosu(baslangic)
   gelistirme = np.flatnonzero(veri["OLGUN"])[:-CONFIG["OOT_AY"]]
   return {"veri": veri, "satirlar": val_kohortlari(gelistirme, veri), "gelistirme": gelistirme}
 
 
def komsu_duzenler(ana):
   """Verilen düzenin komşuları: başlangıç ±1 ay, fold ±1 ay."""
   komsular = []
   for kay in (-1, 1):
       try:
           komsu = duzen(int((ana["veri"]["AY"].iloc[0] + kay).strftime("%Y%m")))
       except ValueError:  # veride o başlangıç yoksa o komşu atlanır
           continue
       if len(komsu["satirlar"]) >= CONFIG["MIN_TREND_KOHORT"] - 1:
           komsular.append(komsu)
   return komsular + [{**ana, "fold_ay": f} for f in (FOLD_AY - 1, FOLD_AY + 1) if f in CONFIG["DUZEN_DENEME"]["FOLD_AY"]]
 
 
ANA_DUZEN = {"veri": kohortlar, "satirlar": VAL, "gelistirme": GEL}
KOMSULAR = komsu_duzenler(ANA_DUZEN) if CONFIG["KOMSU_PAYI"] else []
 
 
def saglam_tara(gruplar, ana, komsular):
   """tara() ve SAGLAM skor: kendi skoru ile komşu düzenlerdeki ortalama skorun KOMSU_PAYI ile tartılmışı."""
   t, p = tara(gruplar, **ana)
   komsu = [tara(gruplar, yalniz_skor=True, **k)[0]["SKOR"] for k in komsular]
   pay = CONFIG["KOMSU_PAYI"] if komsu else 0
   t["SAGLAM"] = (1 - pay) * t["SKOR"] + (pay * np.mean(komsu, axis=0) if komsu else 0)
   return t, p
 
 
def uygun(t, b, etkin=True):
   """b. ay modelinin adayları: en geç b. ay bilgisi, en çok MAX_GIRDI girdi; etkin=True ise en az MIN_GIRDI etkin girdi.
   Katsayısı sıfırlanan girdi etkin sayılmaz."""
   s = (t["BILGI_AY"] <= b) & (t["GIRDI_N"] <= MAX_GIRDI[b])
   return s & (t["AKTIF"] >= MIN_GIRDI[b]) if etkin else s
 
 
GRUPLAR = aday_gruplari()
YAPI = {yapi_adi(g): g for m in GRUPLAR for g in m.girdi}  # yapı adı → girdi listesi
HAM, P_VAL = saglam_tara(GRUPLAR, ANA_DUZEN, KOMSULAR)  # bütün adayların ölçüleri ve validasyon tahminleri
ADAY = HAM[np.any([uygun(HAM, b) for b in MODEL_AY.values()], axis=0)]  # en az bir modelin girdi sınırına uyanlar
ADAY = ADAY.sort_values("SAGLAM", kind="stable")
SUTUN = ["YAPI", "AILE", "CEZA", "SAGLAM", "SKOR", "WMAPE", "EN_KOTU", "SINIR_ICI", "YON1", "KOR1", "ASIRI_UYUM", "PAY"]
 
 
def goster(t, s=SUTUN):
   """Aday tablosunu gösterir."""
   tablo(t[s], {k: (lambda v, n=2 if k == "CEZA" else 1: tr(v, n)) for k in s if t[k].dtype == float})
 
 
print(f"{binlik(len(HAM))} aday; {binlik(len(ADAY))} tanesinde en az {girdi_siniri_yaz(MIN_GIRDI)} etkin girdi var"
     f" | {len(KOMSULAR)} komşu düzen")
for ad, b in MODEL_AY.items():
   print(f"\n{ad} model: her regresyon ailesinin en iyi skorlu adayı (kurallar henüz uygulanmadı)")
   goster(ADAY[uygun(ADAY, b)].groupby("AILE", sort=False).head(1))
# 9 - Model seçimi
# Kod 13 / 38
# 9 - MODEL SEÇİMİ (yalnız validasyon)
IYI_CARPAN = 1 - (KURAL["IYILESME_MIN"] or 0) / 100  # güncel modelin hatasıyla çarpılınca izin verilen en büyük hata
 
 
def hata_siniri(satirlar, y=Y, guncel=GUNCEL):
   """Verilen kohortlarda, güncel modele göre izin verilen en büyük WMAPE (kural kapalıysa sınırsız)."""
   return np.inf if KURAL["IYILESME_MIN"] is None else IYI_CARPAN * wmape(y[satirlar], guncel[satirlar])
 
 
def en_az(v, sinir):
   """v ≥ sınır mı? Sınır None ise kural kapalıdır, herkes geçer."""
   return pd.Series(True, v.index) if sinir is None else v >= sinir
 
 
def en_cok(v, sinir):
   """v ≤ sınır mı? Sınır None ise kural kapalıdır, herkes geçer."""
   return pd.Series(True, v.index) if sinir is None else v <= sinir
 
 
def kapali(*adlar):
   """Verilen kuralların hepsi None ise kural adına eklenecek yazı."""
   return " (kapalı)" if all(KURAL[k] is None for k in adlar) else ""
 
 
def kurallar(t, sinir=np.inf):
   """Seçim kuralları sırayla: her sütun bir kural, her satır bir aday (True: geçti)."""
   return pd.DataFrame({
       "katsayı yönü doğru, başvuru metriği iki yarıda da kazandırıyor": t["YON"] & t["METRIK_OK"],
       "tek girdiye bağımlı değil" + kapali("TEK_GIRDI_PAYI_MAX"): en_cok(t["PAY"], KURAL["TEK_GIRDI_PAYI_MAX"]),
       "aşırı uyum yok" + kapali("ASIRI_UYUM_MAX", "ARALIK_KATI_MAX"):
           en_cok(t["ASIRI_UYUM"], KURAL["ASIRI_UYUM_MAX"]) & (t["ARALIK_DISI"] == 0),
       "naif tahminden iyi" + kapali("NAIFTEN_IYI"): t["NAIF_OK"] | (not KURAL["NAIFTEN_IYI"]),
       "aylık trendi yakalıyor" + kapali("YON_MIN", "KOR_MIN"):
           en_az(t["YON1"], KURAL["YON_MIN"]) & en_az(t["KOR1"], KURAL["KOR_MIN"]),
       f"gerçekleşenden sapma ≤ %{KURAL['KOTU_YARI_MAX'] or CONFIG['KABUL_SINIRI']:.0f}"
       + kapali("KOTU_YARI_MAX", "SINIR_ICI_MIN"):
           en_cok(t["EN_KOTU"], KURAL["KOTU_YARI_MAX"]) & en_az(t["SINIR_ICI"], KURAL["SINIR_ICI_MIN"]),
       ("güncel modelden düşük hata (kapalı)" if KURAL["IYILESME_MIN"] is None
        else f"güncel modelden en az %{KURAL['IYILESME_MIN']:.0f} düşük hata"):
           t["WMAPE"] <= sinir,
   })
 
 
def sade_sec(t, sinir=np.inf):
   """En çok kuralı geçenlerden (ilk iki kural zorunlu), skoru en iyiye YAKINLIK kadar yakın olanların en sadesi."""
   k = kurallar(t, sinir)
   gecen = k.sum(axis=1).where(k.iloc[:, :2].all(axis=1), -1)
   olcut = "SAGLAM" if "SAGLAM" in t else "SKOR"
   t = t.assign(GECEN=gecen)[gecen == gecen.max()]
   t = t[t[olcut] <= t[olcut].min() + CONFIG["YAKINLIK"]]
   return t.sort_values(["GIRDI_N", olcut], kind="stable").iloc[0]
 
 
def huni(ad):
   """Kuralları sırayla geçen aday sayıları: [(kural, kalan aday)]."""
   b = MODEL_AY[ad]
   havuz = ADAY[uygun(ADAY, b)]
   gecen = kurallar(havuz, hata_siniri(VAL)).cummin(axis=1)  # bir kuralda kalan aday sonrakilere giremez
   return [(f"aday, en geç {b}. ay bilgisi", int(uygun(HAM, b, etkin=False).sum())),
           (f"her fold'da en az {MIN_GIRDI[b]} etkin girdi", len(havuz)),
           *[(k, int(v)) for k, v in gecen.sum().items()]]
 
 
SECIM = {}  # model adı → validasyonun seçtiği aday
sinir_yazisi = "kapalı" if KURAL["IYILESME_MIN"] is None else f"%{tr(hata_siniri(VAL))}"
print(f"Validasyonda güncel modelin hatası %{tr(wmape(Y[VAL], GUNCEL[VAL]))}; adaylar için üst sınır {sinir_yazisi}")
for ad, b in MODEL_AY.items():
   havuz = ADAY[uygun(ADAY, b)]
   sart(len(havuz), f"{ad} model için en az {MIN_GIRDI[b]} etkin girdili aday yok;"
        " cezayı küçültün ya da havuzu genişletin.")
   SECIM[ad] = sade_sec(havuz, hata_siniri(VAL))
   sart(SECIM[ad]["GECEN"] > 0, "Zorunlu kuralları geçen aday yok; havuzu ya da dönemleri genişletin.")
   print(f"\n{ad} model")
   for kural, n in huni(ad):
       print(f"   {binlik(n):>6}  {kural}")
   if huni(ad)[-1][1] == 0:
       print(f"   UYARI: bütün kuralları geçen aday yok; seçilen aday 7 kuralın {SECIM[ad]['GECEN']} tanesini geçiyor.")
goster(pd.concat([SECIM[ad].to_frame().T.assign(MODEL=ad) for ad in MODEL_AY]).infer_objects(), ["MODEL", *SUTUN])
# 9.1 OOT kontrolü ve son karar
# Kod 14 / 38
# 9.1 OOT KONTROLÜ VE SON KARAR
def ad_yaz(m):
   """Modelin tam adı: girdiler, aile ve ceza."""
   return f"{yapi_adi(m.girdi)} ({m.aile}" + (f", ceza {tr(m.ceza, 2)})" if m.ceza else ")")
 
 
def donuk_model(b):
   """CONFIG'de sabitlenmiş model; bu ay için kayıt yoksa None."""
   kayit = CONFIG["DONUK"][MAKRO].get(b)
   return Model(*kayit) if kayit else None
 
 
KALDI_YAZISI = "KONTROLÜ GEÇEMEDİ, bu modeli kullanmayın"
MODELLER, OOT_GECTI = {}, {}  # defterin bundan sonra kullandığı modeller; OOT kontrolünün sonucu
for ad, b in MODEL_AY.items():
   secilen, donuk = Model(YAPI[SECIM[ad]["YAPI"]], SECIM[ad]["AILE"], float(SECIM[ad]["CEZA"])), donuk_model(b)
   sart(donuk or not CONFIG["DONDUR"], f"DONDUR açık ama DONUK'ta {b}. ay modeli yok.")
   MODELLER[ad] = m = donuk if CONFIG["DONDUR"] else secilen
   hata = wmape(Y[OOT], ileri(m, OOT)[OOT])
   OOT_GECTI[ad] = bool(hata <= hata_siniri(OOT)) or not CONFIG["OOT_KONTROLU"]
   print(f"{ad} model: {ad_yaz(m)}{' (sabitlenmiş)' if CONFIG['DONDUR'] else ''}")
   print(f"   OOT hatası %{tr(hata)}, güncel model %{tr(wmape(Y[OOT], GUNCEL[OOT]))} →"
         f" {'kontrol kapalı' if not CONFIG['OOT_KONTROLU'] else 'kontrolü geçti' if OOT_GECTI[ad] else KALDI_YAZISI}")
   if donuk:
       print("   28.12.2026'da sabitlenen modelle", "aynı" if secilen == donuk else f"farklı: {ad_yaz(donuk)}")
# 10 - Formüller
# Kod 15 / 38
# 10 - FORMÜLLER
def katsayilar(model, egitim):
   """Dönen: (sabit, {girdi: katsayı}, {girdi: pay %}); 90_12 yüzde, öncüller yüzde, metrik ve faiz kendi biriminde."""
   sabit, k, standart = (v[0] for v in ogren(model, girdi_hazirla(model, kohortlar), Y, egitim))
   pay = np.abs(standart) / max(np.abs(standart).sum(), 1e-12) * 100
   metrik = np.array([g not in ONCUL_KODLARI for g in model.girdi])  # metrik ya da ΔFaiz: kendi biriminde
   if CONFIG["LOG_DONUSUM"]:  # çarpımlı formül: katsayılar üs olur
       return 100 * np.exp(sabit) / 100 ** k[~metrik].sum(), dict(zip(model.girdi, k)), dict(zip(model.girdi, pay))
   return sabit * 100, dict(zip(model.girdi, k * np.where(metrik, 100, 1))), dict(zip(model.girdi, pay))
 
 
def katsayi_yaz(v):
   """Katsayının yazılışı; 0,01'den küçük olanlar sıfır görünmesin diye 5 haneyle."""
   return tr(v, 3 if abs(v) >= 0.01 or v == 0 else 5)
 
 
def formul(model):
   """Modelin açık formülü; katsayılar sonucu belli bütün kohortlardan."""
   sabit, k, _ = katsayilar(model, OLGUN_NO)
   if CONFIG["LOG_DONUSUM"]:
       return f"90_12 = {tr(sabit, 3)}" + "".join(f" × {g}^({tr(v, 3)})" for g, v in k.items())
   return f"90_12 = {tr(sabit, 3)}" + "".join(f" {'−' if v < 0 else '+'} {katsayi_yaz(abs(v))} × {g}" for g, v in k.items())
 
 
satirlar = []
for ad, m in MODELLER.items():
   ondalik = "".join(f"; {g} ondalık: %2 = 0,02" for g in m.girdi if g.startswith(("PD", "MM"))) + "; ΔFaiz puan" * MAKRO
   print(f"{ad} model ({m.aile}) | {formul(m)}   (öncüller yüzde{ondalik})")
   for fold in [*FOLDLAR, None]:
       sabit, k, pay = katsayilar(m, OLGUN_NO if fold is None else bilinen(fold[0], model_ayi(m)))
       satirlar.append({
           "MODEL": ad, "TAHMİN EDİLEN": "bugünkü formül" if fold is None else aralik(fold), "SABİT": tr(sabit, 3),
           "KATSAYILAR": " | ".join(f"{g}: {katsayi_yaz(v)}" for g, v in k.items()),
           "PAYLAR": " | ".join(f"{g}: %{tr(v, 0)}" for g, v in pay.items())
       })
tablo(pd.DataFrame(satirlar))
# 11 - Performans ve güncel modelle kıyas
# Kod 16 / 38
# 11 - PERFORMANS VE GÜNCEL MODELLE KIYAS
WF = {ad: val_oot_tahmin(m) for ad, m in MODELLER.items()}
DONEMLER = {"Validasyon": VAL, "OOT": OOT, "Val. + OOT": VO}
PF_KOLON = ("WMAPE", "MAKS", "SINIR_ICI", "SAPMA", "YON1", "KOR1", "YON3", "KOR3", "D1W")
 
 
def donus_yaz(p, s):
   """'bilinen dönüş / toplam dönüş' yazısı."""
   return "{}/{}".format(*donus_noktasi(p, s))
 
 
def perf_tablosu(seriler):
   """Tahmin serilerinin (ad → seri) dönem dönem ölçüleri."""
   return pd.DataFrame([{
       "DÖNEM": donem, "MODEL": ad, "N": len(s), **{k: olc(p, s).get(k, np.nan) for k in PF_KOLON},
       "DÖNÜŞ": donus_yaz(p, s), "YÜKSEK TAHMİN": f"{int((p[s] > Y[s]).sum())}/{len(s)}"
   } for donem, s in DONEMLER.items() for ad, p in seriler.items()])
 
 
def naif_tahmin(b, son=6):
   """Her kohortun kendi tahmin gününde sonucu belli son 6 kohortun ortalaması."""
   p = np.full(len(kohortlar), np.nan)
   for k in VO:
       p[k] = Y[bilinen(k, b)[-son:]].mean()
   return p
 
 
NAIF = {ad: naif_tahmin(model_ayi(m)) for ad, m in MODELLER.items()}
SERILER = {**WF, "Güncel": GUNCEL}
tablo(perf_tablosu({**SERILER, **{f"Naif ({ad})": p for ad, p in NAIF.items()}}), sayi(PF_KOLON), "-")
 
 
def zaman(s):
   """Satır numaralarından tarih (grafik ekseni için)."""
   return kohortlar["AY"].iloc[s].dt.to_timestamp()
 
 
fig, ax = plt.subplots(figsize=(16, 5))
yarim_ay = pd.Timedelta(days=15)
ax.axvspan(zaman(OOT).iloc[0] - yarim_ay, zaman(OOT).iloc[-1] + yarim_ay, color=RENK["OOT"], lw=0)
ax.plot(zaman(OLGUN_NO), Y[OLGUN_NO] * 100, color=RENK["GERCEK"], lw=2.6, marker="o", ms=4, label="Gerçekleşen")
for ad, p in WF.items():
   ax.plot(zaman(VO), p[VO] * 100, color=RENK[ad], lw=2, marker="o", ms=3, label=f"{ad} model")
ax.plot(zaman(VO), GUNCEL[VO] * 100, color=RENK["GUNCEL"], lw=1.6, ls="--", label="Güncel model")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"%{tr(v)}"))
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.set_ylim(0, None)
ax.set_title("Gerçekleşen ve walk-forward tahminler (gölgeli: OOT)", loc="left", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower left", frameon=False)
plt.tight_layout()
plt.show()
 
# Kohort kohort tahmin ve fark
HATA = pd.DataFrame({
   "KOHORT": DONEM[VO], "BÖLGE": np.where(np.isin(VO, OOT), "OOT", "Val."), "GERÇEKLEŞEN": Y[VO] * 100,
   **{ad: p[VO] * 100 for ad, p in SERILER.items()},
   **{f"{ad} fark %": (p[VO] / Y[VO] - 1) * 100 for ad, p in SERILER.items()}
})
farklar = [k for k in HATA.columns if k.endswith("fark %")]
 
 
def boya(v):
   """Kabul sınırını aşan farkı kırmızı ve kalın gösterir."""
   return f"color:{RENK['GUNCEL']};font-weight:bold" if abs(v) > CONFIG["KABUL_SINIRI"] else ""
 
 
print(f"Kohort kohort fark (kırmızı: ±%{CONFIG['KABUL_SINIRI']:.0f} dışında)")
display(HATA.style.format({**sayi(["GERÇEKLEŞEN", *SERILER], 2), **sayi(farklar, 0, True)}).map(boya, subset=farklar)
       .hide(axis="index"))
# 12 - İstatistik testleri
# Kod 17 / 38
# 12 - İSTATİSTİK TESTLERİ
def hac(y, X, gecikme):
   """Hataların birbirini izlemesine dayanıklı standart hatalı (Newey-West) regresyon."""
   return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": gecikme})
 
 
def hln_dm(fark, h):
   """Diebold-Mariano testi, Harvey-Leybourne-Newbold küçük örneklem düzeltmesiyle (iki yönlü p)."""
   n = len(fark)
   duzeltme = np.sqrt(max(n + 1 - 2 * h + h * (h - 1) / n, 0) / n)
   return 2 * stats.t.sf(abs(hac(fark, np.ones(n), h - 1).tvalues[0] * duzeltme), n - 1)
 
 
def hata_kazanci(p, s, referans):
   """Referansa göre hata kazancı (yüzde puan); artıysa p gerçekleşene daha yakındır."""
   return (np.abs(referans[s] - Y[s]) - np.abs(p[s] - Y[s])) * 100
 
 
def pesaran_timmermann(y, p):
   """Aylık yön isabeti, yönler bağımsız olsaydı beklenenden yüksek mi? (tek yönlü p)"""
   dy, dp = np.diff(y), np.diff(p)
   buyuk = np.abs(dy) > CONFIG["YON_TOLERANSI"]
   a, b, n = dy[buyuk] > 0, dp[buyuk] > 0, buyuk.sum()
   py, pp = a.mean(), b.mean()
   beklenen = py * pp + (1 - py) * (1 - pp)  # şansla beklenen isabet
   varyans = (beklenen * (1 - beklenen) / n
              - ((2 * py - 1) ** 2 * pp * (1 - pp) + (2 * pp - 1) ** 2 * py * (1 - py)) / n
              - 4 * py * pp * (1 - py) * (1 - pp) / n ** 2)
   return stats.norm.sf(((a == b).mean() - beklenen) / np.sqrt(varyans)) if varyans > 0 else 1.0
 
 
def sapma_p(e):
   """Ortalama hata sıfırdan farklı mı? (HAC, p)"""
   return hac(e, np.ones(len(e)), 6).pvalues[0]
 
 
def mincer_zarnowitz(y, p):
   """Tarafsızlık: gerçekleşen = sabit + eğim × tahmin; sabit 0, eğim 1 olmalı (HAC, p)."""
   m = hac(y, sm.add_constant(p), 6)
   return float(m.f_test((np.eye(2), np.array([0, 1]))).pvalue)
 
 
def test_degerleri(ad):
   """Bir modelin test sonuçları (puan kartı da buradan okur)."""
   y, t, ufuk = Y[VO] * 100, WF[ad][VO] * 100, OLGUNLASMA_AY - model_ayi(MODELLER[ad])
   guncele, naife = (hata_kazanci(WF[ad], VO, r) for r in (GUNCEL, NAIF[ad]))
   return {
       "iyi": guncele.mean() > 0, "iyi_naif": naife.mean() > 0,
       "dm": hln_dm(guncele, ufuk), "wil": stats.wilcoxon(guncele).pvalue, "dm_naif": hln_dm(naife, ufuk),
       "pt": pesaran_timmermann(y / 100, t / 100), "sapma": sapma_p(t - y), "mz": mincer_zarnowitz(y, t),
       "lb": acorr_ljungbox(t - y, lags=[min(6, len(y) // 2)])["lb_pvalue"].iloc[0]
   }
 
 
def test_satirlari(p):
   """Test tablosu: (test, soru, p değeri, sonuç)."""
   kanit = lambda k: "kanıt var" if k else "kanıt yok"
   sorun = lambda k: "sorun var" if k else "sorun görünmüyor"
   return [
       ("Diebold-Mariano (HLN)", "Güncel modelden iyi mi?", p["dm"], kanit(p["iyi"] and p["dm"] < 0.05)),
       ("Wilcoxon", "Güncel modelden iyi mi? (sıra)", p["wil"], kanit(p["iyi"] and p["wil"] < 0.05)),
       ("Diebold-Mariano (HLN)", "Naif tahminden iyi mi?", p["dm_naif"], kanit(p["iyi_naif"] and p["dm_naif"] < 0.05)),
       ("Pesaran-Timmermann", "Aylık yön isabeti şanstan iyi mi?", p["pt"], kanit(p["pt"] < 0.05)),
       ("Ortalama sapma (HAC)", "Sürekli yüksek ya da düşük mü?", p["sapma"], sorun(p["sapma"] < 0.05)),
       ("Mincer-Zarnowitz (HAC)", "Tahmin tarafsız mı?", p["mz"], sorun(p["mz"] < 0.05)),
       ("Ljung-Box", "Hatalar birbirini izliyor mu?", p["lb"], sorun(p["lb"] < 0.05)),
   ]
 
 
def kirmizi(*kotu):
   """Verilen yazıları tabloda kırmızı ve kalın gösterir."""
   return lambda v: f"color:{RENK['GUNCEL']};font-weight:bold" if v in kotu else ""
 
 
with warnings.catch_warnings():
   warnings.simplefilter("ignore")  # az kohortta normal yaklaşım uyarıları
   TEST_P = {ad: test_degerleri(ad) for ad in MODELLER}
TEST = pd.DataFrame([{"MODEL": ad, "TEST": a, "SORU": s, "p": p_yaz(p), "SONUÇ": c}
                    for ad in MODELLER for a, s, p, c in test_satirlari(TEST_P[ad])])
display(TEST.style.map(kirmizi("sorun var", "kanıt yok")).hide(axis="index"))
# 13 - Veri sızıntısı ve aşırı uyum testleri
# Kod 18 / 38
# 13 - SIZINTI VE AŞIRI UYUM TESTLERİ
def en_buyuk_fark(p, q):
   """İki tahmin arasındaki en büyük fark. Biri boşken öteki doluysa sonsuz döner; boş değer sızıntıyı gizleyemez."""
   p, q = np.asarray(p, float), np.asarray(q, float)
   dolu = ~np.isnan(p) & ~np.isnan(q)
   if (np.isnan(p) != np.isnan(q)).any() or not dolu.any():
       return np.inf
   return float(np.abs(p - q)[dolu].max())
 
 
def gelecek_boz(tahmin_gunu, rng):
   """Tahmin gününde bilinmeyen her değeri (hedef, öncül, metrik, faiz) rastgele sayıyla değiştirir."""
   veri = kohortlar.copy()
   gec = (veri["HEDEF_ERISIM"] >= tahmin_gunu).to_numpy()
   veri.loc[gec, HEDEF] = rng.uniform(0.001, 0.2, gec.sum())
   for k in ONCUL_KODLARI:
       gec = (veri["AY"] + oncul_ay(k) >= tahmin_gunu).to_numpy()
       veri.loc[gec, kolon_adi(k)] = rng.uniform(0.001, 0.2, gec.sum())
   gec = (veri["AY"] >= tahmin_gunu).to_numpy()  # başvuru metrikleri: henüz açılmamış kohortlar
   for k in METRIK_KOLONLARI:
       veri.loc[gec, k] *= rng.uniform(0.5, 2, gec.sum())
   faiz, gec = FAIZ.copy(), FAIZ.index >= tahmin_gunu
   if MAKRO:
       faiz[gec] = rng.uniform(5, 90, gec.sum())
   return faiz_ekle(veri, faiz)
 
 
def sizinti_testi(model, tekrar=10, **secenek):
   """Gelecek bozulunca tahmin değişiyor mu? Dönen: en büyük tahmin farkı (0 olmalı)."""
   rng, fark = rastgele(), 0
   for k in VO:
       temiz = ileri(model, [k], **secenek)[k]
       for _ in range(tekrar):
           bozuk = gelecek_boz(kohortlar["AY"].iloc[k] + model_ayi(model) + 1, rng)
           fark = max(fark, en_buyuk_fark(temiz, ileri(model, [k], veri=bozuk, **secenek)[k]))
   return fark
 
 
def sizintili_egitim(kohort_no, b, veri):
   """Bilerek yanlış: boşluğu yok sayar, sonucu henüz bilinmeyen kohortları da eğitime alır."""
   return np.arange(kohort_no)
 
 
SIZINTI = {ad: sizinti_testi(m) for ad, m in MODELLER.items()}
KONTROL = sizinti_testi(MODELLER[ERKEN], 3, egitim_sec=sizintili_egitim)
for ad, fark in SIZINTI.items():
   print(f"{ad} model: gelecek bozulunca en büyük tahmin farkı {fark:.0e} →"
         f" {'sızıntı yok' if fark == 0 else 'SIZINTI VAR'}")
print(f"Kontrol (bilerek sızıntılı eğitim): fark {KONTROL:.1e} → test {'çalışıyor' if KONTROL > 0 else 'ÇALIŞMIYOR'}")
 
# OOT'nin bütün değerleri bozulur, arama baştan yapılır
oot_bozuk, rng = kohortlar.copy(), rastgele()
for k in [HEDEF, *ONCUL_KOLONLARI, *METRIK_KOLONLARI, *FAIZ_KOLONLARI]:
   oot_bozuk.loc[OOT, k] *= rng.uniform(0.2, 5, len(OOT))
yeniden, sinir = tara(GRUPLAR, oot_bozuk)[0], hata_siniri(VAL)
OOT_FARK = max(en_buyuk_fark(yeniden["SKOR"], HAM["SKOR"]),
              float((kurallar(yeniden, sinir) != kurallar(HAM, sinir)).to_numpy().sum()))
print(f"OOT bozulunca {binlik(len(HAM))} adayın skorundaki en büyük fark {OOT_FARK:.0e} →"
     f" {'seçim OOT bilgisini kullanmıyor' if OOT_FARK == 0 else 'OOT SEÇİME SIZIYOR'}\n")
 
 
def p_degeri(iyi, n):
   """Rastgele sınamada p değeri: gerçek kadar iyi çıkan deneme payı (+1 düzeltmesiyle)."""
   return (iyi + 1) / (n + 1)
 
 
KARISTIRMA, rng = {}, rastgele()
for ad, m in MODELLER.items():
   sonuc = []
   for _ in range(CONFIG["TEKRAR"]):
       veri = kohortlar.copy()
       veri.loc[OLGUN_NO, HEDEF] = rng.permutation(Y[OLGUN_NO])
       sonuc.append(wmape(veri[HEDEF].to_numpy(float)[VAL], ileri(m, VAL, veri=veri)[VAL]))
   gercek = olc(WF[ad], VAL)["WMAPE"]
   iyi = sum(s <= gercek for s in sonuc)
   KARISTIRMA[ad] = p_degeri(iyi, len(sonuc))
   print(f"{ad} model: hedef karıştırılınca hata ortalama %{tr(np.mean(sonuc))} (gerçekte %{tr(gercek)});"
         f" gerçekten iyi çıkan {iyi}/{len(sonuc)}")
 
 
def aktif_sayisi(m, veri=None):
   """Her adayın, validasyon fold'larında ve bütün geliştirme döneminde sıfır olmayan en az katsayı (faiz hariç)."""
   veri = kohortlar if veri is None else veri
   if L1_PAYI[m.aile] == 0:  # yalnız Lasso ve ElasticNet katsayı sıfırlar
       return np.full(len(m.girdi), len(faizsiz(m.girdi[0])))
   X, y = girdi_hazirla(m, veri), veri[HEDEF].to_numpy(float)
   egitimler = [*(bilinen(f[0], model_ayi(m), veri) for f in foldlar(VAL)), GEL]
   n = len(faizsiz(m.girdi[0]))
   return np.min([(np.abs(ogren(m, X, y, e)[2][:, :n]) > 1e-9).sum(axis=1) for e in egitimler], axis=0)
 
 
def en_iyi_skor(veri=None):
   """Aramanın tamamını yapar; her model için ulaşılan en iyi skor."""
   t = tara(GRUPLAR, veri, yalniz_skor=True)[0]
   t["AKTIF"] = np.concatenate([aktif_sayisi(m, veri) for m in GRUPLAR])
   return {ad: t.loc[uygun(t, b), "SKOR"].min() for ad, b in MODEL_AY.items()}
 
 
def sahte_girdi(rng):
   """Bütün girdiler aynı miktarda zamanda kaydırılır (hedefle bağları kopar), öncüllere %3 rastgele oynama eklenir."""
   veri = kohortlar.copy()
   kay = int(rng.integers(5, len(OLGUN_NO) - 5))
   for k in [*ONCUL_KOLONLARI, *METRIK_KOLONLARI, *FAIZ_KOLONLARI]:
       gurultu = np.exp(rng.normal(0, 0.03, len(OLGUN_NO))) if k in ONCUL_KOLONLARI else 1
       veri.loc[OLGUN_NO, k] = np.roll(kohortlar[k].to_numpy(float)[OLGUN_NO], kay) * gurultu
   return veri
 
 
SAHTE_P, rng = {}, rastgele()
gercek = en_iyi_skor()
sahte = pd.DataFrame([en_iyi_skor(sahte_girdi(rng)) for _ in range(CONFIG["SAHTE_ARAMA"])])
for ad in MODELLER:
   ulasan = int((sahte[ad] <= gercek[ad]).sum())
   SAHTE_P[ad] = p_degeri(ulasan, len(sahte))
   print(f"{ad} model: gerçek veride en iyi skor {tr(gercek[ad])} | sahte girdilerle en iyi {tr(sahte[ad].min())},"
         f" ortanca {tr(sahte[ad].median())} | gerçeğe ulaşan {ulasan}/{len(sahte)}")
# 13.1 Sürecin yeniden oynatılması
# Kod 19 / 38
# 13.1 SÜRECİN YENİDEN OYNATILMASI: seçim ve katsayılar yalnız o gün bilinenle
def o_gun_sec(e, b, veri):
   """Bölüm 9'un seçimi, yalnız verilen kohortlarla (komşu düzen ve güncel model kıyası olmadan)."""
   gruplar = [m for m in GRUPLAR if model_ayi(m) <= b and len(faizsiz(m.girdi[0])) <= MAX_GIRDI[b]]
   t = tara(gruplar, veri, satirlar=e, gelistirme=e, blok=True)[0]
   t = t[uygun(t, b)]
   s = sade_sec(t) if len(t) else None
   if s is None or s["GECEN"] < 0:  # o gün zorunlu kuralları geçen aday yok
       return None
   return Model(YAPI[s["YAPI"]], s["AILE"], float(s["CEZA"]))
 
 
def zamaninda_secim(b, boz=None, sizdir=False):
   """Süreci zaman içinde yeniden oynatır. Dönen: (tahminler, seçim kaydı).
   boz: rastgele sayı üreteci verilirse gelecek her fold'da bozulur | sizdir: seçim bilerek geleceğe bakar."""
   p, kayit = np.full(len(kohortlar), np.nan), []
   girdiler = [*[kolon_adi(k) for k in [*ONCUL_KODLARI, *FAIZ_KODLARI] if oncul_ay(k) <= b], *METRIK_KOLONLARI]
   for fold in FOLDLAR:
       veri = kohortlar if boz is None else gelecek_boz(kohortlar["AY"].iloc[fold[0]] + b + 1, boz)
       if boz is not None:  # fold'un sonraki kohortları kendi gününde, kendi girdisiyle tahmin edilir
           veri.loc[fold[1:], girdiler] = kohortlar.loc[fold[1:], girdiler]
       e = bilinen(fold[0], b, veri)
       if len(e) < max(CONFIG["MIN_TREND_KOHORT"], CONFIG["BLOK_AY"] + CONFIG["BLOK_MIN_TRAIN"]):  # seçime yetmez
           continue
       m = o_gun_sec(np.r_[e, fold] if sizdir else e, b, veri)
       if m is None:
           continue
       p[fold] = ileri(m, fold, veri=veri)[fold]
       kayit.append({"FOLD": aralik(fold), "BİLİNEN KOHORT": len(e), "O GÜN SEÇİLEN": ad_yaz(m)})
   return p, pd.DataFrame(kayit)
 
 
SIZINTI_SECIM = {}  # seçim dahil geleceği bozma farkı (0 olmalı)
OYNATMA = {}  # hatalar: (o günkü seçim, seçilen model, güncel model)
for ad, b in MODEL_AY.items():
   p, kayit = zamaninda_secim(b)
   secilen_fold = [k for k in FOLDLAR if np.isfinite(p[k]).all()]
   for isim, q in (("O GÜNKÜ SEÇİMİN HATASI %", p), ("SEÇİLEN MODELİN HATASI %", WF[ad]),
                   ("GÜNCEL MODELİN HATASI %", GUNCEL)):
       kayit[isim] = [wmape(Y[k], q[k]) for k in secilen_fold]
   sart(secilen_fold, f"{ad} model hiçbir fold'da yeniden seçilemedi; havuzu ya da eğitimi genişletin.")
   print(f"{ad} model")
   tablo(kayit, sayi(kayit.columns[3:]))
   s = np.concatenate(secilen_fold)
   OYNATMA[ad] = [wmape(Y[s], q[s]) for q in (p, WF[ad], GUNCEL)]
   print("  toplam: o günkü seçim %{} | seçilen model %{} | güncel model %{}".format(*map(tr, OYNATMA[ad])))
   rng = rastgele()
   SIZINTI_SECIM[ad] = max(en_buyuk_fark(zamaninda_secim(b, rng)[0], p) for _ in range(3))
   print(f"  gelecek bozulunca seçim ve tahmin farkı {SIZINTI_SECIM[ad]:.0e} →"
         f" {'sızıntı yok' if SIZINTI_SECIM[ad] == 0 else 'SIZINTI VAR'}\n")
 
rng = rastgele()
KONTROL_SECIM = en_buyuk_fark(*(zamaninda_secim(MODEL_AY[ERKEN], boz, sizdir=True)[0] for boz in (None, rng)))
print(f"Kontrol (seçim bilerek geleceğe baksaydı): "
     f"{f'fark {KONTROL_SECIM:.1e}' if np.isfinite(KONTROL_SECIM) else 'seçim tamamen değişti'} →"
     f" test {'çalışıyor' if KONTROL_SECIM > 0 else 'ÇALIŞMIYOR'}")
# 14 - Duyarlılık ve seçimin kararlılığı
# Kod 20 / 38
# 14 - DUYARLILIK VE SEÇİMİN KARARLILIĞI
def ilk_3_haric(k, b, veri=None):
   """Eğitim kohortları, ilk 3 kohort atılmış hâliyle."""
   e = bilinen(k, b, veri)
   return e[e >= 3]
 
 
def dene(ad, etiket, model, **secenek):
   """Bir ayar değişince validasyon ve OOT hatası (tahmin edilebilen aynı kohortlarda seçilen modelle yan yana)."""
   p, p_oot = ileri(model, VAL, **secenek), ileri(model, OOT, **secenek)
   s = VAL[np.isfinite(p[VAL])]
   return {"MODEL": ad, "DENEME": etiket, "VAL. KOHORT": len(s), "VAL. HATASI": wmape(Y[s], p[s]),
           "SEÇİLEN MODEL, AYNI KOHORTLAR": wmape(Y[s], WF[ad][s]), "OOT HATASI": wmape(Y[OOT], p_oot[OOT])}
 
 
DIGER_PENCERELER = {  # duyarlılıkta denenen faiz pencereleri: yazılışı → o pencereyle kurulan kohort tablosu
   f"faiz penceresi {' ve '.join(map(str, w))} ay": faiz_ekle(kohortlar.copy(), pencere=w)
   for w in CONFIG["FAIZ_PENCERE_DENEME"] if MAKRO and w != CONFIG["FAIZ_PENCERE"]}
satirlar = []
for ad, m in MODELLER.items():
   satirlar.append(dene(ad, "seçilen model", m))
   satirlar += [dene(ad, yazi, m, veri=veri) for yazi, veri in DIGER_PENCERELER.items()]
   satirlar += [dene(ad, f"{k} aylık fold", m, fold_ay=k) for k in range(1, 7) if k != FOLD_AY]
   satirlar.append(dene(ad, "ilk 3 ay eğitimden atılırsa", m, egitim_sec=ilk_3_haric))
   satirlar += [dene(ad, f"ceza {tr(c, 2)}", m._replace(ceza=c)) for c in CONFIG["CEZALAR"] if m.ceza and c != m.ceza]
   if m.ceza:
       satirlar.append(dene(ad, "aynı girdiler, doğrusal regresyon", m._replace(aile="Doğrusal", ceza=0.0)))
tablo(pd.DataFrame(satirlar), sayi(("VAL. HATASI", "SEÇİLEN MODEL, AYNI KOHORTLAR", "OOT HATASI")), "-")
 
 
def duzen_denemesi():
   """Seçilen modeller sabit; başlangıç × fold × OOT uzunluğunun bütün birleşimlerinde OOT hatası."""
   simdi = {**CONFIG, "FOLD_AY": FOLD_AY}
   d = {k: sorted({*v, simdi[k]}) for k, v in CONFIG["DUZEN_DENEME"].items()}  # şu anki düzen de eklenir
   satirlar = []
   for baslangic in d["BASLANGIC"]:
       veri = kohort_tablosu(baslangic)
       y = veri[HEDEF].to_numpy(float)
       g = np.array([guncel_oran.get(k, np.nan) for k in veri["DONEM_1"]])
       for n in d["OOT_AY"]:
           oot = np.flatnonzero(veri["OLGUN"])[-n:]
           for f in d["FOLD_AY"]:
               hata = {ad: wmape(y[oot], ileri(m, oot, f, veri)[oot])
                       for ad, m in MODELLER.items()}
               satirlar.append({"BASLANGIC": baslangic, "FOLD_AY": f, "OOT_AY": n, "GUNCEL": wmape(y[oot], g[oot]),
                                **hata})
   t = pd.DataFrame(satirlar).dropna()  # eğitimi yetmeyen birleşim sayılmaz
   for ad in MODELLER:
       t[f"{ad} kazanç"] = (1 - t[ad] / t["GUNCEL"]) * 100  # güncel modele göre yüzde kaç düşük hata
   return t
 
 
DUZEN = duzen_denemesi()
hedef_kazanc = KURAL["IYILESME_MIN"] or 0
DUZEN_IYI = {ad: int((DUZEN[f"{ad} kazanç"] >= hedef_kazanc).sum()) for ad in MODELLER}  # yeterince iyi olan düzen sayısı
print(f"\n{len(DUZEN)} düzen birleşiminde OOT hatası")
tablo(pd.DataFrame([{
   "MODEL": ad, f"GÜNCEL MODELDEN EN AZ %{hedef_kazanc:.0f} İYİ": f"{DUZEN_IYI[ad]} / {len(DUZEN)}",
   "OOT HATASI, ORTANCA": DUZEN[ad].median(), "EN KÖTÜ DÜZENDE": DUZEN[ad].max()
} for ad in MODELLER]), sayi(("OOT HATASI, ORTANCA", "EN KÖTÜ DÜZENDE")))
 
 
def duyarlilik(model):
   """Ayar değişince WMAPE kaç puan artıyor? {ayar: artış}; puan kartı en büyüğünü alır."""
   p0, q0 = ileri(model, VAL), blok_cv(model, GEL)
 
   def artis(p, temel, s):
       """Aynı kohortlarda hata artışı (yalnız tahmin edilebilenlerde)."""
       s = s[np.isfinite(p[s]) & np.isfinite(temel[s])]
       return wmape(Y[s], p[s]) - wmape(Y[s], temel[s]) if len(s) else 0.0
 
   diger_fold = 2 if FOLD_AY != 2 else 1
   return {
       f"{diger_fold} aylık fold": max(artis(ileri(model, VAL, diger_fold), p0, VAL),
                                       artis(blok_cv(model, GEL, 1), q0, GEL)),
       "ilk 3 ay eğitimden atılırsa": artis(ileri(model, VAL, egitim_sec=ilk_3_haric), p0, VAL),
       "blok CV'de 3 ay ambargo": artis(blok_cv(model, GEL, ambargo=3), q0, GEL),
       **{yazi: artis(ileri(model, VAL, veri=veri), p0, VAL) for yazi, veri in DIGER_PENCERELER.items()}
   }
 
 
def secim_kararliligi(b):
   """Skor ağırlıkları oynatılır, validasyondan bir blok atılır, seçim yinelenir. Dönen: kazananların payı (%)."""
   rng, say = rastgele(), Counter()
   w0 = np.array(list(CONFIG["AGIRLIK"].values()))
   sec = (uygun(HAM, b) & kurallar(HAM).iloc[:, :2].all(axis=1)).to_numpy()
   t, bloklar = HAM.loc[sec].drop(columns="SAGLAM"), foldlar(VAL, CONFIG["BLOK_AY"])
   for _ in range(CONFIG["TEKRAR"]):
       w = rng.dirichlet(np.maximum(w0, 1e-6) * 20)  # büyük çarpan = ağırlıklar az oynar
       kalan = np.setdiff1d(VAL, bloklar[rng.integers(len(bloklar))])
       x = olc(P_VAL[sec], kalan, trend=True)
       x["SKOR"] = sum(a * x[k] for a, k in zip(w, CONFIG["AGIRLIK"]))
       yeni = t.assign(**{k: x[k] for k in ("SKOR", "WMAPE", "EN_KOTU", "SINIR_ICI", "YON1", "KOR1")})
       say[sade_sec(yeni, hata_siniri(kalan))["YAPI"]] += 1
   return pd.Series(say).sort_values(ascending=False) / CONFIG["TEKRAR"] * 100
 
 
DUYARLILIK = {ad: duyarlilik(m) for ad, m in MODELLER.items()}
KARARLILIK = {ad: secim_kararliligi(b) for ad, b in MODEL_AY.items()}
print(f"\nAğırlıklar ve kohortlar {CONFIG['TEKRAR']} kez oynatılınca en çok kazanan yapılar")
for ad, s in KARARLILIK.items():
   print(f"  {ad} model:", " | ".join(f"{a} %{v:.0f}" for a, v in s.head(4).items()))
# 14.1 Faizin katkısı gerçek mi?
# Kod 21 / 38
# 14.1 FAİZİN KATKISI
def sahte_faiz(rng, blok=6):
   """Politika faizinin aylık değişimleri bloklar hâlinde yeniden örneklenir; yönü de rastgele çevrilir."""
   degisim = np.diff(FAIZ.to_numpy())
   baslar = rng.integers(0, len(degisim) - blok + 1, len(degisim) // blok + 1)
   yol = np.concatenate([degisim[i:i + blok] for i in baslar])[:len(degisim)] * rng.choice([-1, 1])
   return pd.Series(FAIZ.iloc[0] + np.r_[0, np.cumsum(yol)], index=FAIZ.index)
 
 
FAIZSIZ, FAIZ_P = {}, {}  # aynı girdilerin faizsiz tahmini; sahte faiz testinin p değeri
satirlar = []
for ad, m in MODELLER.items() if MAKRO else ():
   p, rng = WF[ad], rastgele()
   q = FAIZSIZ[ad] = val_oot_tahmin(m._replace(girdi=faizsiz(m.girdi)))
   gercek = wmape(Y[VAL], p[VAL])
   iyi = sum(wmape(Y[VAL], ileri(m, VAL, veri=faiz_ekle(kohortlar.copy(), sahte_faiz(rng)))[VAL]) <= gercek
             for _ in range(CONFIG["TEKRAR"]))
   FAIZ_P[ad] = p_degeri(iyi, CONFIG["TEKRAR"])
   satirlar.append({
       "MODEL": ad, "VAL. HATASI faizsiz → faizli": f"%{tr(wmape(Y[VAL], q[VAL]))} → %{tr(gercek)}",
       "OOT HATASI faizsiz → faizli": f"%{tr(wmape(Y[OOT], q[OOT]))} → %{tr(wmape(Y[OOT], p[OOT]))}",
       "FAİZLİ DAHA YAKIN": f"{int((np.abs(p[VO] - Y[VO]) < np.abs(q[VO] - Y[VO])).sum())}/{len(VO)}",
       "FAİZİN PAYI": f"%{tr(list(katsayilar(m, OLGUN_NO)[2].values())[-1], 0)}",
       "GERÇEKTEN İYİ ÇIKAN SAHTE FAİZ": f"{iyi}/{CONFIG['TEKRAR']}", "SAHTE FAİZ p": p_yaz(FAIZ_P[ad])
   })
if MAKRO:
   tablo(pd.DataFrame(satirlar))
else:
   print("MAKRO kapalı; bu bölüm atlandı.")
# 15 - Puan kartı (100 üzerinden)
# Kod 22 / 38
# 15 - PUAN KARTI
def puan_payi(deger, tam, sifir, tur):
   """Alınan puanın payı (0-1). Doğrusal: iki sınır arası orantılı. Basamak: tam sınırda 1, sıfır sınırında 0,5."""
   if tur == "doğrusal":
       return float(np.clip((deger - sifir) / (tam - sifir), 0, 1))
   yon = 1 if tam > sifir else -1  # sınır yukarıdaysa büyük değer, aşağıdaysa küçük değer iyidir
   return 1.0 if yon * deger >= yon * tam else 0.5 if yon * deger >= yon * sifir else 0.0
 
 
def kart_degerleri(ad):
   """Puan kartındaki her ölçünün değeri."""
   model, p = MODELLER[ad], WF[ad]
   val, oot, hepsi = (olc(p, s, trend=True) for s in (VAL, OOT, VO))
   test = TEST_P[ad]
   ortalama = np.full(len(kohortlar), np.nan)  # en yalın tahmin: o gün bilinen kohortların ortalaması
   for fold in FOLDLAR:
       ortalama[fold] = Y[bilinen(fold[0], model_ayi(model))].mean()
   bilinen_donus, donus_n = donus_noktasi(p, VO)
   return {
       "Validasyon WMAPE": val["WMAPE"],
       "OOT WMAPE": oot["WMAPE"],
       "Validasyonun kötü yarısının WMAPE'si": val["EN_KOTU"],
       "Kabul sınırı içinde kalan kohort (%)": hepsi["SINIR_ICI"],
       "Blok CV WMAPE": olc(blok_cv(model, GEL), GEL)["WMAPE"],
       "Dönüş noktası isabeti (%)": 100 * bilinen_donus / max(donus_n, 1),
       "1 aylık yön isabeti (%)": hepsi["YON1"],
       "3 aylık yön isabeti (%)": hepsi["YON3"],
       "1 aylık değişim korelasyonu": hepsi["KOR1"],
       "3 aylık değişim korelasyonu": hepsi["KOR3"],
       "Aylık değişim hatası (D1W)": hepsi["D1W"],
       "Oynaklık farkı": hepsi["OYNAKLIK_FARKI"],
       "Validasyonda iyileşme (%)": 100 * (1 - val["WMAPE"] / wmape(Y[VAL], GUNCEL[VAL])),
       "OOT'de iyileşme (%)": 100 * (1 - oot["WMAPE"] / wmape(Y[OOT], GUNCEL[OOT])),
       "Diebold-Mariano p": test["dm"] if test["iyi"] else 1.0,  # güncel modelden kötüyse puan yok
       "Pesaran-Timmermann p": test["pt"],
       "Beceri: bilinen kohort ortalamasına karşı":
           1 - ((p[VO] - Y[VO]) ** 2).sum() / ((ortalama[VO] - Y[VO]) ** 2).sum(),
       "Ortalama sapma p": test["sapma"],
       "Mincer-Zarnowitz p": test["mz"],
       "Hedef karıştırma p": KARISTIRMA[ad],
       "Sahte girdilerle arama p": SAHTE_P[ad],
       "Seçim kararlılığı (%)": KARARLILIK[ad].get(yapi_adi(model.girdi), 0),
       "Duyarlılık: en büyük artış (puan)": max(DUYARLILIK[ad].values()),
       "OOT − validasyon farkı (puan)": oot["WMAPE"] - val["WMAPE"],
   }
 
 
def on_kosullar(ad, m):
   """Ön koşullar: biri bile sağlanmazsa model geçemez."""
   katsayi, n = ogren(m, girdi_hazirla(m, kohortlar), Y, OLGUN_NO)[1][0], len(faizsiz(m.girdi))  # n: faiz hariç
   return {
       "Geleceği bozma farkı 0": SIZINTI[ad] == 0 and SIZINTI_SECIM[ad] == 0,
       "Test bilerek konan sızıntıyı yakalıyor": min(KONTROL, KONTROL_SECIM) > 0,
       "OOT bozulunca seçim değişmiyor": OOT_FARK == 0,
       "90+ girdi yok": not any("_90_" in kolon_adi(g) for g in m.girdi),
       f"En az {girdi_siniri_yaz(MIN_GIRDI)} etkin girdi": (np.abs(katsayi[:n]) > 1e-9).sum() >= MIN_GIRDI[MODEL_AY[ad]],
       "Katsayı yönleri doğru": all(k * BEKLENEN_YON.get(g, 0) >= 0 for g, k in zip(m.girdi, katsayi)),
   }
 
 
def kart_yaz(ad_olcu, v):
   """Ölçü değerinin yazımı."""
   return p_yaz(v) if ad_olcu.endswith(" p") else tr(v, 2 if ad_olcu.startswith("Beceri") else 1)
 
 
KART = pd.DataFrame(PUAN_KARTI, columns=["GRUP", "ÖLÇÜ", "AĞIRLIK", "TAM PUAN", "SIFIR PUAN", "TÜR"])
KOSUL = pd.DataFrame({ad: on_kosullar(ad, m) for ad, m in MODELLER.items()})
for ad in MODELLER:
   deger = kart_degerleri(ad)
   sart(set(KART["ÖLÇÜ"]) <= set(deger), f"PUAN_KARTI'nda tanınmayan ölçü: {set(KART['ÖLÇÜ']) - set(deger)}")
   KART[ad] = [kart_yaz(k, deger[k]) for k in KART["ÖLÇÜ"]]
   KART[f"{ad} puan"] = [s.AĞIRLIK * puan_payi(deger[s.ÖLÇÜ], *s[4:7]) for s in KART.itertuples()]
puan_kolonlari = [f"{ad} puan" for ad in MODELLER]
PUAN = {ad: KART[f"{ad} puan"].sum() for ad in MODELLER}
GECTI = {ad: bool(PUAN[ad] >= CONFIG["GECME_NOTU"] and KOSUL[ad].all()) for ad in MODELLER}
 
print("Ön koşullar")
display(KOSUL.replace({True: "tamam", False: "KALDI"}))
sinir_yaz = lambda v: tr(v, 2) if 0 < abs(v) < 1 else tr(v, 0)
tablo(KART, {**sayi(puan_kolonlari), "TAM PUAN": sinir_yaz, "SIFIR PUAN": sinir_yaz})
display(KART.groupby("GRUP", sort=False)[["AĞIRLIK", *puan_kolonlari]].sum().style.format(sayi(puan_kolonlari)))
for ad in MODELLER:
   print(f"{ad} model: {tr(PUAN[ad])} / 100 → {'GEÇTİ' if GECTI[ad] else 'KALDI'}"
         f" (geçme notu {CONFIG['GECME_NOTU']})")
# 16 - Gelecek tahmini ve izleme
# Kod 23 / 38
# 16 - GELECEK TAHMİNİ VE İZLEME
def hata_bandi(model, e):
   """%80 tahmin bandı, çarpan olarak (alt, üst). √(1 + 1/n) ve t dağılımı küçük örnek payıdır."""
   p = blok_cv(model, e, 1)[e]
   if (p <= 0).any():  # sıfır ya da eksi tahminle bant kurulamaz
       return np.nan, np.nan
   hata = np.log(Y[e] / p)
   n = len(e)
   genislik = stats.t.ppf(0.90, n - 1) * hata.std(ddof=1) * np.sqrt(1 + 1 / n)
   return float(np.exp(-genislik)), float(np.exp(genislik))
 
 
def bant_kapsamasi(ad):
   """Bant geçmişte ne kadar tuttu? Her fold'da bant yalnız o gün bilinenle kurulur. Dönen: (tutan, toplam)."""
   m, icinde = MODELLER[ad], {}
   for fold in FOLDLAR:
       alt, ust = hata_bandi(m, bilinen(fold[0], model_ayi(m)))
       if np.isfinite(alt):
           icinde.update({k: alt <= Y[k] / WF[ad][k] <= ust for k in fold})
   return sum(icinde.values()), len(icinde)
 
 
def aralik_disi(model, satirlar):
   """Her kohort için, eğitimde görülen aralığın dışında kalan girdiler."""
   degerler = {k: kohortlar[kolon_adi(k)].to_numpy(float) for k in dict.fromkeys(model.girdi)}
   return [[g for g, v in degerler.items() if v[k] > v[OLGUN_NO].max() or v[k] < v[OLGUN_NO].min()] for k in satirlar]
 
 
# Tahmin edilecek kohortlar: erken modelin girdileri hazır, sonucu henüz belli değil
erken_girdiler = [kolon_adi(k) for k in MODELLER[ERKEN].girdi]
TAHMIN_NO = np.flatnonzero(~kohortlar["OLGUN"] & kohortlar[erken_girdiler].notna().all(axis=1))
BIRIKEN = kohortlar["BIRIKEN"].to_numpy(float) * 100
GELECEK, BANT = {}, {}  # model adı → tahminler (%) ve bant çarpanları
TAHMIN = pd.DataFrame({"KOHORT": DONEM[TAHMIN_NO], "GÖZLENEN AY": kohortlar["GOZLENEN_AY"].iloc[TAHMIN_NO].to_numpy()})
for ad, m in MODELLER.items():
   p = tahmin_et(m, girdi_hazirla(m, kohortlar), Y, OLGUN_NO, TAHMIN_NO)[0] * 100
   GELECEK[ad] = pd.Series(p, index=TAHMIN_NO)
   alt, ust = BANT[ad] = hata_bandi(m, OLGUN_NO)
   TAHMIN[ad] = p
   TAHMIN[f"{ad} bant"] = [f"{tr(v * alt, 2)} – {tr(v * ust, 2)}" if np.isfinite(v) else "-" for v in p]
   TAHMIN[f"{ad} aralık dışı"] = [", ".join(g) if np.isfinite(v) else "" for g, v in zip(aralik_disi(m, TAHMIN_NO), p)]
   print("{} model: %80 bandı geçmişte {}/{} kohortta tuttu".format(ad, *bant_kapsamasi(ad)))
TAHMIN["Güncel model"] = GUNCEL[TAHMIN_NO] * 100
TAHMIN["Biriken 90+ (kontrol)"] = BIRIKEN[TAHMIN_NO]
tablo(TAHMIN, sayi([*MODELLER, "Güncel model", "Biriken 90+ (kontrol)"], 2), "-")
 
 
def uyarilar(ad):
   """İzleme kuralları: [(kural, ayrıntı)]; ayrıntı boşsa uyarı yoktur."""
   m, p, g, son6 = MODELLER[ad], WF[ad], GELECEK[ad].dropna(), OLGUN_NO[-6:]
   disarda = []
   for k in OLGUN_NO[-3:]:  # her kohort, kendi gününde kurulan bantla
       alt, ust = hata_bandi(m, bilinen(k, model_ayi(m)))
       if not alt <= Y[k] / p[k] <= ust:
           disarda.append(str(DONEM[k]))
   ayni_yon = abs(np.sign(p[son6] - Y[son6]).sum()) == len(son6)
   return [
       ("Girdi eğitim aralığının dışında",
        ", ".join(f"{DONEM[k]} ({', '.join(v)})" for k, v in zip(g.index, aralik_disi(m, g.index)) if v)),
       ("Son 3 sonuçtan en az 2'si bandın dışında", ", ".join(disarda) if len(disarda) >= 2 else ""),
       ("Son 6 sonuçta hata hep aynı yönde", "evet" if ayni_yon else ""),
       ("Biriken 90+ şimdiden tahmini geçti", ", ".join(str(DONEM[k]) for k in g.index if BIRIKEN[k] > g[k])),
   ]
 
 
IZLEME = pd.DataFrame([{"MODEL": ad, "KURAL": kural, "DURUM": "UYARI" if ayrinti else "tamam", "AYRINTI": ayrinti or "-"}
                      for ad in MODELLER for kural, ayrinti in uyarilar(ad)])
display(IZLEME.style.map(kirmizi("UYARI"), subset=["DURUM"]).hide(axis="index"))
# 17 - Özet ve yorum
# Kod 24 / 38
# 17 - ÖZET VE YORUM
def ozet_tablosu():
   """İki model ve güncel model yan yana."""
   satirlar = []
   for ad, p in {**WF, "Güncel model": GUNCEL}.items():
       biz = ad in MODELLER
       satirlar.append({
           "MODEL": ad, "FORMÜL": formul(MODELLER[ad]) if biz else "-",
           "VALİDASYON HATASI": f"%{tr(wmape(Y[VAL], p[VAL]))}", "OOT HATASI": f"%{tr(wmape(Y[OOT], p[OOT]))}",
           "DÖNÜŞ (VAL. / VAL.+OOT)": f"{donus_yaz(p, VAL)} · {donus_yaz(p, VO)}",
           "YÜKSEK TAHMİN": f"{int((p[VO] > Y[VO]).sum())}/{len(VO)}",
           "PUAN": f"{tr(PUAN[ad])} ({'geçti' if GECTI[ad] else 'kaldı'})" if biz else "-"
       })
   return pd.DataFrame(satirlar)
 
 
def yorum(ad):
   """Modelin güçlü ve zayıf yanları, sonuçlardan yazılır."""
   p, m, n = WF[ad], MODELLER[ad], len(VO)
   val, oot, g_val, g_oot = (wmape(Y[s], q[s]) for q in (p, GUNCEL) for s in (VAL, OOT))
   yuksek, sapma = int((p[VO] > Y[VO]).sum()), (p[VO] - Y[VO]).mean() / Y[VO].mean() * 100
   fark = lambda a, b: f"%{abs(1 - a / b) * 100:.0f} daha {'düşük' if a <= b else 'YÜKSEK'}"
   c = [f"**Güncel modele karşı:** hata validasyonda {fark(val, g_val)}, OOT'de {fark(oot, g_oot)}.",
        "**Trend:** yön değiştiren {1} ayın {0} tanesini bildi (güncel model {2}).".format(
            *donus_noktasi(p, VO), donus_yaz(GUNCEL, VO))]
   pay = katsayilar(m, OLGUN_NO)[2]
   c.append("**Girdilerin payı:** " + ", ".join(f"{g} %{v:.0f}" for g, v in pay.items()) + ".")
   satir = HAM[(HAM["YAPI"] == yapi_adi(m.girdi)) & (HAM["AILE"] == m.aile) & (HAM["CEZA"] == m.ceza)]
   kalan = [k for k, v in kurallar(satir, hata_siniri(VAL)).iloc[0].items() if not v] if len(satir) else []
   if kalan:
       c.append(f"**Geçemediği karar kuralı:** {'; '.join(kalan)}.")
   if not OOT_GECTI[ad]:
       c.append("**OOT kontrolünü geçemedi:** bu modeli kullanmayın.")
   if yuksek >= 0.75 * n or yuksek <= 0.25 * n:
       c.append(f"**Tek yöne sapıyor:** {n} kohortun {yuksek} tanesinde yüksek tahmin,"
                f" ortalama sapma {'+' if sapma > 0 else '−'}%{tr(abs(sapma))}.")
   if oot > 1.5 * val:
       c.append(f"**OOT hatası validasyondan yüksek:** beklenen hata %{tr(val)} değil, %{tr(oot)} civarıdır.")
   if PUAN[ad] < CONFIG["GECME_NOTU"] + 2:  # notun altında ya da sınıra çok yakın
       zayif = KART.assign(kayip=KART["AĞIRLIK"] - KART[f"{ad} puan"]).nlargest(3, "kayip")["ÖLÇÜ"]
       c.append(f"**Puan {tr(PUAN[ad])} (geçme notu {CONFIG['GECME_NOTU']}).**"
                f" En çok kaybettiren ölçüler: {', '.join(zayif)}.")
   if MAKRO:
       q, p_sahte = FAIZSIZ[ad], FAIZ_P[ad]
       c.append(f"**Faiz:** aynı girdiler faizsiz kurulsaydı OOT hatası %{tr(wmape(Y[OOT], q[OOT]))} olurdu"
                f" (faizli %{tr(oot)}); faiz OOT'de {'katkı veriyor' if oot < wmape(Y[OOT], q[OOT]) else 'katkı VERMİYOR'}."
                f" Validasyondaki katkısı {'şanstan ayrılıyor' if p_sahte < 0.05 else 'şanstan ayrılmıyor'}"
                f" (sahte faiz testi p = {p_yaz(p_sahte)}).")
   o_gun, bu, guncel = map(tr, OYNATMA[ad])
   c.append(f"**Seçim az veriye dayanıyor:** model her fold'da o günkü bilgiyle yeniden seçilseydi hata %{o_gun} olurdu"
            f" (aynı kohortlarda bu model %{bu}, güncel model %{guncel}).")
   return f"**{ad} model** ({m.aile}): `{formul(m)}`\n\n" + "\n".join(f"* {s}" for s in c)
 
 
tablo(ozet_tablosu())
display(Markdown("\n\n".join(map(yorum, MODELLER))))
kisalan = [f"{k} {CONFIG[k]} yerine {v}" for k, v in (("MIN_TRAIN", MIN_TRAIN), ("FOLD_AY", FOLD_AY)) if v != CONFIG[k]]
if kisalan:
   display(Markdown(f"**Düzen uyumu:** veri yetmediği için {', '.join(kisalan)} kullanıldı."))
sizinti_yok = KOSUL.iloc[:3].to_numpy().all()
display(Markdown(
   f"**Veri sızıntısı:** {'bütün testler temiz' if sizinti_yok else 'TESTLERDEN BİRİ KALDI, sonuçları kullanmayın'}.\n\n"
   f"**Sınırlar:** validasyon {len(VAL)}, OOT {len(OOT)} kohort; veri az, küçük farklar şansa bağlı olabilir."
   f" OOT seçimde kullanılmadı, yalnız sonda kontrol edildi; tarafsız sınav {CONFIG['CANLI_BASLANGIC']} ve sonrasıdır."))
# 17.1 Mail özeti
# Kod 25 / 38
# 17.1 MAİL ÖZETİ
def degisken_yaz(m):
   """Modelin değişkenleri, maildeki yazılışıyla: '30_2, kalibre PD (3 aylık ort.)'."""
   metrik_adi = {"KKB": "KKB skoru", "MM": "MM skoru", "PD": "kalibre PD", "LIMIT": "ortalama limit"}
   adlar = {**metrik_adi, **{f"{k}3": f"{v} (3 aylık ort.)" for k, v in metrik_adi.items()}}
   return ", ".join("politika faizi değişimi" if g in FAIZ_KODLARI else adlar.get(g, g) for g in m.girdi)
 
 
def baslangic_kiyasi(baslangic):
   """Eğitim başka bir aydan başlasaydı seçilecek modeller ve OOT hataları: {model adı: (model, hata)}."""
   ana = duzen(baslangic)
   veri, satirlar = ana["veri"], ana["satirlar"]
   y, oot = veri[HEDEF].to_numpy(float), np.flatnonzero(veri["OLGUN"])[-CONFIG["OOT_AY"]:]
   guncel = np.array([guncel_oran.get(k, np.nan) for k in veri["DONEM_1"]])
   sart(len(satirlar) >= CONFIG["MIN_TREND_KOHORT"], f"KIYAS_BASLANGIC {baslangic} çok geç: validasyon kısa kalıyor.")
   t = saglam_tara(GRUPLAR, ana, komsu_duzenler(ana) if CONFIG["KOMSU_PAYI"] else [])[0]
   t, sonuc = t.sort_values("SAGLAM", kind="stable"), {}
   for ad, b in MODEL_AY.items():
       s = sade_sec(t[uygun(t, b)], hata_siniri(satirlar, y, guncel))
       if s["GECEN"] < 0:  # zorunlu kuralları geçen aday yok
           continue
       m = Model(YAPI[s["YAPI"]], s["AILE"], float(s["CEZA"]))
       sonuc[ad] = (m, wmape(y[oot], ileri(m, oot, veri=veri)[oot]))
   return sonuc
 
 
tablo(pd.DataFrame([{
   "": f"{ad} model" if ad in MODELLER else ad, "Değişkenler": degisken_yaz(MODELLER[ad]) if ad in MODELLER else "–",
   "Validasyon hatası": f"%{tr(wmape(Y[VAL], p[VAL]))}", "OOT hatası": f"%{tr(wmape(Y[OOT], p[OOT]))}",
   "Yakalanan dönüş": donus_yaz(p, VO)
} for ad, p in {**WF, "Güncel model": GUNCEL}.items()]))
print(f"Hata: WMAPE | validasyon {aralik(VAL)} | OOT {aralik(OOT)} | dönüş: validasyon + OOT")
 
if CONFIG["KIYAS_BASLANGIC"] and CONFIG["KIYAS_BASLANGIC"] != CONFIG["BASLANGIC"]:
   KIYAS = baslangic_kiyasi(CONFIG["KIYAS_BASLANGIC"])
   print(f"\nEğitim {CONFIG['BASLANGIC']} yerine {CONFIG['KIYAS_BASLANGIC']} ayından başlasaydı OOT hatası:")
   for ad, (m, hata) in KIYAS.items():
       print(f"  {ad} model: %{tr(hata)} (şimdi %{tr(wmape(Y[OOT], WF[ad][OOT]))}) | seçilecek model: {ad_yaz(m)}")
# 18 - Sunum slaytları
# Kod 26 / 38
# 18 - SUNUM: ortak görünüm ve sayfa düzeni
RENK.update({"MAVI": "#2F6DB5", "YESIL": "#22805F", "GRI": "#A3ACBA", "YAZI": "#4A5568", "IZGARA": "#C6CCD7",
            "TAHMIN": "#E8F3EE", "SOLUK": "#AEB8C8", "KUTU": "#F1F4F8", "SERIT": "#EEF2F7"})
TURUNCU, MOR, SOLUK = RENK["TURUNCU"], RENK["MOR"], RENK["SOLUK"]
KURULU = {f.name for f in font_manager.fontManager.ttflist}
YAZI_TIPI = next((f for f in ("Arial", "Liberation Sans", "Helvetica", "Arimo") if f in KURULU), "DejaVu Sans")
YAZI_ORANI = 0.84 if YAZI_TIPI == "DejaVu Sans" else 1  # DejaVu harfleri geniştir; sığması için küçültülür
STIL = {
   "font.family": YAZI_TIPI, "font.size": 12, "text.color": RENK["GERCEK"], "axes.labelcolor": RENK["YAZI"],
   "xtick.color": RENK["YAZI"], "ytick.color": RENK["YAZI"], "axes.edgecolor": RENK["IZGARA"],
   "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
   "xtick.major.size": 0, "ytick.major.size": 0,
   "mathtext.fontset": "custom", "mathtext.rm": YAZI_TIPI, "mathtext.bf": f"{YAZI_TIPI}:bold"  # formüldeki üsler
}
SAYFA, GRAFIK, KENAR = (13.333, 7.5), (14, 6.55), 0.5  # sayfa ve grafik boyutu, kenar boşluğu (inç)
SLAYT_SAYISI = 11
KESIK = (0, (5, 3))  # kesikli çizgi: güncel model
SLAYTLAR = {}  # sayfa numarası → (başlık, alt başlık, dipnot, grafiğin PNG'si)
 
 
def sayfa_ciz(no):
   """Saklanan slaytı başlık, dipnot ve sayfa numarasıyla sayfaya yerleştirir."""
   (baslik, alt, dipnot, grafik), (en, boy), sayfa = SLAYTLAR[no], SAYFA, plt.figure(figsize=SAYFA)
   genislik = en - 2 * KENAR
   yukseklik = genislik * GRAFIK[1] / GRAFIK[0]
   ax = sayfa.add_axes([KENAR / en, 1 - (1.2 + yukseklik) / boy, genislik / en, yukseklik / boy])
   ax.imshow(plt.imread(io.BytesIO(grafik), format="png"), aspect="auto")
   ax.axis("off")
   for x, y, yazi, punto, bicim in [
       (KENAR, boy - 0.63, baslik, 24, {"fontweight": "bold"}),
       (KENAR, boy - 1.02, alt, 12.5, {"color": RENK["YAZI"]}),
       (KENAR, 0.27, f"{no} / {SLAYT_SAYISI}", 10.5, {"color": "#6B7280"}),
       (1.25, 0.27, dipnot, 11, {"color": RENK["YAZI"]}),
   ]:
       sayfa.text(x / en, y / boy, yazi, va="center", fontsize=punto * YAZI_ORANI, **bicim)
   return sayfa
 
 
def slayt(no, ciz, baslik, alt="", dipnot=""):
   """Grafiği çizer, sayfaya yerleştirir, gösterir ve saklar."""
   with plt.rc_context(STIL):
       fig, grafik = ciz(), io.BytesIO()
       for yazi in fig.findobj(Text) if YAZI_ORANI < 1 else ():
           yazi.set_fontsize(yazi.get_fontsize() * YAZI_ORANI)
       fig.savefig(grafik, format="png", dpi=230, facecolor="white")
       plt.close(fig)
       SLAYTLAR[no] = (baslik, alt, dipnot, grafik.getvalue())
       sayfa, cikti = sayfa_ciz(no), io.BytesIO()
       sayfa.savefig(cikti, format="png", dpi=130, facecolor="white")
       plt.close(sayfa)
   display(Image(data=cikti.getvalue(), width=1100))
 
 
def ay_adi(i):
   """Satır numarasından dönem adı: '2025-07'."""
   return str(kohortlar["AY"].iloc[i])
 
 
def kutu(fig, yer, zemin):
   """Zemini boyalı, çerçevesiz yazı kutusu (0-1 koordinatlı)."""
   ax = fig.add_axes(yer)
   ax.set(facecolor=zemin, xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
   ax.spines[:].set_visible(False)
   return ax
 
 
def kalin(ax, yazi, renk=None, **ek):
   """Grafiğin sol üstüne kalın başlık yazar."""
   ax.set_title(yazi, loc="left", fontweight="bold", color=renk or RENK["GERCEK"], **{"fontsize": 13.5, **ek})
 
 
def ay_ekseni(ax, yer, satirlar, **bicim):
   """Yatay eksene dönem adlarını yazar."""
   ax.set_xticks(yer)
   ax.set_xticklabels([ay_adi(i) for i in satirlar], **bicim)
 
 
def hata_yaz(p, satirlar):
   """WMAPE, yüzde olarak yazılmış: '%10,8'."""
   return f"%{tr(wmape(Y[satirlar], p[satirlar]))}"
 
 
def temel_kod(g):
   """3 aylık ortalamanın asıl metriği: 'PD3' → 'PD'; 'ΔFaiz_2' → 'ΔFaiz'; öteki girdiler aynı kalır."""
   if g in FAIZ_KODLARI:
       return "ΔFaiz"
   return g[:-1] if g in TUM_METRIKLER and g not in METRIK_KOLON else g
 
 
# Başvuru metrikleri: kod → (adı, formül kutusundaki açıklaması, slayt 4'teki çarpanı ve yazılışı, formüldeki yazılışı)
METRIK_BILGI = {
   "KKB": ("KKB skoru", "başvuru anındaki KKB skoru", 1, binlik, binlik),
   "MM": ("MM skoru", "başvuru anındaki MM skoru (%2 = 0,02)", 100, lambda v: f"%{tr(v)}", lambda v: tr(v, 4)),
   "PD": ("kalibre PD", "başvuru anındaki kalibre temerrüt olasılığı (%2 = 0,02)", 100,
          lambda v: f"%{tr(v, 2)}", lambda v: tr(v, 4)),
   "LIMIT": ("ortalama limit", "onaylanan ortalama limit (dolar)", 1, lambda v: rf"\${binlik(v)}", binlik),
}
# Modele giren girdi → (lejanttaki yazısı, rengi)
GIREN = {}
for g in dict.fromkeys(temel_kod(g) for m in MODELLER.values() for g in m.girdi):
   kullanan = [ad for ad, m in MODELLER.items() if g in map(temel_kod, m.girdi)]
   GIREN[g] = (" ve ".join([str(MODEL_AY[ad]) for ad in kullanan[:-1]] + [kullanan[-1]]) + " modelde", RENK[kullanan[0]])
if MAKRO:
   GIREN["ΔFaiz"] = (GIREN["ΔFaiz"][0] + " (faiz)", TURUNCU)
GIRMEYEN = ("Modele girmeyen", MOR)
# Slayt 1 · Özet
# Kod 27 / 38
# Slayt 1 - Özet
def slayt_ozet():
   """Amaç, hedef, aday girdiler, veri ve altı adım."""
   fig = plt.figure(figsize=GRAFIK)
   fig.canvas.draw()  # yazı genişliklerini ölçebilmek için
   cizici = fig.canvas.get_renderer()
 
   # Üst satır: girdi → model → hedef
   fig.text(0, 0.945, "Proje amacı:", fontweight="bold", fontsize=13.5, va="center")
   x = 0.108
   for parca, zemin in [(f"Erken gecikme (ilk {ILK_AY}–{SON_AY} ay)", "#DCE6F5"), ("→", None),
                        ("Regresyon modeli", "#DCE6F5"), ("→", None), ("12 aylık tutarsal 90+ tahmini", RENK["YESIL"])]:
       hedef = zemin == RENK["YESIL"]
       t = fig.text(x + (0.012 if zemin else 0), 0.945, parca, va="center", fontsize=13.5 if zemin else 15,
                    bbox={"boxstyle": "round,pad=0.55", "fc": zemin, "ec": "none"} if zemin else None,
                    color="white" if hedef else RENK["GERCEK"], fontweight="bold" if hedef else "normal")
       x = t.get_window_extent(cizici).x1 / fig.bbox.width + (0.02 if zemin else 0.008)
 
   # Orta satır: üç bilgi kartı; her kartta (kalın yazı, düz yazı) satırları
   oncul_satirlari = [" · ".join(ADAY_ONCUL[i:i + 6]) for i in range(0, len(ADAY_ONCUL), 6)]
   metrikler = [METRIK_BILGI[k][0] for k in METRIK_KOLON if {k, f"{k}3"} & set(ADAY_METRIK)]
   metrik_yazisi = " · ".join(metrikler[:3]) + "".join(f" ·\n{m}" for m in metrikler[3:])
   aylik_var, ortalama_var = (any((g in METRIK_KOLON) == aylik for g in ADAY_METRIK) for aylik in (True, False))
   metrik_yazisi += f" ({'kendileri ve ' if aylik_var else ''}3 aylık ortalamaları)" if ortalama_var else ""
   kartlar = [
       (0, 0.27, "Hedef", [
           (HEDEF, ""), ("", "Kredi kartı kohortunun ilk 12 ayında\n90+ gün gecikmeye düşen tutar oranı."),
           ("Öncül X_Y:", "ilk Y ayda X+ gün\ngecikmeye düşen tutar oranı.")]),
       (0.285, 0.455, f"Aday girdiler ({len(ADAY_ONCUL) + len(metrikler) + MAKRO} değişken)", [
           (f"Gecikme öncülleri ({len(ADAY_ONCUL)}):", " ·\n".join(oncul_satirlari)),
           (f"Başvuru anı ({len(metrikler)}):", metrik_yazisi if metrikler else "havuzda yok"),
           *([("Makro (1):", "politika faizi değişimi (ΔFaiz)")] if MAKRO else []),
           ("Regresyon:", " · ".join(CONFIG["AILELER"]))]),
       (0.755, 0.245, "Veri", [
           ("Kohort:", f"{ay_adi(0)} – {ay_adi(TAHMIN_NO[-1])}"), ("Sonucu bilinen:", f"{len(OLGUN_NO)}"),
           ("Tahmin edilecek:", f"{len(TAHMIN_NO)}"), ("Bilgi ayı:", CONFIG["BILGI_AYI"]),
           ("Birim:", "aylık kart kohortu")]),
   ]
   for x0, en, ad, satirlar in kartlar:
       ax, sol, y = kutu(fig, [x0, 0.385, en, 0.465], RENK["KUTU"]), 0.0125 / en, 0.72
       ax.text(sol, 0.865, ad, fontsize=15, fontweight="bold")
       for koyu, duz in satirlar:
           t = ax.text(sol, y, koyu, fontweight="bold", color=RENK["GERCEK"] if duz else RENK["MAVI"])
           girinti = t.get_window_extent(cizici).width / ax.bbox.width + 0.004 / en if koyu else 0
           for i, parca in enumerate(duz.split("\n") if duz else ()):
               y -= 0.095 if i else 0
               ax.text(sol + (0 if i else girinti), y, parca, color=RENK["YAZI"])
           y -= 0.13
 
   # Alt satır: altı adım
   en_cok = "" if max(MAX_GIRDI.values()) == np.inf else f", en çok {girdi_siniri_yaz(MAX_GIRDI)}"
   girdi_yazisi = f"seçilen modelde en az\n{girdi_siniri_yaz(MIN_GIRDI)}{en_cok} girdi"
   if MAKRO:
       girdi_yazisi = f"en az {girdi_siniri_yaz(MIN_GIRDI)}{en_cok} girdi\nve faiz değişimi"
   if len(set(zip(MIN_GIRDI.values(), MAX_GIRDI.values()))) > 1:  # sınırlar modele göre farklı
       girdi_yazisi = "\n".join(f"{ad}: {MIN_GIRDI[b]}" + ("+" if MAX_GIRDI[b] == np.inf else f"–{MAX_GIRDI[b]}") + " girdi"
                                for ad, b in MODEL_AY.items()) + "\n+ faiz değişimi" * MAKRO
   kapali_kural = sum("(kapalı)" in ad for ad, _ in huni(ERKEN))
   adimlar = [
       ("1 · Veri", f"Başlangıç {ay_adi(0)};\nsonucu belli olmayan\nkohort eğitime girmez"),
       ("2 · Aday havuzu", f"{binlik(len(HAM))} regresyon;\n{girdi_yazisi}"),
       ("3 · Walk-forward", f"{len(VAL)} kohort validasyon:\n{len(foldlar(VAL))} fold, her birinde\nen çok {FOLD_AY} ay"),
       ("4 · Seçim", f"{KURAL_SAYISI} kural, {kapali_kural} tanesi\nkapalı" if kapali_kural
        else f"{KURAL_SAYISI} kural: trend, sapma,\naşırı uyum, güncel\nmodelden düşük hata"),
       ("5 · OOT", f"{len(OOT)} kohort; seçimde\nkullanılmadı, sonda\n"
        + ("kontrol edildi" if CONFIG["OOT_KONTROLU"] else "kontrol kapalı")),
       ("6 · Tahmin", f"{len(OLGUN_NO)} kohortla eğitim,\n{len(TAHMIN_NO)} kohort tahmin"),
   ]
   for i, (ad, aciklama) in enumerate(adimlar):
       ax = kutu(fig, [i * 0.1703, 0.03, 0.1485, 0.275], RENK["GERCEK"])
       ax.text(0.07, 0.86, ad, va="top", fontsize=13.5, fontweight="bold", color="#8DB4EC")
       ax.text(0.07, 0.60, aciklama, va="top", color="white", linespacing=1.4)
       if i:
           fig.text(i * 0.1703 - 0.011, 0.17, "→", ha="center", va="center", fontsize=13, color=RENK["YAZI"])
   return fig
 
 
KURAL_SAYISI = len(huni(ERKEN)) - 2  # huninin ilk iki satırı kural değil, havuzdur
slayt(1, slayt_ozet, "L12M90 Erken Uyarı Modeli")
# Slayt 2 · 12M90'ın geçmişi
# Kod 28 / 38
# Slayt 2 - 12M90'ın geçmişi
def donus_aylari(y):
   """Dönüş: bir önceki belirgin değişime göre yönü değişen ay ("yatay" aylar atlanır)."""
   degisim = np.diff(y)
   belirgin = np.flatnonzero(np.abs(degisim) > CONFIG["YON_TOLERANSI"])
   yon = np.sign(degisim[belirgin])
   return belirgin[1:][yon[1:] != yon[:-1]] + 1
 
 
def slayt_tarihce():
   """Aylık 12M90 çubukları, dönüş ayları turuncu; altta başvuru adedi ve ortalama limit."""
   y, x = Y[OLGUN_NO] * 100, np.arange(len(OLGUN_NO))
   fig = plt.figure(figsize=GRAFIK)
   izgara = fig.add_gridspec(3, 1, height_ratios=[4.6, 1.2, 1.2], left=0.068, right=0.997, top=0.99, bottom=0.05,
                             hspace=0.27)
   eksen = [fig.add_subplot(g) for g in izgara]
 
   eksen[0].bar(x, y, width=0.78, color=[TURUNCU if i in DONUSLER else RENK["MAVI"] for i in x])
   for xi, v in zip(x, y):
       eksen[0].text(xi, v + 0.03, tr(v, 2), ha="center", va="bottom", fontsize=10.5)
   yillar = kohortlar["AY"].iloc[OLGUN_NO].dt.year.to_numpy()
   for yil in np.unique(yillar):
       ilk, son = x[yillar == yil][[0, -1]]
       eksen[0].plot([ilk - 0.4, son + 0.4], [y.max() * 1.15] * 2, color=RENK["GRI"], lw=1.2)
       eksen[0].text((ilk + son) / 2, y.max() * 1.17, f"{yil} ortalaması %{tr(y[yillar == yil].mean(), 2)}",
                     ha="center", fontweight="bold")
   eksen[0].set_ylim(0, y.max() * 1.26)
 
   for ax, kolon, bolen, yaz in [(eksen[1], "BASVURU_ADEDI", 1000, binlik),
                                 (eksen[2], "ORTALAMA_LIMIT", 1, lambda v: rf"\${binlik(v)}")]:
       v = kohortlar[kolon].to_numpy(float)[OLGUN_NO] / bolen
       ax.bar(x, v, width=0.78, color=SOLUK)
       for i in sorted({0, int(v.argmax()), len(v) - 1}):
           ax.text(i, v[i] + v.max() * 0.04, yaz(v[i]), ha="center", fontweight="bold", fontsize=11)
       ax.set_ylim(0, v.max() * 1.3)
 
   for ax, ad in zip(eksen, ["12M90\n(%)", "Başvuru\nbin / ay", "Ortalama\nlimit"]):
       ax.text(-0.012, 0.45, ad, transform=ax.transAxes, ha="right", va="center", fontweight="bold")
       ax.set(xlim=(-0.6, len(x) - 0.4), xticks=[], yticks=[])
   ay_ekseni(eksen[2], x[::3], OLGUN_NO[::3])
   return fig
 
 
DONUSLER = donus_aylari(Y[OLGUN_NO])
slayt(2, slayt_tarihce, f"12M90 sık yön değiştiriyor: {len(OLGUN_NO)} ayda {len(DONUSLER)} dönüş")
# Slayt 3 · Gecikme öncülleri
# Kod 29 / 38
# Slayt 3 - Gecikme öncülleri
def hedef_kor(kolon):
   """Girdinin 12M90 ile korelasyonu (sonucu belli kohortlar)."""
   return np.corrcoef(kohortlar[kolon].to_numpy(float)[OLGUN_NO], Y[OLGUN_NO])[0, 1]
 
 
def egilim_paneli(ax, ad, kolon, renk, yaz, carpan=100):
   """Bir girdinin aylık eğilimi (renkli) ve 12M90 (gri, ayrı ölçek)."""
   v, son_satir = kohortlar[kolon].to_numpy(float) * carpan, len(kohortlar) - 0.5
   dolu = np.flatnonzero(np.isfinite(v) & (kohortlar["GOZLENEN_AY"].to_numpy() >= ILK_AY))
   alt, ust, son = v[dolu].min(), v[dolu].max(), dolu[-1]
   hedef = Y[OLGUN_NO]
   ax.axvspan(OLGUN_NO[-1] + 0.5, son_satir, color=RENK["TAHMIN"], lw=0)
   ax.plot(OLGUN_NO, (hedef - hedef.min()) / np.ptp(hedef) * (ust - alt) + alt, color=RENK["GRI"], lw=1.5)
   ax.plot(dolu, v[dolu], color=renk, lw=2.3)
   ax.plot(son, v[son], "o", ms=6, color=renk, clip_on=False)
   pay = ust - alt
   ax.set(xlim=(-0.5, son_satir), ylim=(alt - pay * 0.08, ust + pay * 0.1), xticks=[], yticks=[])
   ax.spines["bottom"].set_visible(False)
   for x, y, yazi, bicim in [
       (0, 1.04, ad, {"fontweight": "bold", "fontsize": 13}),
       (1, 1.04, f"kor. {tr(hedef_kor(kolon), 2, True)}", {"ha": "right", "fontsize": 11.5}),
       (0, -0.04, f"{ay_adi(0)}: {yaz(v[0])}", {"va": "top", "color": RENK["YAZI"], "fontsize": 10}),
       (1, -0.04, f"{ay_adi(son)}: {yaz(v[son])}",
        {"va": "top", "ha": "right", "color": renk, "fontweight": "bold", "fontsize": 10}),
   ]:
       ax.text(x, y, yazi, transform=ax.transAxes, **bicim)
 
 
def egilim_lejanti(fig, kodlar):
   """Lejant: girdinin girdiği modeller, 12M90 ve sonucu belli olmayan dönem."""
   cizgiler = dict.fromkeys(GIREN.get(k, GIRMEYEN) for k in sorted(kodlar, key=lambda k: k not in GIREN))
   isaret = [Line2D([], [], color=renk, lw=2.4, label=yazi) for yazi, renk in cizgiler]
   isaret += [Line2D([], [], color=RENK["GRI"], lw=1.5, label="12M90 (ayrı ölçek)"),
              Patch(color=RENK["TAHMIN"], label="Sonucu henüz belli olmayan kohortlar")]
   fig.legend(handles=isaret, loc="upper left", bbox_to_anchor=(0, 1), ncol=len(isaret), frameon=False,
              columnspacing=1.8, borderaxespad=0.2)
 
 
def slayt_onculler():
   """Her öncül için bir panel."""
   satir = -(-len(ONCUL_KODLARI) // 6)  # satır başına 6 panel
   fig, eksen = plt.subplots(satir, 6, figsize=GRAFIK, squeeze=False)
   fig.subplots_adjust(left=0.004, right=0.996, top=0.865, bottom=0.045, hspace=0.33, wspace=0.12)
   egilim_lejanti(fig, ONCUL_KODLARI)
   for ax in eksen.flat[len(ONCUL_KODLARI):]:
       ax.axis("off")
   for ax, k in zip(eksen.flat, ONCUL_KODLARI):
       egilim_paneli(ax, k, oncul_kolon(k), GIREN.get(k, GIRMEYEN)[1], lambda v: f"%{tr(v, 2)}")
   return fig
 
 
ayni_yonde = all(hedef_kor(oncul_kolon(k)) > 0 for k in ONCUL_KODLARI)
slayt(3, slayt_onculler, "Öncüller 12M90 ile birlikte hareket ediyor" if ayni_yonde else "Öncüllerin 12M90 ile ilişkisi")
# Slayt 4 · Başvuru metrikleri
# Kod 30 / 38
# Slayt 4 - Başvuru metrikleri
def slayt_basvuru():
   """Her başvuru metriği ve (MAKRO açıksa) politika faizi değişimi için bir panel."""
   fig, eksen = plt.subplots(1, len(METRIK_KOLON) + MAKRO, figsize=GRAFIK)
   fig.subplots_adjust(left=0.004, right=0.996, top=0.83, bottom=0.07, wspace=0.1)
   egilim_lejanti(fig, [*METRIK_KOLON, *(['ΔFaiz'] if MAKRO else [])])
   for ax, (k, kolon) in zip(eksen, METRIK_KOLON.items()):
       ad, _, carpan, yaz, _ = METRIK_BILGI[k]
       egilim_paneli(ax, ad[0].upper() + ad[1:], kolon, GIREN.get(k, GIRMEYEN)[1], yaz, carpan)
   if MAKRO:
       egilim_paneli(eksen[-1], "Faiz değişimi", FAIZ_KOLONLARI[-1], GIREN["ΔFaiz"][1],
                     lambda v: tr(v, 1, True), 1)
   return fig
 
 
giren_metrikler = [METRIK_BILGI[k][0] for k in METRIK_KOLON if k in GIREN]
slayt(4, slayt_basvuru, (f"Başvuru metriklerinden {' ve '.join(giren_metrikler)} modele girdi" if giren_metrikler
                        else "Başvuru metrikleri modele girmedi") + ", faiz değişimi eklendi" * MAKRO)
# Slayt 5 · Regresyon formülü
# Kod 31 / 38
# Slayt 5 - Regresyon formülü
def girdi_yaz(g, deger):
   """Girdinin formüldeki birimiyle yazılışı: öncül yüzde ('0,44'), metrik kendi biriminde ('0,0163'), ΔFaiz puan."""
   if g in FAIZ_KODLARI:
       return tr(deger)
   return METRIK_BILGI[temel_kod(g)][4](deger) if g in TUM_METRIKLER else tr(deger * 100, 2)
 
 
def us_yaz(taban, us):
   """Kalın yazılmış taban ve üs (matplotlib yazımıyla)."""
   taban, us = (s.replace("_", r"\_").replace(",", "{,}") for s in (taban, us))
   return rf"$\mathbf{{{taban}^{{\,{us}}}}}$"
 
 
def acik_formul(model, degerler=None):
   """Formülün sağ tarafı; degerler verilirse girdi adlarının yerine sayıları yazar."""
   sabit, k, _ = katsayilar(model, OLGUN_NO)
   ad = degerler or {g: g for g in model.girdi}
   if CONFIG["LOG_DONUSUM"]:
       return tr(sabit, 3) + "".join(f" × {us_yaz(ad[g], tr(v, 3))}" for g, v in k.items())
   return tr(sabit, 3) + "".join(f" {'−' if v < 0 else '+'} {katsayi_yaz(abs(v))} × {ad[g]}" for g, v in k.items())
 
 
def girdi_etkisi(model):
   """Girdi %10 (ΔFaiz 10 puan) artınca tahmin yüzde kaç değişir? (öteki girdiler ortalama değerinde)"""
   ortalama = kohortlar.loc[OLGUN_NO, [kolon_adi(g) for g in model.girdi]].to_numpy(float).mean(axis=0)
   sabit, k, _ = (v[0] for v in ogren(model, girdi_hazirla(model, kohortlar), Y, OLGUN_NO))
   hesapla = lambda x: np.exp(sabit + olcek(x) @ k) if CONFIG["LOG_DONUSUM"] else sabit + x @ k
   artmis = ortalama + np.diag([10 if g in FAIZ_KODLARI else 0.1 * v for g, v in zip(model.girdi, ortalama)])
   return {g: (hesapla(x) / hesapla(ortalama) - 1) * 100 for g, x in zip(model.girdi, artmis)}
 
 
def slayt_formul():
   """Üstte formülün eğitim verisine uyumu ve girdilerin etkisi; altta örnek hesap."""
   fig, gercek = plt.figure(figsize=GRAFIK), Y[OLGUN_NO] * 100
   uyum = {ad: tahmin_et(m, girdi_hazirla(m, kohortlar), Y, OLGUN_NO, OLGUN_NO)[0] * 100 for ad, m in MODELLER.items()}
   tumu = np.concatenate([gercek, *uyum.values()])
   sinir = (np.floor(tumu.min() * 10) / 10 - 0.3, np.ceil(tumu.max() * 10) / 10 + 0.1)
   for i, (ad, p) in enumerate(uyum.items()):
       ax = fig.add_axes([0.052 + 0.335 * i, 0.345, 0.27, 0.56])
       ax.plot(sinir, sinir, color=RENK["GRI"], lw=1.4, ls=KESIK)
       ax.scatter(p, gercek, s=46, color=RENK[ad], alpha=0.75, lw=0)
       ax.set(xlim=sinir, ylim=sinir)
       ax.grid(color=RENK["IZGARA"], lw=0.6, alpha=0.6)
       ax.set_axisbelow(True)
       for e in (ax.xaxis, ax.yaxis):
           e.set_major_locator(MultipleLocator(0.4))
           e.set_major_formatter(FuncFormatter(lambda v, _: f"%{tr(v)}"))
       ax.set_xlabel("Formülün verdiği 90_12", fontsize=11.5)
       ax.set_ylabel("" if i else "Gerçekleşen 90_12", fontsize=11.5)
       kalin(ax, f"{ad} model", RENK[ad])
       ax.text(0.97, 0.05, f"korelasyon {tr(np.corrcoef(p, gercek)[0, 1], 2, True)}", transform=ax.transAxes,
               ha="right", color=RENK["YAZI"])
 
   ax = fig.add_axes([0.745, 0.345, 0.25, 0.56])
   etkiler = [(ad, g, v) for ad, m in MODELLER.items() for g, v in girdi_etkisi(m).items()]
   yer = [i + 0.6 * (ad == GEC) for i, (ad, _, _) in enumerate(etkiler)]  # iki model arasında küçük boşluk
   en_uzun = max(abs(v) for _, _, v in etkiler)
   for y, (ad, _, v) in zip(yer, etkiler):
       ax.barh(y, abs(v), height=0.72, color=RENK[ad])
       ax.text(abs(v) + en_uzun * 0.017, y, f"{'−' if v < 0 else '+'}%{tr(abs(v))}", va="center", fontweight="bold")
   ax.set(yticks=yer, xticks=[], xlim=(0, en_uzun * 1.25), ylim=(yer[-1] + 0.6, -0.6))
   ax.set_yticklabels(["ΔFaiz\n(+10 puan)" if g in FAIZ_KODLARI else g for _, g, _ in etkiler], fontsize=12.5)
   ax.spines["bottom"].set_visible(False)
   kalin(ax, "Girdi %10 artınca tahmin", x=-0.16)
 
   ortak = np.flatnonzero(np.isfinite(GELECEK[GEC]))
   ornek = TAHMIN_NO[ortak[len(ortak) // 2]]  # iki modelin de tahmin ettiği ortadaki kohort
   for i, (ad, m) in enumerate(MODELLER.items()):
       k = kutu(fig, [0.504 * i, 0.02, 0.496, 0.205], RENK["KUTU"])
       deger = {g: girdi_yaz(g, kohortlar[kolon_adi(g)].iloc[ornek]) for g in m.girdi}
       girdiler = "   ".join(f"{g} = {'%' if g in ONCUL_KODLARI else ''}{v}" for g, v in deger.items())
       sigdir = min(1, 3 / len(m.girdi))  # 3'ten çok girdide yazı küçülür
       k.text(0.025, 0.80, f"Örnek hesap, {ad} model ({ay_adi(ornek)} kohortu)", va="center", fontweight="bold",
              color=RENK[ad])
       k.text(0.025, 0.50, f"Girdiler:  {girdiler}", va="center", color=RENK["YAZI"], fontsize=12 * sigdir)
       k.text(0.025, 0.20, f"Tahmin:  {acik_formul(m, deger)} = %{tr(GELECEK[ad][ornek], 2)}", va="center",
              fontweight="bold", fontsize=13 * sigdir)
   return fig
 
 
slayt(5, slayt_formul, "Regresyon, erken gecikmeyi 12. aydaki 90+ oranına çeviriyor",
     "Her nokta sonucu bilinen bir kohort (eğitim verisi). Kesikli çizgi: formül = gerçekleşen."
     " Katsayılar her ay yeni sonuçlarla yenilenir.")
# Slayt 6 · Walk-forward düzeni
# Kod 32 / 38
# Slayt 6 - Walk-forward düzeni
def slayt_walk_forward():
   """Her satır bir fold: eğitim, sonucu o gün bilinmeyen kohortlar ve tahmin edilen aylar."""
   fig, son_olgun = plt.figure(figsize=GRAFIK), len(OLGUN_NO)
   renkler = {"Eğitim": RENK["EGITIM"], "Sonucu o gün bilinmeyen": RENK["BOSLUK"], "Validasyon": TURUNCU, "OOT": MOR,
              "Tahmin": RENK["YESIL"]}
   for j, (ad, m) in enumerate(MODELLER.items()):
       ax = fig.add_axes([0.095 + 0.508 * j, 0.15, 0.392, 0.765])
       tahmin_n = int(GELECEK[ad].notna().sum())
       # satır → (adı, [(tür, kohort sayısı, yazısı)])
       satirlar = [("Bölme", [(tur, n, f"{yazi} · {n}") for tur, n, yazi in (
           ("Eğitim", VAL[0], "İlk dönem"), ("Validasyon", len(VAL), "Validasyon"), ("OOT", len(OOT), "OOT"),
           ("Tahmin", tahmin_n, "Tahmin"))])]
       for no, fold in enumerate(FOLDLAR, 1):
           bilinen_n, bolge = len(bilinen(fold[0], model_ayi(m))), "OOT" if fold[0] in OOT else "Validasyon"
           satirlar.append((f"{'OOT' if bolge == 'OOT' else f'Fold {no}'} · {ay_adi(fold[0])}", [
               ("Eğitim", bilinen_n, bilinen_n), ("Sonucu o gün bilinmeyen", fold[0] - bilinen_n, fold[0] - bilinen_n),
               (bolge, len(fold), len(fold))]))
       satirlar.append(("Üretim", [("Eğitim", son_olgun, son_olgun), ("Tahmin", tahmin_n, tahmin_n)]))
       for y, (_, parcalar) in enumerate(satirlar):
           x = 0
           for tur, n, yazi in parcalar:
               ax.barh(y, n, left=x, height=0.7, color=renkler[tur], edgecolor="white", lw=1.2)
               acik_zemin = tur in ("Eğitim", "Sonucu o gün bilinmeyen")
               ax.text(x + n / 2, y, yazi, ha="center", va="center", fontweight="bold", fontsize=11,
                       color=RENK["GERCEK"] if acik_zemin else "white")
               x += n
       ax.set(yticks=range(len(satirlar)), xlim=(0, son_olgun + len(TAHMIN_NO)))
       ax.set_yticklabels([ad_ for ad_, _ in satirlar], fontsize=11.5)
       yer = np.arange(0, son_olgun + len(TAHMIN_NO), 6)
       ay_ekseni(ax, yer, yer, fontsize=11)
       ax.invert_yaxis()
       ax.spines["bottom"].set_visible(False)
       ilk = len(bilinen(VAL[0], model_ayi(m)))
       kalin(ax, f"{ad} model", RENK[ad], fontsize=14, x=-0.24, pad=9)
       ax.text(1, 1.025, f"ilk eğitim {ilk} kohort, bilinmeyen dönem {VAL[0] - ilk} ay", transform=ax.transAxes, ha="right",
               color=RENK["YAZI"], fontsize=11.5)
   fig.legend(handles=[Patch(color=renk, label=tur) for tur, renk in renkler.items()], loc="lower left",
              bbox_to_anchor=(0.085, 0), ncol=5, frameon=False)
   return fig
 
 
slayt(6, slayt_walk_forward, "Her tahminin eğitimi, o gün gerçekten bilinen veriyle yapıldı",
     f"{len(foldlar(VAL))} fold walk-forward validasyon, ardından OOT. Çubuktaki sayı: kohort sayısı.")
# Slayt 7 · Aday taraması
# Kod 33 / 38
# Slayt 7 - Aday taraması
def slayt_arama():
   """Her panelde grubun en iyi adayı: karar skoru ve validasyon hatası (katsayı yönü doğru adaylar)."""
   uygun, tekli = ADAY[ADAY["YON"]], HAM[(HAM["GIRDI_N"] == 1) & HAM["YON"]]
   metrik = uygun["METRIK"]
   ortalama = metrik.str.endswith("3")
   sart_disi = {"1 (şart dışı)": tekli} if min(MIN_GIRDI.values()) > 1 else {}
   paneller = {
       "Bilgi ayı": {f"{k}. ay": uygun[uygun["BILGI_AY"] == k] for k in range(ILK_AY, SON_AY + 1)},
       "Girdi (faiz hariç)" if MAKRO else "Girdi sayısı": {**sart_disi, **{
           str(n): uygun[uygun["GIRDI_N"] == n] for n in sorted(uygun["GIRDI_N"].unique())}},
       "Regresyon ailesi": {a: uygun[uygun["AILE"] == a] for a in CONFIG["AILELER"]},
       "Başvuru metriği": {"Yok": uygun[metrik == ""], **{
           k.replace("LIMIT", "Limit"): uygun[metrik.isin([k, f"{k}3"])] for k in METRIK_KOLON}},
       "Metriğin hâli": {"Aylık": uygun[(metrik != "") & ~ortalama], "3 ay ort.": uygun[ortalama]},
   }
   # grup → (karar skoru, hata); adayı olmayan grup gösterilmez
   en_iyi = {ad: {g: tuple(t.sort_values("SKOR").iloc[0][["SKOR", "WMAPE"]]) for g, t in gruplar.items() if len(t)}
             for ad, gruplar in paneller.items()}
   en_iyi = {ad: gruplar for ad, gruplar in en_iyi.items() if gruplar}  # adayı olmayan panel çizilmez
 
   fig = plt.figure(figsize=GRAFIK)
   for x, yazi, bicim in [(0, "Gruptaki en iyi aday:", {"color": RENK["YAZI"]}),
                          (0.128, "karar skoru", {"fontweight": "bold"}),
                          (0.208, "validasyon hatası (WMAPE, %)", {"fontweight": "bold", "color": MOR}),
                          (0.408, "(düşük iyi; mavi: en iyi grup)", {"color": RENK["YAZI"]})]:
       fig.text(x, 0.97, yazi, va="center", **bicim)
   en_buyuk = max(skor for gruplar in en_iyi.values() for skor, _ in gruplar.values())
   satir_n = max(5, *map(len, en_iyi.values()))
   for (ad, gruplar), x0 in zip(en_iyi.items(), (0.045, 0.262, 0.466, 0.662, 0.872)):
       ax = fig.add_axes([x0, 0.185, 0.123, 0.67])
       en_kucuk = min((skor for g, (skor, _) in gruplar.items() if g not in sart_disi), default=None)
       for i, (g, (skor, wm)) in enumerate(gruplar.items()):
           secili = skor == en_kucuk and g not in sart_disi
           ax.barh(i, skor / en_buyuk * 11, height=0.6, color=RENK["MAVI"] if secili else SOLUK)
           ax.text(16.6, i, tr(skor), ha="right", va="center", fontweight="bold")
           ax.text(22, i, tr(wm), ha="right", va="center", color=MOR)
       ax.set(xlim=(0, 22), ylim=(satir_n - 0.5, -0.6), xticks=[], yticks=range(len(gruplar)))
       ax.set_yticklabels(list(gruplar))
       ax.spines["bottom"].set_visible(False)
       kalin(ax, ad, x=-0.36, pad=10)
 
   k = kutu(fig, [0, 0.02, 1, 0.095], RENK["KUTU"])
   k.text(0.013, 0.5, "Karar skoru", va="center", fontweight="bold")
   k.text(0.105, 0.5, "  +  ".join(f"%{100 * v:g} {SKOR_ADI[a]}" for a, v in CONFIG["AGIRLIK"].items() if v), va="center",
          color=RENK["YAZI"])
   return fig
 
 
SKOR_ADI = {"WMAPE": "hata", "TREND_KAYBI": "kaçırılan trend", "EN_KOTU": "kötü yarının hatası",
           "MUTLAK_SAPMA": "ortalama sapma", "OYNAKLIK_FARKI": "oynaklık farkı"}
slayt(7, slayt_arama, f"{binlik(len(HAM))} regresyon denendi; seçimi kurallar yaptı")
# Slayt 8 · Model seçimi
# Kod 34 / 38
# Slayt 8 - Model seçimi
def girdi_aciklamasi(g):
   """Girdinin formül kutusundaki açıklaması."""
   if g in TUM_METRIKLER:
       return f"{g}: {METRIK_BILGI[temel_kod(g)][1]}" + ("" if g in METRIK_KOLON else ", 3 aylık ortalama")
   if g in FAIZ_KODLARI:
       pencere = " ve ".join(map(str, CONFIG["FAIZ_PENCERE"]))
       return f"{g}: {oncul_ay(g)}. aydaki politika faizi − {pencere} ay önceki faizlerin ortalaması"
   return f"{g}: ilk {oncul_ay(g)} ayda {g.split('_')[0]}+ gün gecikmeye düşen tutarın oranı"
 
 
def birim_notu(model):
   """Formüldeki birimler."""
   metrik = [temel_kod(g) for g in model.girdi if g in TUM_METRIKLER]
   yazi = "öncüller yüzde" + ", ΔFaiz puan" * MAKRO
   if not metrik:
       return yazi
   return f"{yazi}, {metrik[0]} {'ondalık' if metrik[0] in ('PD', 'MM') else 'kendi biriminde'}"
 
 
def slayt_huni():
   """Kuralları sırayla geçen aday sayısı ve seçilen modelin formülü."""
   fig = plt.figure(figsize=GRAFIK)
   for j, (ad, m) in enumerate(MODELLER.items()):
       ax = fig.add_axes([0.508 * j, 0.255, 0.492, 0.70])
       tur = "sabitlenmiş" if CONFIG["DONDUR"] else "seçilen"
       kapali_n = sum("(kapalı)" in kural for kural, _ in huni(ad))
       oot_acik = CONFIG["OOT_KONTROLU"] and KURAL["IYILESME_MIN"] is not None
       oot = "kapalı" if not oot_acik else "geçti" if OOT_GECTI[ad] else "KALDI"
       adimlar = [*huni(ad),
                  (f"{KURAL_SAYISI - kapali_n} kuraldan {SECIM[ad]['GECEN'] - kapali_n} tanesini geçenlerden seçilen:"
                   f" {SECIM[ad]['YAPI']}", 1),
                  (f"{tur} model: {yapi_adi(m.girdi)} ({m.aile}) · OOT kontrolü: {oot}", 1)]
       for i, (yazi, n) in enumerate(adimlar):
           en, son = 38 - 3 * i, i == len(adimlar) - 1
           ax.barh(i, en, height=0.8, color=RENK["GERCEK"] if son else RENK[ad] if n else SOLUK)
           ax.text(1.5, i, binlik(n), color="white", fontsize=14.5, fontweight="bold", va="center")
           ax.text(en + 1.4, i, yazi.replace("başvuru metriği", "metrik"), va="center", fontsize=11.7,
                   color=RENK["GERCEK"] if son else RENK["YAZI"], fontweight="bold" if son else "normal")
       ax.set(xlim=(0, 100), ylim=(len(adimlar) - 0.5, -0.5))
       ax.axis("off")
       kalin(ax, f"{ad} model", RENK[ad], fontsize=14, pad=4)
 
       k, sigdir = kutu(fig, [0.508 * j, 0.015, 0.492, 0.215], RENK["KUTU"]), min(1, 3 / len(m.girdi))
       k.text(0.02, 0.87, f"{ad} modelin formülü ({birim_notu(m)})", va="center", fontweight="bold", color=RENK[ad])
       k.text(0.02, 0.625, f"90_12 = {acik_formul(m)}", va="center", fontweight="bold", fontsize=15 * sigdir)
       k.text(0.02, 0.45, "\n".join(map(girdi_aciklamasi, m.girdi)), va="top", fontsize=10.5 * sigdir, color=RENK["YAZI"],
              linespacing=1.35)
   return fig
 
 
bos_kalan = [ad for ad in MODELLER if huni(ad)[-1][1] == 0]  # bütün kuralları geçen aday çıkmayan modeller
bos_yazisi = f" {' ve '.join(bos_kalan)} modelde bütün kuralları geçen aday çıkmadı; en çok kuralı geçen aday seçildi."
slayt(8, slayt_huni, f"{binlik(len(HAM))} adaydan iki sade modele",
     "Kurallar validasyonda sırayla uygulandı." + (bos_yazisi if bos_kalan else ""))
# Slayt 9 · Hata: güncel modelle kıyas
# Kod 35 / 38
# Slayt 9 - Hata: güncel modelle kıyas
def slayt_hata():
   """Sol: validasyon ve OOT hatası. Sağ: kohort başına yüzde fark; gölgeli bant kabul sınırı."""
   fig = plt.figure(figsize=GRAFIK)
   sol, sag = fig.add_axes([0.005, 0.06, 0.31, 0.79]), fig.add_axes([0.385, 0.06, 0.61, 0.79])
   seriler = [("Güncel model", GUNCEL, RENK["GUNCEL"]), *[(f"{ad} model", p, RENK[ad]) for ad, p in WF.items()]]
   sinir = CONFIG["KABUL_SINIRI"]
   farklar = {ad: (p[VO] / Y[VO] - 1) * 100 for ad, p, _ in seriler}
   alt = min(-20, min(f.min() for f in farklar.values()) - 3)
   ust = max(34, max(f.max() for f in farklar.values()) + 3)
 
   for i, (ad, p, renk) in enumerate(seriler):
       for j, satirlar in enumerate((VAL, OOT)):
           x, v = j + (i - 1) * 0.29, wmape(Y[satirlar], p[satirlar])
           sol.bar(x, v, width=0.27, color=renk, label=None if j else ad)
           sol.text(x, v + 0.3, tr(v), ha="center", fontweight="bold", fontsize=13)
       sag.plot(VO, farklar[ad], color=renk, lw=2.3, marker="o", ms=4.5, ls="-" if i else KESIK, zorder=3)
   sol.set(xticks=[0, 1], yticks=[])
   sol.set_xticklabels(["Validasyon", "OOT"], fontsize=12.5)
   kalin(sol, "Hata, WMAPE (%)", pad=10)
 
   sag.axhspan(-sinir, sinir, color=RENK["SERIT"], lw=0)
   sag.axhline(0, color=RENK["GRI"], lw=1)
   sag.axvline(OOT[0] - 0.5, color=TURUNCU, lw=1.2, ls=":")
   sag.text(OOT[0] - 0.4, ust - 1, "OOT", color=TURUNCU, fontweight="bold", va="top")
   sag.set_ylim(alt, ust)
   ay_ekseni(sag, VO[::2], VO[::2], fontsize=11)
   sag.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{'+' if v > 0 else '−'}%{abs(v):.0f}" if v else "0"))
   kalin(sag, f"Kohort başına fark: sıfırın üstü yüksek tahmin (gölgeli: ±%{sinir:.0f})", pad=10)
   fig.legend(loc="upper left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, borderaxespad=0.2)
   return fig
 
 
yuksek = {ad: int((p[VO] > Y[VO]).sum()) for ad, p in {**WF, "Güncel model": GUNCEL}.items()}  # yüksek tahmin sayısı
oot_hatalari = [hata_yaz(p, OOT) for p in WF.values()]
hepsi_iyi = all(wmape(Y[OOT], p[OOT]) < wmape(Y[OOT], GUNCEL[OOT]) for p in WF.values())
zayif = "Zayıf yan: " if max(yuksek[ad] for ad in WF) >= 0.75 * len(VO) else ""
slayt(9, slayt_hata,
     f"Hata güncel modelden düşük: OOT'de {hata_yaz(GUNCEL, OOT)} yerine {' ve '.join(oot_hatalari)}" if hepsi_iyi
     else f"OOT hatası: güncel model {hata_yaz(GUNCEL, OOT)}, " + ", ".join(f"{ad} {h}" for ad, h in zip(WF, oot_hatalari)),
     f"Aynı {len(VO)} kohortta kıyaslandı. {zayif}" + ", ".join(f"{ad} model {yuksek[ad]}" for ad in WF)
     + f" kohortta yüksek tahmin etti (güncel model {yuksek['Güncel model']}).")
# Slayt 10 · Trend: aylık değişim
# Kod 36 / 38
# Slayt 10 - Trend: aylık değişim
def trend_yazisi(p):
   """Grafikteki aylardan kaçında yön doğru, dönüşlerin kaçı bilindi?"""
   dogru = np.sign(np.diff(Y[VO])) == np.sign(np.diff(p[VO]))
   bilinen_donus, donus = donus_noktasi(p, VO)
   return f"{len(dogru)} aydan {dogru.sum()} tanesinde yön doğru, {donus} dönüşten {bilinen_donus} tanesi bilindi"
 
 
def slayt_trend():
   """Bir önceki aya göre değişim. Koyu çubuk: gerçekleşen; renkli çubuk: model."""
   fig, eksen = plt.subplots(1, 2, figsize=GRAFIK, sharey=True)
   fig.subplots_adjust(left=0.04, right=0.982, top=0.93, bottom=0.06, wspace=0.07)
   x = np.arange(len(VO) - 1)
   for ax, (ad, p) in zip(eksen, WF.items()):
       ax.axvspan(len(VAL) - 1.5, len(x) - 0.5, color=RENK["OOT"], lw=0, alpha=0.55)
       ax.bar(x - 0.2, np.diff(Y[VO]) * 100, width=0.38, color=RENK["GERCEK"], label="Gerçekleşen")
       ax.bar(x + 0.2, np.diff(p[VO]) * 100, width=0.38, color=RENK[ad], label=f"{ad} model")
       ax.axhline(0, color=RENK["GRI"], lw=1)
       ax.set_xlim(-0.6, len(x) - 0.5)
       ay_ekseni(ax, x[::3], VO[1:][::3])
       kalin(ax, f"{ad} model: {trend_yazisi(p)}", RENK[ad], fontsize=12.5)
       ax.text(len(VAL) - 1.35, 0.985, "OOT", transform=ax.get_xaxis_transform(), va="top", color=TURUNCU,
               fontweight="bold")
       ax.legend(frameon=False, loc="lower right", ncol=2)
   alt, ust = eksen[0].get_ylim()
   eksen[0].set_ylim(alt * 1.12, ust * 1.05)
   eksen[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1, True) if abs(v) > 1e-9 else "0"))
   return fig
 
 
slayt(10, slayt_trend, "Trend değişimi: bir önceki aya göre değişim (puan)",
     f"Yön doğru: iki çubuk aynı tarafta. Dönüş: oranın yön değiştirdiği ay. Güncel model: {trend_yazisi(GUNCEL)}.")
# Slayt 11 · Tahminler
# Kod 37 / 38
# Slayt 11 - Tahminler
def tahmin_grafigi(ax, ad, alt, ust):
   """Gerçekleşen, model, %80 hata bandı ve güncel model."""
   p, gelecek, renk, bas = WF[ad], GELECEK[ad].dropna(), RENK[ad], VAL[0]
   gercek = OLGUN_NO[OLGUN_NO >= bas]
   guncel = np.flatnonzero(np.isfinite(GUNCEL) & (np.arange(len(GUNCEL)) >= bas))
   ax.axvspan(OOT[0] - 0.5, OOT[-1] + 0.5, color=RENK["OOT"], lw=0)
   ax.axvspan(OOT[-1] + 0.5, len(kohortlar) - 0.5, color=RENK["TAHMIN"], lw=0)
   ax.plot(gercek, Y[gercek] * 100, color=RENK["GERCEK"], lw=2.6, marker="o", ms=4.5, label="Gerçekleşen", zorder=2.2)
   ax.plot(VO, p[VO] * 100, color=renk, lw=2.3, marker="o", ms=3.8, label="Model", zorder=2.3)
   ax.fill_between(gelecek.index, gelecek * BANT[ad][0], gelecek * BANT[ad][1], color=renk, alpha=0.15, lw=0,
                   label="%80 hata bandı")
   ax.plot(guncel, GUNCEL[guncel] * 100, color=RENK["GUNCEL"], lw=1.9, ls=KESIK, label="Güncel model", zorder=2.1)
   ax.plot(np.r_[VO[-1], gelecek.index], np.r_[p[VO[-1]] * 100, gelecek], color=renk, lw=2.3, marker="o", ms=4.8,
           mfc="white", mew=1.8, zorder=2.4)
   # İlk tahmin, ilk aylardaki en düşük tahmin ve son tahmin grafiğe yazılır
   ilk_iki, son = {0, int(gelecek.to_numpy()[:5].argmin())}, len(gelecek) - 1
   for i in ilk_iki | {son}:
       kayma = (0, -18) if i in ilk_iki else (0, 9) if ad == ERKEN else (-23, -3)
       ax.annotate(tr(gelecek.iloc[i], 2), (gelecek.index[i], gelecek.iloc[i]), textcoords="offset points", xytext=kayma,
                   ha="center", color=renk, fontweight="bold", fontsize=11,
                   path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
   ax.set(xlim=(bas - 0.5, TAHMIN_NO[-1] + 0.6), ylim=(alt, ust))
   ax.tick_params(axis="x", pad=8)
   yer = np.arange(bas, TAHMIN_NO[-1], 4)  # en sağdaki aya yazı konmaz, kenarda kesilir
   ay_ekseni(ax, yer, yer, fontsize=11)
   ax.yaxis.set_major_locator(MultipleLocator(0.5))
   ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"%{tr(v)}"))
   ax.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)
   ax.set_axisbelow(True)
   ax.text(OOT[0] - 0.35, ust - 0.03, "OOT", va="top", fontweight="bold", color=TURUNCU)
   ax.text(OOT[-1] + 0.65, ust - 0.03, "Tahmin", va="top", fontweight="bold", color=RENK["YESIL"])
   ax.legend(loc="lower right", bbox_to_anchor=(1.01, 0.985), ncol=4, frameon=False, fontsize=10.5, columnspacing=1.1,
             handlelength=1.6, borderaxespad=0.1)
   ax.text(0, 1.035, f"{ad} model", transform=ax.transAxes, fontweight="bold", fontsize=13.5, color=renk)
 
 
def tahmin_tablosu(ax):
   """Her kohortun tahmini, hata bandı ve güncel modelin tahmini."""
   yaz = lambda v: tr(v, 2) if np.isfinite(v) else "–"
   bant = lambda ad, v: f"{yaz(v * BANT[ad][0])} – {yaz(v * BANT[ad][1])}" if np.isfinite(v * BANT[ad][0]) else "–"
   satirlar = [("Tahmin (%)", map(ay_adi, TAHMIN_NO), "baslik", None)]  # (adı, değerler, türü, rengi)
   for ad in MODELLER:
       satirlar += [(f"{ad} model", map(yaz, GELECEK[ad]), "model", RENK[ad]),
                    ("%80 hata bandı", [bant(ad, v) for v in GELECEK[ad]], "bant", RENK[ad])]
   satirlar.append(("Güncel model", map(yaz, GUNCEL[TAHMIN_NO] * 100), "guncel", RENK["GUNCEL"]))
   ilk = 0.15  # ilk kolonun genişliği
   en = (1 - ilk) / len(TAHMIN_NO)
   for y, (ad, degerler, tur, renk) in enumerate(satirlar):
       if tur in ("model", "bant"):
           ax.axhspan(y - 0.5, y + 0.5, color=renk, alpha=0.09, lw=0)
       if tur != "model":
           ax.axhline(y + 0.5, color=RENK["GRI"] if tur == "baslik" else RENK["IZGARA"], lw=1)
       bicim = {"va": "center", "fontsize": 10.5 if tur == "bant" else 12,
                "fontweight": "bold" if tur in ("baslik", "model") else "normal",
                "color": renk if tur in ("model", "guncel") else RENK["YAZI"]}
       ax.text(0.008, y, ad, **bicim)
       for i, deger in enumerate(degerler):
           ax.text(ilk + (i + 0.5) * en, y, deger, ha="center", **bicim)
   ax.set(xlim=(0, 1), ylim=(len(satirlar) - 0.5, -0.5))
   ax.axis("off")
 
 
def slayt_tahminler():
   """Üstte iki modelin grafiği, altta tahmin tablosu."""
   fig, bas = plt.figure(figsize=GRAFIK), VAL[0]
   bantlar = np.concatenate([GELECEK[ad].to_numpy() * k for ad in MODELLER for k in (*BANT[ad], 1)])
   tumu = np.concatenate([Y[bas:] * 100, GUNCEL[bas:] * 100, bantlar, *[p[VO] * 100 for p in WF.values()]])
   alt, ust = np.floor(np.nanmin(tumu) * 2) / 2, np.nanmax(tumu) + 0.15
   for j, ad in enumerate(MODELLER):
       tahmin_grafigi(fig.add_axes([0.035 + 0.503 * j, 0.37, 0.455, 0.55]), ad, alt, ust)
   tahmin_tablosu(fig.add_axes([0.005, 0.005, 0.99, 0.29]))
   return fig
 
 
def tahmin_dipnotu():
   """Biriken 90+ tahmini geçtiyse ve öncüller eğitimde görülenden yüksekse uyarır."""
   gecen = {}  # tahmini aşılan model(ler) → aylar
   for j, i in enumerate(TAHMIN_NO):
       asilan = [ad for ad in MODELLER if BIRIKEN[i] > GELECEK[ad].iloc[j]]
       if asilan:
           kim = "iki tahminin de" if len(asilan) == 2 else f"{asilan[0]} tahminin"
           gecen.setdefault(kim, []).append(f"{ay_adi(i)} (%{tr(BIRIKEN[i], 2)})")
   onculler = {kolon_adi(g) for m in MODELLER.values() for g in m.girdi if g in ONCUL_KODLARI}
   yuksek_no = [i for i in TAHMIN_NO if any(kohortlar[k].iloc[i] > kohortlar[k].iloc[OLGUN_NO].max() for k in onculler)]
   sona_kadar = len(yuksek_no) > 1 and yuksek_no == list(TAHMIN_NO[-len(yuksek_no):])
   aylar = f"{ay_adi(yuksek_no[0])} ve sonrası" if sona_kadar else ", ".join(map(ay_adi, yuksek_no))
   notlar = []
   if gecen:
       notlar.append("Biriken 90+ şimdiden " + "; ".join(f"{k} üstünde: {', '.join(v)}" for k, v in gecen.items()) + ".")
   if yuksek_no:
       notlar.append(f"Öncüller eğitimdekinden yüksek: {aylar}.")
   return " ".join(notlar)
 
 
slayt(11, slayt_tahminler, "Tahminler", "Hata (WMAPE), validasyon / OOT: " + "  ·  ".join(
   f"{ad} {hata_yaz(p, VAL)} / {hata_yaz(p, OOT)}" for ad, p in {**WF, "güncel model": GUNCEL}.items()), tahmin_dipnotu())
# Sunumu PDF olarak kaydet
# Kod 38 / 38
# 18.1 SUNUMU PDF OLARAK KAYDET
def sunumu_kaydet(dosya):
   """Bütün slaytları sırasıyla tek PDF dosyasına yazar."""
   with plt.rc_context({**STIL, "pdf.fonttype": 42}), PdfPages(dosya) as pdf:
       for no in sorted(SLAYTLAR):
           sayfa = sayfa_ciz(no)
           pdf.savefig(sayfa, dpi=200, facecolor="white")
           plt.close(sayfa)
 
 
sart(len(SLAYTLAR) == SLAYT_SAYISI, f"{SLAYT_SAYISI} slayttan {len(SLAYTLAR)} tanesi çizildi; defteri baştan çalıştırın.")
if CONFIG["SUNUM_PDF"]:
   try:
       sunumu_kaydet(CONFIG["SUNUM_PDF"])
       print(f"{len(SLAYTLAR)} slayt kaydedildi: {CONFIG['SUNUM_PDF']}")
   except OSError as hata:  # dosya açık ya da klasöre yazma izni yok
       print(f"PDF kaydedilemedi ({hata}). Dosya açıksa kapatın ya da SUNUM_PDF'te başka bir ad verin.")
else:
   print("PDF kapalı (SUNUM_PDF = None).")