# L12M90 – V25 güncel (regresyon modeli)

**Amaç:** Bir başvuru ayının (kohort) 12. ayda 90+ gecikmeye düşen tutar oranını (**90_12**) erken gecikmelerden **regresyonla** tahmin etmek. Oran modeli ve makro değişken yoktur.

`90_12 = sabit × girdi₁^üs₁ × girdi₂^üs₂ × …` (logaritmalı doğrusal regresyon, en az 2 girdi)

v15'in regresyon yaklaşımı, v25_1'in düzeni, karar skoru, kuralları ve puan kartıyla birleştirilmiştir. İki model kurulur: **2 aylık** (en geç 2. ay bilgisi) ve **4 aylık** (en geç 4. ay bilgisi).

### Nasıl kullanılır?

1. **Yalnız Bölüm 2'yi değiştirin**, defteri baştan sona çalıştırın (yaklaşık 5 dakika). Model yeniden seçilir; tablolar ve yorum kendiliğinden yenilenir.
2. **Aylık kullanımda** `DONDUR = True` yapın; model sabit kalır, yalnız katsayılar yenilenir.
3. Hatalı ayar girilirse defter hemen durur ve nedenini yazar.

| Ne değiştirmek istiyorsunuz? | Ayar | Varsayılan |
|---|---|---|
| Eğitimin başladığı ay | `BASLANGIC` | 2023-02 |
| En az eğitim süresi | `MIN_TRAIN` | 8 kohort |
| Validasyonun, fold'un ve OOT'nin uzunluğu | `VAL_AY`, `FOLD_AY`, `OOT_AY` | hepsi (11 kohort), 5 ay, 6 ay |
| Modellerin ayı | `MODEL_AYLARI` | 2 ve 4 |
| Regresyon aileleri ve cezalar | `AILELER`, `CEZALAR` | dört aile, dört ceza |
| Logaritmalı regresyon | `LOG_DONUSUM` | açık |
| Girdi sayısı | `MIN_GIRDI`, `MAX_GIRDI` | en az 2, en çok 3 (`None` → sınırsız) |
| Karar skoru, kurallar, geçme notu | `AGIRLIK`, `KURALLAR`, `GECME_NOTU` | aşağıdaki tablo |

Eğitim ile tahmin arasındaki boşluk ayar değildir; modelin ayından hesaplanır (2 aylıkta 9, 4 aylıkta 7 kohort). Böylece sonucu o gün bilinmeyen bir kohort eğitime giremez.

**Akış:** 1 Kütüphaneler → 2 Ayarlar → 3 Veri çekme → 4 Veri hazırlama → 5 Eğitim, validasyon, OOT → 6 Regresyon motoru → 7 Ölçüler ve skor → 8 Aday taraması → 9 Model seçimi → 10 Formüller → 11 Performans → 12 İstatistik testleri → 13 Sızıntı ve aşırı uyum → 14 Duyarlılık → 15 Puan kartı → 16 Gelecek tahmini → 17 Özet

### Karar skoru, kurallar ve geçme notu (varsayılan)

| Karar skoru (düşük iyi) | Ayar | Ağırlık |
|---|---|---|
| Validasyon hatası | `WMAPE` | %40 |
| Kaçırılan trend (yön ve değişim) | `TREND_KAYBI` | %30 |
| Validasyonun kötü yarısındaki hata | `EN_KOTU` | %15 |
| Sürekli yüksek ya da düşük tahmin | `MUTLAK_SAPMA` | %10 |
| Gerçekten fazla ya da az oynama | `OYNAKLIK_FARKI` | %5 |

| Karar kuralı | Ayar | Sınır |
|---|---|---|
| 1. Katsayı yönü doğru; başvuru metriği iki yarıda da hatayı düşürür | sabit | zorunlu |
| 2. Tek girdiye bağımlı değil | `TEK_GIRDI_PAYI_MAX` | en etkili girdinin payı en çok %80, zorunlu |
| 3. Aşırı uyum yok | `ASIRI_UYUM_MAX`, `ARALIK_KATI_MAX` | en çok 2 kat, 2 kat |
| 4. Naif tahminden iyi | `NAIFTEN_IYI` | aranır |
| 5. Aylık trendi yakalıyor | `YON_MIN`, `KOR_MIN` | yön en az %60, korelasyon en az %50 |
| 6. Gerçekleşenden sapma | `KOTU_YARI_MAX`, `SINIR_ICI_MIN` | kötü yarıda hata en çok %15; kohortların en az %80'i ±%15 içinde |
| 7. Güncel modelden iyi | `IYILESME_MIN` | en az %5 düşük hata |

**Geçme notu:** puan kartında **80 / 100** (`GECME_NOTU`); ölçüleri ve ağırlıkları Bölüm 2.3'tedir. Geçme notu model seçimini etkilemez. Ayar değişirse geçerli değerler Bölüm 2.5'teki tablolarda kendiliğinden yenilenir.

### Varsayılan ayarlarla sonuç (28.12.2026)

| | 2 aylık | 4 aylık | Güncel model |
|---|---|---|---|
| Formül (oranlar %) | 1,997 × 20_2^0,291 × 30_2^0,159 | 0,801 × 20_3^0,464 × 20_4^0,355 | - |
| Validasyon hatası | %11,0 | %6,9 | %12,6 |
| OOT hatası | %14,5 | %14,2 | %19,3 |
| Bilinen dönüş | 6/7 | 7/7 | 7/7 |
| Yüksek tahmin | 17/17 | 17/17 | 17/17 |
| Geçtiği karar kuralı | 6/7 | 7/7 | - |
| Puan (geçme notu 80) | 67,5 – kaldı | 78,0 – kaldı | - |

**Girdi sınırı seçimi nasıl etkiliyor?** `MAX_GIRDI` 2 ya da 3 iken yukarıdaki iki model seçilir. 4 ya da sınırsızda 4 aylık model yine aynıdır (5 girdiye kadar denendi); 2 aylıkta 20_2 + 30_2 + 45_2 + KKB3 seçilir, ama OOT hatası %19,3'e çıktığı için OOT kontrolünü geçemez.

**Kısaca:** İki regresyon da OOT'de güncel modelden daha az hata yapıyor ve trendi yakalıyor. Ama hep yüksek tahmin ediyorlar ve geçme notuna ulaşamıyorlar. Ayar ya da veri değişirse güncel sonuç Bölüm 17'dedir.



## 1 - Kütüphaneler

# 1 - KÜTÜPHANELER
import warnings  # istatistik testlerinin bilgi uyarılarını susturur
from collections import Counter, namedtuple  # sayaç; model tanımı
from itertools import combinations  # aday girdi grupları; işaret denemeleri

import numpy as np  # dizi hesapları
import pandas as pd  # tablo işlemleri
import matplotlib.pyplot as plt  # grafikler
import matplotlib.dates as mdates  # tarih ekseni
import statsmodels.api as sm  # HAC standart hatası (istatistik testleri)
from IPython.display import Markdown, display  # tablo ve yazı gösterir
from matplotlib.patches import Patch  # lejant kutusu
from matplotlib.ticker import FuncFormatter  # eksen sayı biçimi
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


## 2 - Ayarlar

**Elle değiştirilecek her şey bu bölümdedir.**

### 2.1 Ayarlar

`None` yazılan sınır kapalıdır. Eğitim ile tahmin arasındaki boşluk burada yoktur; Bölüm 5'te modelin ayından hesaplanır.


# 2.1 AYARLAR
CONFIG = {
    # --- Veri ---
    "VERI_DOSYASI": "df_raw.xlsx",   # Dataiku dışında okunan dosya
    "BILGI_AYI": "2026-12",          # içinde bulunulan ay; bu ay ve sonrası bilinmiyor sayılır. Yeni ayda bir ilerletin

    # --- Eğitim, validasyon ve OOT ---
    "BASLANGIC": 202302,             # eğitimin başladığı kohort (yyyyaa)
    "MIN_TRAIN": 8,                  # her fold'da en az bu kadar sonucu belli kohortla eğitim
    "MIN_TRAIN_ALT": 4,              # validasyona yeterli kohort kalmazsa MIN_TRAIN en çok buraya kadar kısalır
    "VAL_AY": None,                  # validasyondaki kohort sayısı; None → eğitimden OOT'ye kadar olanların hepsi
    "FOLD_AY": 5,                    # bir validasyon fold'unda tahmin edilen ay sayısı
    "MIN_FOLD": 3,                   # validasyonda en az fold sayısı; az kalırsa FOLD_AY kendiliğinden kısalır
    "OOT_AY": 6,                     # OOT: sonucu belli son 6 kohort, seçimde kullanılmaz

    # --- Regresyon modelleri ve aday havuzu ---
    "MODEL_AYLARI": (2, 4),          # iki modelin kullanabileceği en geç öncül ayı (2 ile 6 arası, küçükten büyüğe)
    "MIN_GIRDI": 2,                  # en az farklı girdi sayısı (katsayısı sıfır olan girdi sayılmaz)
    "MAX_GIRDI": 3,                  # en çok girdi sayısı (None → sınırsız, çok yavaş); en az biri öncül, en çok biri metrik
    "HARIC_GIRDILER": (),            # havuzdan çıkarılacak girdiler; örnek: ("75_4", "KKB", "KKB3")
    "AILELER": ("Doğrusal", "Ridge", "Lasso", "ElasticNet"),  # denenecek regresyon aileleri
    "CEZALAR": (0.03, 0.1, 0.3, 1.0),  # katsayıları küçülten ceza seçenekleri (doğrusal regresyonda ceza yoktur)
    "LOG_DONUSUM": True,             # True → 90_12 = sabit × girdi₁^üs₁ × girdi₂^üs₂; False → toplamalı formül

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
    "DONUK": {                       # 28.12.2026'da seçilen modeller: model ayı → (girdiler, aile, ceza)
        2: (["20_2", "30_2"], "Ridge", 1.0),
        4: (["20_3", "20_4"], "Ridge", 0.3),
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
}


### 2.2 Güncel modelin tahminleri

Yeni ayda, bugün kullanılan modelin yeni tahmini buraya eklenir.


# 2.2 GÜNCEL MODELİN TAHMİNLERİ
GUNCEL_MODEL = {  # bugün kullanılan modelin tahminleri (%): yıl → ocaktan başlayarak aylar
    2023: [1.54, 1.86, 1.95, 1.71, 1.83, 1.87, 2.25, 2.23, 2.06, 2.08, 2.08, 2.03],
    2024: [1.9, 1.8, 1.8, 1.58, 2.13, 2.35, 2.48, 2.3, 2.01, 2.26, 2.24, 1.78],
    2025: [1.59, 1.54, 1.76, 1.91, 1.76, 1.78, 1.93, 2.09, 2.05, 2.13, 1.87, 1.81],
    2026: [1.83, 1.65, 1.69, 1.77, 1.92, 2.09, 2.84],
}


### 2.3 Puan kartı

Her satırda ağırlık ve iki sınır vardır. **Doğrusal** ölçüde iki sınırın arası doğru orantılı puan alır. **Basamak** ölçüde (p değerleri) ilk sınırı sağlayan tam, yalnız ikinciyi sağlayan yarım puan alır. Ağırlıkların toplamı 100 olmalıdır.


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


### 2.4 Sabitler ve küçük yardımcılar

Buradan sonrasında değiştirilecek bir ayar yoktur. Bu hücre ayarları kontrol eder, kolon adlarını ve sayı yazımını tanımlar.


# 2.4 SABİTLER VE YARDIMCILAR
KURAL = CONFIG["KURALLAR"]

# Öncül kodu: "20_2" = 2. ayda 20+ gün gecikmedeki tutarın oranı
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
    sart(1 <= c["MIN_GIRDI"] <= (c["MAX_GIRDI"] or np.inf), "1 ≤ MIN_GIRDI ≤ MAX_GIRDI olmalı (MAX_GIRDI: None → sınırsız).")
    sart(c["MAX_GIRDI"] != 1 or c["KURALLAR"]["TEK_GIRDI_PAYI_MAX"] is None,
         "Tek girdili model denemek için TEK_GIRDI_PAYI_MAX da None olmalı.")
    sart(c["AILELER"] and set(c["AILELER"]) <= set(L1_PAYI), f"AILELER şunlardan seçilmeli: {list(L1_PAYI)}")
    sart(all(v > 0 for v in c["CEZALAR"]), "CEZALAR sıfırdan büyük olmalı.")
    sart(0 <= c["KOMSU_PAYI"] <= 1, "KOMSU_PAYI 0 ile 1 arasında olmalı.")
    sart(set(c["HARIC_GIRDILER"]) <= girdiler, f"HARIC_GIRDILER şunlardan seçilmeli: {sorted(girdiler)}")
    sart(c["MIN_TREND_KOHORT"] >= 6, "MIN_TREND_KOHORT en az 6 olmalı.")


ayar_kontrol()
MODEL_AY = {f"{b} aylık": b for b in CONFIG["MODEL_AYLARI"]}  # model adı → en geç öncül ayı
ERKEN, GEC = MODEL_AY  # "2 aylık", "4 aylık"
SON_AY = max(MODEL_AY.values())
OLGUNLASMA_AY = oncul_ay(HEDEF_KODU)  # hedefin kesinleştiği ay: 12
ONCUL_KODLARI = [k for k in TUM_ONCULLER if oncul_ay(k) <= SON_AY]  # modelin ayından sonraki öncül hiç okunmaz
ILK_AY = min(map(oncul_ay, ONCUL_KODLARI))  # en erken öncül ayı
GIRDI_AYI = {**{k: oncul_ay(k) for k in ONCUL_KODLARI}, **{k: 0 for k in TUM_METRIKLER}}  # girdinin bilindiği ay
# aday havuzu
ADAY_ONCUL = [k for k in ONCUL_KODLARI if k not in CONFIG["HARIC_GIRDILER"]]
ADAY_METRIK = [k for k in TUM_METRIKLER if k not in CONFIG["HARIC_GIRDILER"]]


def oncul_kolon(kod):
    """Öncül kodunun verideki kolon adı."""
    return f"KK_TAKIP_{kod}_TUTARSAL"


def kolon_adi(kod):
    """Öncül ya da başvuru metriği kodunun verideki kolon adı."""
    return TUM_METRIKLER[kod] if kod in TUM_METRIKLER else oncul_kolon(kod)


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


def rastgele():
    """Sabit tohumlu rastgele sayı üreteci."""
    return np.random.default_rng(CONFIG["TOHUM"])


print(f"Regresyon modelleri: {ERKEN} ve {GEC} | aileler:", *CONFIG["AILELER"])
print("Aday öncüller:", *ADAY_ONCUL, "| Aday metrikler:", *ADAY_METRIK)



### 2.5 Karar ayarlarının tablosu

Tablolar 2.1'deki değerlerden kendiliğinden oluşur; ayarı değiştirince burası da değişir.

* **Ağırlıklar** kuralları geçen adayları sıralar. Skor düşükse aday iyidir.
* **Kurallar** adayları eler. Hepsine yalnız validasyonda bakılır; güncel modelden iyi olma şartı OOT kontrolünde de aranır.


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
        ("MIN_GIRDI", "En az farklı girdi; katsayıları her fold'da sıfırdan farklı", CONFIG["MIN_GIRDI"]),
        ("MAX_GIRDI", "En çok girdi", CONFIG["MAX_GIRDI"] or "sınırsız"),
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


    ## 3 - Veri çekme

Dataiku'da `df` hazır gelir; dışarıda `VERI_DOSYASI` okunur. Model tutarsaldır, adetsel kolonlar atılır.


# 3 - VERİ ÇEKME (VERI_DOSYASI değişirse çekirdeği yeniden başlatın; bellekte df varsa yeniden okunmaz)
if "df" not in globals():
    df = pd.read_excel(CONFIG["VERI_DOSYASI"])
df = df.drop(columns=df.filter(regex="_ADETSEL$").columns)
print(f"{df.shape[0]} dönem, {df.shape[1]} kolon")
with pd.option_context("display.max_columns", 12):
    display(df.head())


    ## 4 - Veri hazırlama

* `BASLANGIC`'tan önceki kohortlar kullanılmaz. Tek istisna başvuru metriklerinin 3 aylık ortalamasıdır: ilk iki kohort, önceki iki ayın metriğini de kullanır.
* **Henüz yaşanmamış her değer silinir.** 12 ayı dolmamış kohortun hedefi ve ayı dolmamış öncüller boş bırakılır.
* 12 ayı dolduğu hâlde hedefi boş, 0 ya da 1'den büyükse defter durur; bozuk kayıt sessizce elenmez.
* Tabloda **aykırı:** ortancadan 3 sapmadan (MAD) uzak kohort. **Aralık dışı:** yeni kohortlarda, eğitimde görülmemiş kadar düşük ya da yüksek değer sayısı.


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
    return t


kohortlar = kohort_tablosu(CONFIG["BASLANGIC"])
sart(not CONFIG["LOG_DONUSUM"] or not (kohortlar[METRIK_KOLONLARI] <= 0).any().any(),
     "LOG_DONUSUM için bütün girdiler sıfırdan büyük olmalı.")

# 4.4 Sık kullanılan diziler (kohortlar ardışık ay olduğu için satır sırası = ay sırası)
DONEM = kohortlar["DONEM_1"].to_numpy()  # 202302, 202303, ...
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
