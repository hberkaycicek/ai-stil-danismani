# L12M90 – Model V26_1 · Kodlar

# Çalıştırmadan önce: df_raw.xlsx, defterle aynı klasörde olmalı.

# Hücre hücre çalıştırmak için: "Kod 1"den "Kod 44"e kadar her "Kod" başlığının altındaki bölümü sırayla ayrı bir hücreye yapıştırın.

# Tek seferde çalıştırmak için: belgenin tamamını seçip tek hücreye yapıştırın. Başlıklar # ile başladığı için kod sayılmaz.

# V25_1 ile V26_1'in kodu aynıdır; yalnız Kod 2'deki MAKRO satırı değişir (False: V25, True: V26).

# Gerekli paketler: pandas (2.1 ve üstü), openpyxl, numpy, scipy, scikit-learn, statsmodels, matplotlib, threadpoolctl, pillow; PPTX için python-pptx

# 1 - Kütüphaneler

# Kod 1 / 44

# 1 - KÜTÜPHANELER

import io  # grafikleri bellekte resme çevirir

import textwrap  # uzun yazıyı satırlara böler

import warnings  # istatistik testlerinin bilgi uyarılarını susturur

from collections import Counter, namedtuple  # sayaç; model tanımı

from contextlib import contextmanager  # bir ayarı geçici değiştirip geri alır

from functools import lru_cache  # aynı hesabı tekrar yapmamak için hafıza

from itertools import combinations_with_replacement  # aday öncül gruplarını üretir

import numpy as np  # dizi hesapları

import pandas as pd  # tablo işlemleri

import matplotlib.pyplot as plt  # grafikler

import matplotlib.dates as mdates  # tarih ekseni

import matplotlib.patheffects as pe  # grafik etiketlerine beyaz kenar

import statsmodels.api as sm  # regresyon ve HAC standart hatası

from IPython.display import Markdown, display  # tablo ve yazı gösterir

from matplotlib import font_manager  # yazı tipi seçimi

from matplotlib.lines import Line2D  # lejant çizgisi

from matplotlib.patches import Patch  # lejant kutusu

from matplotlib.ticker import FuncFormatter, MultipleLocator  # eksen sayı biçimi

from PIL import Image, ImageDraw, ImageFont  # sunum sayfaları

from scipy import stats  # istatistik testleri

# kıyas için makine öğrenmesi modelleri

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor

from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVR

from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan  # hata tanı testleri

from statsmodels.stats.outliers_influence import variance_inflation_factor  # girdiler birbirini tekrar ediyor mu?

from statsmodels.tsa.stattools import adfuller, kpss  # durağanlık testleri

from threadpoolctl import threadpool_limits

threadpool_limits(1)  # matrisler küçük; tek iş parçacığı daha hızlı

pd.set_option("display.max_columns", 60, "display.width", 250)  # geniş tablolar kesilmeden görünsün

# tablo renklendirme (Styler.map) pandas 2.1 ile geldi

if tuple(int(x) for x in pd.__version__.split(".")[:2]) < (2, 1):

    raise ImportError(f"pandas 2.1 ya da üstü gerekir; kurulu sürüm {pd.__version__}.")

# 2 - Ayarlar

# 2.1 Ayarlar

# Kod 2 / 44

# 2.1 AYARLAR

CONFIG = {

    # --- Sürüm ve veri ---

    "MAKRO": True,                 # False → V25 (makrosuz), True → V26 (politika faizi değişimi girdi)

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

    # --- Modeller ve aday havuzu ---

    "MODEL_AYLARI": (2, 4),          # iki modelin kullanabileceği en geç öncül ayı (2 ile 6 arası, küçükten büyüğe)

    "MIN_GIRDI": 2,                  # faiz dışında en az farklı girdi sayısı

    "MAX_ONCUL": 3,                  # bir modele en çok 3 öncül girer; aynısı iki kez girebilir (ağırlık)

    "HARIC_GIRDILER": (),            # havuzdan çıkarılacak girdiler; örnek: ("75_4", "KKB", "KKB3")

    "CEZALAR": (0.03, 0.1, 0.3, 1.0),    # faiz ve metrik katsayısını küçülten ceza (ridge) seçenekleri

    "NOKTALAR": (0.40, 0.45, 0.50),  # dönüşüm oranının alındığı nokta seçenekleri; 0,50 = ortanca

    "ILK_NOKTA": 0.50,               # aday taramasında kullanılan nokta

    "FAIZ_PENCERE": (9, 12),         # ΔFaiz = bugünkü faiz − 9 ve 12 ay önceki faizlerin ortalaması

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

    # --- OOT kontrolü ve yedek model ---

    "OOT_KONTROLU": True,            # seçilen model OOT'de bir kez sınansın mı?

    "YEDEK": {                       # kontrolü geçemezse kullanılacak yapı: model ayı → (öncüller, ceza)

        2: (["20_2", "20_2", "30_2"], 0.1),

        4: (["20_4", "20_4", "45_4"], 0.1),

    },

    # --- Modeli sabitleme (aylık kullanım) ---

    "DONDUR": False,                 # False → model ayarlara göre yeniden seçilir. True → DONUK'taki model kullanılır

    "DONUK": {                       # 27.12.2026'da seçilen modeller: model ayı → (öncüller, ceza, nokta)

        "V25": {2: (["20_2", "20_2", "30_2"], 0.1, 0.40), 4: (["30_2", "20_4", "20_4"], 0.1, 0.40)},

        "V26": {2: (["20_2", "20_2", "30_2"], 0.1, 0.40), 4: (["20_4", "20_4", "45_4"], 0.1, 0.50)},

    },

    "CANLI_BASLANGIC": 202512,       # hiçbir seçime girmemiş ilk kohort; canlı sınav buradan başlar

    "CANLI_MIN_KOHORT": 6,           # canlı sınav için sonucu gelmiş en az kohort

    "CANLI_SAPMA_MAX": 5.0,          # canlı sınavda ortalama sapma en çok %5

    # --- Testler ve puan ---

    "GECME_NOTU": 80,                # puan kartında geçme notu (100 üzerinden)

    "TOHUM": 25,                     # rastgele sayı tohumu; aynı sayı aynı sonucu verir

    "TEKRAR": 200,                   # hedef karıştırma, sahte faiz ve kararlılık testlerinin tekrar sayısı

    "SAHTE_ARAMA": 100,              # sahte girdilerle baştan yapılan arama sayısı

    "BLOK_AY": 2,                    # yardımcı testlerdeki blok çapraz doğrulamanın blok uzunluğu

    "BLOK_MIN_TRAIN": 6,             # yardımcı testlerde en az eğitim kohortu

    "FAIZ_PENCERE_DENEME": ((6,), (9,), (12,), (6, 12)),    # duyarlılıkta denenen öteki faiz pencereleri

    "DUZEN_DENEME": {                # seçilen model bu düzenlerin bütün birleşimlerinde sınanır (Bölüm 15.4)

        "BASLANGIC": (202301, 202302, 202303, 202304, 202305, 202306, 202307),

        "FOLD_AY": (2, 3, 4, 5),

        "OOT_AY": (4, 5, 6, 7, 8, 9, 10, 11, 12),

    },

    "MIN_TREND_KOHORT": 8,           # bundan az kohortta trend ölçülmez; validasyon da en az bu kadar olmalı

    "YON_TOLERANSI": 0.0005,         # 0,05 puandan küçük aylık değişim "yatay" sayılır

    # --- Sunum ---

    "RENK_ATAMA": 202607,            # tahmin grafiğinde işaretlenen renk atama güncellemesi; None → işaret yok

    "SUNUM_KAYDET": True,            # sunum PDF ve PPTX olarak kaydedilsin mi? (öncekinin üzerine yazar)

}

# 2.2 Elle güncellenen veri tabloları

# Kod 3 / 44

# 2.2 VERİ TABLOLARI

FAIZ_KARAR = {  # TCMB 1 hafta vadeli repo faizi: karar ayı → yeni oran (%)

    "2020-01": 11.25, "2020-02": 10.75, "2020-03": 9.75, "2020-04": 8.75, "2020-05": 8.25, "2020-09": 10.25,

    "2020-11": 15, "2020-12": 17, "2021-03": 19, "2021-09": 18, "2021-10": 16, "2021-11": 15, "2021-12": 14,

    "2022-08": 13, "2022-09": 12, "2022-10": 10.5, "2022-11": 9, "2023-02": 8.5, "2023-06": 15, "2023-07": 17.5,

    "2023-08": 25, "2023-09": 30, "2023-10": 35, "2023-11": 40, "2023-12": 42.5, "2024-01": 45, "2024-03": 50,

    "2024-12": 47.5, "2025-01": 45, "2025-03": 42.5, "2025-04": 46, "2025-07": 43, "2025-09": 40.5,

    "2025-10": 39.5, "2025-12": 38, "2026-01": 37, "2026-10": 36,

}

GUNCEL_MODEL = {  # bugün kullanılan modelin tahminleri (%): yıl → ocaktan başlayarak aylar

    2023: [1.54, 1.86, 1.95, 1.71, 1.83, 1.87, 2.25, 2.23, 2.06, 2.08, 2.08, 2.03],

    2024: [1.9, 1.8, 1.8, 1.58, 2.13, 2.35, 2.48, 2.3, 2.01, 2.26, 2.24, 1.78],

    2025: [1.59, 1.54, 1.76, 1.91, 1.76, 1.78, 1.93, 2.09, 2.05, 2.13, 1.87, 1.81],

    2026: [1.83, 1.65, 1.69, 1.77, 1.92, 2.09, 2.84],

}

# 2.3 Puan kartı

# Kod 4 / 44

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

# Kod 5 / 44

# 2.4 SABİTLER VE YARDIMCILAR

MAKRO = CONFIG["MAKRO"]

SURUM = "V26" if MAKRO else "V25"

KURAL = CONFIG["KURALLAR"]

# Öncül kodu: "20_2" = 2. ayda 20+ gün gecikmedeki tutarın oranı

TUM_ONCULLER = ["20_2", "30_2", "45_2", "20_3", "30_3", "45_3", "60_3", "20_4", "30_4", "45_4", "60_4", "75_4",

                "30_5", "45_5", "60_5", "30_6", "45_6", "60_6"]

HEDEF_KODU = "90_12"  # hedef: 12. ayda 90+ gün gecikme

LIMIT_USD = "TOPLAM_ONAYLANAN_LIMIT_USD"

# Başvuru anında bilinen metrikler; sonunda "3" olan, 3 aylık ortalamasıdır

METRIK_KOLON = {"KKB": "KKB_SKOR_O0120", "MM": "MM_SKOR", "PD": "KALIBRE_PD_AGIRLIKLI", "LIMIT": "ORTALAMA_LIMIT"}

TUM_METRIKLER = {**METRIK_KOLON, **{f"{k}3": f"{v}_ORT3" for k, v in METRIK_KOLON.items()}}

# Cezanın ölçeği: sabittir, veriden öğrenilmez

OLCEK = {"ΔFaiz": 20.0, "KKB": 20.0, "KKB3": 20.0, "MM": 0.01, "MM3": 0.01, "PD": 0.004, "PD3": 0.004,

         "LIMIT": 150.0, "LIMIT3": 150.0}

# Beklenen yön: faiz ve PD artınca dönüşüm artar, KKB skoru artınca düşer; MM ve limitte yön aranmaz

BEKLENEN_YON = {"ΔFaiz": 1, "KKB": -1, "KKB3": -1, "PD": 1, "PD3": 1}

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

    sart(1 <= c["MAX_ONCUL"] <= 4 and 1 <= c["MIN_GIRDI"] <= c["MAX_ONCUL"],

         "MAX_ONCUL 1-4 arası, MIN_GIRDI 1 ile MAX_ONCUL arası olmalı.")

    sart(all(0 < q < 1 for q in (*c["NOKTALAR"], c["ILK_NOKTA"])), "NOKTALAR ve ILK_NOKTA 0 ile 1 arasında olmalı.")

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

    "GERCEK": "#14213D", "MAVI": "#2F6DB5", "YESIL": "#22805F", "GUNCEL": "#C8102E", "GRI": "#A3ACBA",

    "TURUNCU": "#B4581A", "MOR": "#6E4BA8", "YAZI": "#4A5568", "IZGARA": "#C6CCD7", "OOT": "#F6E3D3",

    "TAHMIN": "#E8F3EE", "EGITIM": "#B9CBEA", "BOSLUK": "#E6D5BA", "SOLUK": "#AEB8C8", "KUTU": "#F1F4F8",

    "SERIT": "#EEF2F7", ERKEN: "#2F6DB5", GEC: "#22805F"  # 2 aylık model mavi, 4 aylık model yeşil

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

print(f"{SURUM} | politika faizi {'girdi' if MAKRO else 'kullanılmıyor'} | modeller: {ERKEN} ve {GEC}")

print("Aday öncüller:", *ADAY_ONCUL, "| Aday metrikler:", *ADAY_METRIK)

# 2.5 Karar ayarlarının tablosu

# Kod 6 / 44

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

    sabit = [("Katsayıların yönü beklendiği gibi" + (" (faiz her fold'da artı)" if MAKRO else "")),

             "Başvuru metriği validasyonun iki yarısında da hatayı düşürür"]

    sinirlar += [{"AYAR": "(sabit)", "KURAL": k, "SINIR": "kapatılamaz"} for k in sabit]

    oteki = [

        ("MIN_GIRDI", "Faiz dışında en az farklı girdi" if MAKRO else "En az farklı girdi", CONFIG["MIN_GIRDI"]),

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

# Kod 7 / 44

# 3 - VERİ ÇEKME (VERI_DOSYASI değişirse çekirdeği yeniden başlatın; bellekte df varsa yeniden okunmaz)

if "df" not in globals():

    df = pd.read_excel(CONFIG["VERI_DOSYASI"])

df = df.drop(columns=df.filter(regex="_ADETSEL$").columns)

print(f"{df.shape[0]} dönem, {df.shape[1]} kolon")

with pd.option_context("display.max_columns", 12):

    display(df.head())

# 4 - Veri hazırlama

# Kod 8 / 44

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

# 5 - Eğitim, validasyon ve OOT

# Kod 9 / 44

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

# 6 - Politika faizi değişimi (ΔFaiz)

# Kod 10 / 44

# 6 - POLİTİKA FAİZİ DEĞİŞİMİ (ΔFaiz)

FAIZ = pd.Series({pd.Period(ay, "M"): float(oran) for ay, oran in FAIZ_KARAR.items()})

# ay ay seri; karar olmayan ayda önceki oran sürer, bilgi ayı ve sonrası yoktur

FAIZ = FAIZ.reindex(pd.period_range(FAIZ.index[0], BILGI - 1, freq="M")).ffill()

def faiz_kolonu(b):

    """b. ay modelinin ΔFaiz kolonunun adı."""

    return f"FAIZ_{b}"

def faiz_degisimi(aylar, b, faiz=None):

    """Her kohort için ΔFaiz (puan): kohort + b ayındaki faiz eksi FAIZ_PENCERE ay önceki faizlerin ortalaması."""

    faiz = FAIZ if faiz is None else faiz

    dizi = faiz.to_numpy()

    son = pd.PeriodIndex(aylar, freq="M").asi8 + b - faiz.index[0].ordinal  # kohort + b ayının serideki sırası

    def onceki(w):

        """Faizin w ay önceki değeri."""

        return dizi[np.clip(son - w, 0, len(dizi) - 1)]

    degisim = onceki(0) - np.mean([onceki(w) for w in CONFIG["FAIZ_PENCERE"]], axis=0)

    return np.where(son < len(dizi), degisim, np.nan)  # henüz yaşanmamış ay: boş

def faiz_ekle(veri, faiz=None):

    """Tabloya her model ayı için bir ΔFaiz kolonu ekler (V25'te bir şey eklemez)."""

    for b in range(ILK_AY, SON_AY + 1) if MAKRO else ():

        veri[faiz_kolonu(b)] = faiz_degisimi(veri["AY"], b, faiz)

    return veri

FAIZ_KOLONLARI = [faiz_kolonu(b) for b in range(ILK_AY, SON_AY + 1)] if MAKRO else []

PENCERE_YAZI = "-".join(map(str, CONFIG["FAIZ_PENCERE"]))  # grafik yazıları için: "9-12"

faiz_ekle(kohortlar)

@contextmanager

def faiz_penceresi(pencere):

    """Duyarlılık denemesi için faiz penceresini geçici değiştirir, sonra eski hâline döndürür."""

    eski, CONFIG["FAIZ_PENCERE"] = CONFIG["FAIZ_PENCERE"], pencere

    faiz_ekle(kohortlar)

    try:

        yield

    finally:

        CONFIG["FAIZ_PENCERE"] = eski

        faiz_ekle(kohortlar)

if MAKRO:

    b = MODEL_AY[GEC]

    fark = kohortlar[faiz_kolonu(b)].to_numpy()[OLGUN_NO]

    fig, ax = plt.subplots(figsize=(16, 3.4))

    ax.bar(range(len(fark)), fark, color=np.where(fark >= 0, RENK["TURUNCU"], RENK["MAVI"]))

    ax.set_xticks(range(0, len(fark), 3), DONEM[OLGUN_NO][::3])

    ax.set_title(f"ΔFaiz: politika faizinin son {PENCERE_YAZI} aylık değişimi (puan, kohortun {b}. ayında)", loc="left",

                 fontweight="bold")

    ax.spines[["top", "right"]].set_visible(False)

    plt.show()

else:

    print("V25: politika faizi kullanılmıyor.")

# 7 - Model motoru

# Kod 11 / 44

# 7 - MODEL MOTORU

# girdi: öncüller (tekrar = ağırlık) ve varsa bir başvuru metriği | faiz: ΔFaiz var mı?

# ceza: katsayıları küçülten ridge cezası | nokta: dönüşüm oranının alındığı nokta

# Taramada hız için girdi ve ceza yerine LİSTE verilir; bütün adaylar tek seferde hesaplanır.

Model = namedtuple("Model", "girdi faiz ceza nokta")

def coklu(model):

    """Model tek bir yapı mı, aday listesi mi?"""

    return isinstance(model.girdi[0], list)

def onculler(g):

    """Girdilerden öncül olanlar."""

    return [k for k in g if k not in TUM_METRIKLER]

def metrikler(g):

    """Girdilerden başvuru metriği olanlar."""

    return [k for k in g if k in TUM_METRIKLER]

def ilk_yapi(model):

    """Tek modelde girdiler; listede ilk adayın girdileri (listedekilerin ayı ve metriği aynıdır)."""

    return model.girdi[0] if coklu(model) else model.girdi

def model_ayi(model):

    """Modelin ayı: girdilerinin en geç bilindiği ay. Tahmin bu ayın sonunda yapılır, boşluk buna göre belirlenir."""

    return max(GIRDI_AYI[g] for g in ilk_yapi(model))

def us_adlari(model):

    """Üsse giren sütunlar: başvuru metriği ve (varsa) ΔFaiz."""

    return [*metrikler(ilk_yapi(model)), *(["ΔFaiz"] if model.faiz else [])]

@lru_cache(maxsize=None)

def agirlik_satiri(girdi):

    """Her öncülün geometrik ortalamadaki ağırlığı."""

    say = np.array([girdi.count(k) for k in ONCUL_KODLARI], float)

    return say / say.sum()

def girdi_hazirla(model, veri):

    """Dönen: (taban, us). taban: öncül ortalaması (aday x kohort). us: üsse giren sütunlar (kohort x sütun)."""

    grup = model.girdi if coklu(model) else [model.girdi]

    agirlik = np.array([agirlik_satiri(tuple(g)) for g in grup])

    kullanilan = np.flatnonzero(agirlik.any(axis=0))

    log_oncul = np.log([veri[kolon_adi(ONCUL_KODLARI[i])].to_numpy(float) for i in kullanilan])

    taban = np.exp(agirlik[:, kullanilan] @ log_oncul)

    sutunlar = [veri[faiz_kolonu(model_ayi(model)) if ad == "ΔFaiz" else kolon_adi(ad)].to_numpy(float) / OLCEK[ad]

                for ad in us_adlari(model)]

    return taban, np.column_stack([np.empty((len(veri), 0)), *sutunlar])

def ogren(model, hazir, y, egitim):

    """Eğitim kohortlarından öğrenir. Dönen: (a, k); a: oranın logaritması, k: üs katsayıları (aday başına satır)."""

    taban, us = hazir

    z = np.log(y[egitim] / taban[:, egitim])  # log dönüşüm oranı (aday x eğitim kohortu)

    U = us[egitim] - us[egitim].mean(axis=0)

    ceza = np.broadcast_to(model.ceza, len(z))

    k = np.zeros((len(z), us.shape[1]))

    for c in np.unique(ceza) if us.shape[1] else ():  # aynı cezalı adaylar birlikte çözülür

        sol = U.T @ U / len(egitim) + c * np.eye(us.shape[1])

        k[ceza == c] = np.linalg.solve(sol, U.T @ z[ceza == c].T / len(egitim)).T

    return np.quantile(z - k @ us[egitim].T, model.nokta, axis=1), k

def tahmin_et(model, hazir, y, egitim, satir):

    """Eğitim kohortlarından öğrenir, istenen kohortları (satir) tahmin eder."""

    (taban, us), (a, k) = hazir, ogren(model, hazir, y, egitim)

    return taban[:, satir] * np.exp(a[:, None] + k @ us[satir].T)

def sinav_yap(model, satirlar, fold_ay, veri, egitim_bul, min_train):

    """Kohortları fold fold tahmin eder; her fold'un eğitimini egitim_bul verir. Yetersiz eğitimde fold boş kalır."""

    veri = kohortlar if veri is None else veri

    hazir = girdi_hazirla(model, veri)

    y = veri[HEDEF].to_numpy(float)

    p = np.full(hazir[0].shape, np.nan)

    for fold in foldlar(satirlar, fold_ay):

        egitim = egitim_bul(fold, veri)

        if len(egitim) >= min_train:

            p[:, fold] = tahmin_et(model, hazir, y, egitim, fold)

    return p if coklu(model) else p[0]

def wf_egitimi(model, egitim_sec=bilinen):

    """Walk-forward eğitimi: fold'un ilk kohortunun tahmin gününde sonucu bilinen kohortlar."""

    return lambda fold, veri: egitim_sec(fold[0], model_ayi(model), veri)

def blok_egitimi(satirlar, ambargo=0):

    """Blok çapraz doğrulama eğitimi: tahmin edilen blok ve ambargo ayları dışındaki kohortlar."""

    return lambda fold, veri: np.array([j for j in satirlar if j < fold[0] - ambargo or j > fold[-1] + ambargo], int)

def ileri(model, satirlar, fold_ay=None, veri=None, egitim_sec=bilinen, min_train=None):

    """Walk-forward tahmin: her fold'da yalnız o gün bilinenle eğitilir."""

    return sinav_yap(model, satirlar, fold_ay, veri, wf_egitimi(model, egitim_sec), min_train or MIN_TRAIN)

def blok_cv(model, satirlar, fold_ay=None, veri=None, ambargo=0):

    """Blok çapraz doğrulama: her blok sırayla dışarıda bırakılır (yalnız hata bandı ve yardımcı testler için)."""

    return sinav_yap(model, satirlar, fold_ay or CONFIG["BLOK_AY"], veri, blok_egitimi(satirlar, ambargo),

                     CONFIG["BLOK_MIN_TRAIN"])

def val_oot_tahmin(model):

    """Validasyon ve OOT kohortlarının walk-forward tahmini."""

    p = ileri(model, VAL)

    p[OOT] = ileri(model, OOT)[OOT]

    return p

def katsayilar(model, egitim, veri=None):

    """(a, {girdi: katsayı}); katsayılar girdinin kendi biriminde."""

    veri = kohortlar if veri is None else veri

    a, k = ogren(model, girdi_hazirla(model, veri), veri[HEDEF].to_numpy(float), egitim)

    return a, {ad: k[:, i] / OLCEK[ad] for i, ad in enumerate(us_adlari(model))}

def isaret_dogru(model, egitim=None, veri=None):

    """Katsayıların yönü beklenen gibi mi? (eğitim verilmezse geliştirme dönemi)"""

    a, k = katsayilar(model, GEL if egitim is None else egitim, veri)

    uygun = np.ones(len(a), bool)

    for ad, v in k.items():

        uygun &= v * BEKLENEN_YON.get(ad, 0) >= 0

    return uygun if coklu(model) else bool(uygun[0])

# 8 - Ölçüler ve karar skoru

# Kod 12 / 44

# 8 - ÖLÇÜLER VE KARAR SKORU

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

def fold_olculeri(model, p, satirlar, egitim_bul, veri=None, fold_ay=None):

    """Aday listesinin fold fold ölçüleri. Dönen: (ölçüler, naif tahmin, naifin fold sapması).

    ASIRI_UYUM: fold hatası / eğitim hatası (fold'ların ortancası).

    ARALIK_DISI: sıfırın altında ya da eğitimin en yüksek değerinin ARALIK_KATI_MAX katından büyük tahmin sayısı.

    FOLD_SAPMA: fold'ların ortalama sapmasının büyüklüğü; artı ve eksi hatalar birbirini götürmez.

    FAIZ_YON: ΔFaiz katsayısı her fold'da artı mı? | Naif tahmin: eğitim kohortlarının ortalaması."""

    veri = kohortlar if veri is None else veri

    hazir, y = girdi_hazirla(model, veri), veri[HEDEF].to_numpy(float)

    naif, faiz_yon = np.full(len(y), np.nan), np.ones(len(hazir[0]), bool)

    uyum, disi, sapma, naif_sapma = [], [], [], []

    for fold in foldlar(satirlar, fold_ay):

        egitim = egitim_bul(fold, veri)

        ust_sinir = (KURAL["ARALIK_KATI_MAX"] or np.inf) * y[egitim].max()

        naif[fold] = y[egitim].mean()

        egitim_hatasi = wmape(y[egitim], tahmin_et(model, hazir, y, egitim, egitim))

        uyum.append(wmape(y[fold], p[:, fold]) / np.maximum(egitim_hatasi, 1e-9))

        disi.append(((p[:, fold] < 0) | (p[:, fold] > ust_sinir)).sum(axis=1))

        sapma.append(np.abs((p[:, fold] - y[fold]).mean(axis=1)))

        naif_sapma.append(abs((naif[fold] - y[fold]).mean()))

        if model.faiz:

            faiz_yon &= ogren(model, hazir, y, egitim)[1][:, -1] >= 0  # ΔFaiz sütunların sonuncusudur

    olculer = {"ASIRI_UYUM": np.median(uyum, axis=0), "ARALIK_DISI": np.sum(disi, axis=0),

               "FOLD_SAPMA": np.mean(sapma, axis=0), "FAIZ_YON": faiz_yon}

    return olculer, naif, np.mean(naif_sapma)

def donus_noktasi(p, satirlar):

    """Gerçekleşenin aylık yönü değiştiğinde modelin yeni yönü kaç kez bildiği: (bilinen, toplam)."""

    dy, dt = np.diff(Y[satirlar]), np.diff(p[satirlar])

    donus = np.flatnonzero((np.sign(dy[1:]) != np.sign(dy[:-1])) & (np.abs(dy[1:]) > CONFIG["YON_TOLERANSI"])) + 1

    return int((np.sign(dy[donus]) == np.sign(dt[donus])).sum()), len(donus)

# 9 - Aday taraması

# Kod 13 / 44

# 9 - ADAY TARAMASI (OOT'ye bakılmaz)

def aday_listesi():

    """Bütün adaylar: (girdi listesi, ceza) çiftleri."""

    gruplar = {}

    for n in range(1, CONFIG["MAX_ONCUL"] + 1):

        for g in combinations_with_replacement(ADAY_ONCUL, n):

            # (20_2, 20_2) ile (20_2) aynı modeldir; biri tutulur

            gruplar.setdefault(tuple(sorted((k, v / n) for k, v in Counter(g).items())), list(g))

    return [(g + m, c) for c in CONFIG["CEZALAR"] for m in [[], *[[k] for k in ADAY_METRIK]] for g in gruplar.values()]

def carpim(g, ara=" · "):

    """['20_2', '20_2', '30_2'] → '20_2² · 30_2'."""

    return ara.join(k + {1: "", 2: "²", 3: "³", 4: "⁴"}[v] for k, v in Counter(g).items())

@lru_cache(maxsize=None)

def tek_ad(g):

    """Yapının adı (g: demet)."""

    return " + ".join([carpim(onculler(g)), *metrikler(g)])

def yapi_adi(g):

    """Yapının okunur adı: öncüllerin çarpımı ve varsa başvuru metriği."""

    return tek_ad(tuple(g))

def grupla(liste):

    """Aynı anda hesaplanabilen adayları (aynı model ayı, aynı metrik) bir araya toplar."""

    ayri = {}

    for g, c in liste:

        ayri.setdefault((max(GIRDI_AYI[k] for k in g), tuple(metrikler(g))), []).append((g, c))

    return list(ayri.values())

TARAMA_OLCULERI = ("SKOR", "WMAPE", "EN_KOTU", "SINIR_ICI", "YON1", "KOR1", "ASIRI_UYUM", "ARALIK_DISI", "FOLD_SAPMA",

                   "FAIZ_YON")

def tara(gruplar, veri=None, satirlar=None, egitim=None, blok=False, yalniz_skor=False, nokta=None, fold_ay=None):

    """Her aday aynı sınava girer. Dönen: (aday tablosu, tahminler).

    satirlar: sınav kohortları (varsayılan validasyon) | egitim: katsayı yönünün bakıldığı kohortlar

    blok: walk-forward yerine blok çapraz doğrulama | yalniz_skor: kuralların ek ölçüleri hesaplanmaz.

    Her grubun adayları birlikte hesaplanır: tahminler (aday x kohort) boyutundadır."""

    satirlar = VAL if satirlar is None else satirlar

    egitim = GEL if egitim is None else egitim

    fold_ay = CONFIG["BLOK_AY"] if blok else fold_ay

    min_train = CONFIG["BLOK_MIN_TRAIN"] if blok else MIN_TRAIN

    yarilar = dict(zip(("ILK_YARI", "SON_YARI"), np.array_split(satirlar, 2)))

    y = Y if veri is None else veri[HEDEF].to_numpy(float)

    tablolar, tahminler = [], []

    for liste in gruplar:

        yapilar, cezalar = [g for g, _ in liste], np.array([c for _, c in liste])

        metrik = metrikler(yapilar[0])

        m = Model(yapilar, MAKRO, cezalar, nokta or CONFIG["ILK_NOKTA"])

        egitim_bul = blok_egitimi(satirlar) if blok else wf_egitimi(m)

        p = sinav_yap(m, satirlar, fold_ay, veri, egitim_bul, min_train)

        o = olc(p, satirlar, veri, trend=True)

        parca = {

            "YAPI": [yapi_adi(g) for g in yapilar], "CEZA": cezalar, "BILGI_AY": model_ayi(m),

            "GIRDI_N": [len(set(g)) for g in yapilar], "OGRENILEN": 1 + len(metrik), "METRIK": "".join(metrik)

        }

        if not yalniz_skor:

            fold_o, naif, naif_sapma = fold_olculeri(m, p, satirlar, egitim_bul, veri, fold_ay)

            n = olc(naif, satirlar, veri, trend=True)

            o.update(fold_o)

            parca["NAIF_OK"] = ((o["WMAPE"] < n["WMAPE"]) & (o["EN_KOTU"] < n["EN_KOTU"]) &

                                (o["FOLD_SAPMA"] < naif_sapma))

            parca["YON"] = isaret_dogru(m, egitim, veri)

        parca.update({k: o[k] for k in TARAMA_OLCULERI if k in o})

        parca.update({ad: wmape(y[yari], p[:, yari]) for ad, yari in yarilar.items()})

        tablolar.append(pd.DataFrame(parca))

        tahminler.append(p)

    t = pd.concat(tablolar, ignore_index=True)

    # Başvuru metriği, metriksiz hâline göre sınavın İKİ yarısında da hatayı düşürmeli

    yalin = t[t["METRIK"] == ""].set_index(["YAPI", "CEZA"])[list(yarilar)]

    metriksiz = yalin.reindex(pd.MultiIndex.from_arrays([t["YAPI"].str.split(" + ", regex=False).str[0], t["CEZA"]]))

    t["METRIK_OK"] = (t["METRIK"] == "") | (t[list(yarilar)].to_numpy() < metriksiz.to_numpy()).all(axis=1)

    return t, np.concatenate(tahminler)

def komsu_duzenler():

    """Seçilen düzenin komşuları (başlangıç ±1 ay, fold ±1 ay), tara() seçenekleri olarak. OOT ayları aynı kalır."""

    komsular = []

    for kay in (-1, 1):

        try:

            veri = faiz_ekle(kohort_tablosu(int((kohortlar["AY"].iloc[0] + kay).strftime("%Y%m"))))

        except ValueError:  # veride o başlangıç yoksa o komşu atlanır

            continue

        gelistirme = np.flatnonzero(veri["OLGUN"])[:-CONFIG["OOT_AY"]]

        satirlar = val_kohortlari(gelistirme, veri)

        if len(satirlar) >= CONFIG["MIN_TREND_KOHORT"] - 1:

            komsular.append({"veri": veri, "satirlar": satirlar, "egitim": gelistirme})

    komsular += [{"fold_ay": f} for f in (FOLD_AY - 1, FOLD_AY + 1)

                 if f in CONFIG["DUZEN_DENEME"]["FOLD_AY"]]

    return komsular

KOMSULAR = komsu_duzenler() if CONFIG["KOMSU_PAYI"] else []

def saglam_tara(gruplar, nokta=None):

    """tara() ve SAGLAM skor: kendi skoru ile komşu düzenlerdeki ortalama skorun KOMSU_PAYI ile tartılmışı."""

    t, p = tara(gruplar, nokta=nokta)

    komsu = [tara(gruplar, nokta=nokta, yalniz_skor=True, **k)[0]["SKOR"] for k in KOMSULAR]

    pay = CONFIG["KOMSU_PAYI"] if komsu else 0

    t["SAGLAM"] = (1 - pay) * t["SKOR"] + (pay * np.mean(komsu, axis=0) if komsu else 0)

    return t, p

GRUPLAR = grupla(aday_listesi())

YAPI = {yapi_adi(g): g for liste in GRUPLAR for g, _ in liste}  # yapı adı → girdi listesi

HAM, P_VAL = saglam_tara(GRUPLAR)  # bütün adayların ölçüleri ve validasyon tahminleri

yeterli = HAM["GIRDI_N"] >= CONFIG["MIN_GIRDI"]

ADAY = HAM[yeterli].sort_values("SAGLAM", kind="stable")

ELENEN = HAM[~yeterli].sort_values("SAGLAM", kind="stable")  # az girdililer: yalnız kıyas için

SUTUN = ["YAPI", "CEZA", "SAGLAM", "SKOR", "WMAPE", "EN_KOTU", "SINIR_ICI", "ASIRI_UYUM", "NAIF_OK", "YON1", "KOR1"]

def goster(t, s=SUTUN):

    """Aday tablosunu gösterir (doğru/yanlış yerine evet/hayır)."""

    bicim = {k: (lambda v, k=k: tr(v, 2 if k == "CEZA" else 1)) for k in s if t[k].dtype == float}

    tablo(t[s].replace({True: "evet", False: "hayır"}), bicim)

print(f"{binlik(len(ADAY))} aday ({binlik(len(ELENEN))} aday {CONFIG['MIN_GIRDI']} girdiden az olduğu için elendi)"

      f" | {len(KOMSULAR)} komşu düzen")

for ad, b in MODEL_AY.items():

    print(f"\n{ad} model: en iyi skorlu 5 aday (kurallar henüz uygulanmadı)")

    goster(ADAY[ADAY["BILGI_AY"] <= b].head(5))

# 9.1 Makine öğrenmesi modelleri aynı sınavda

# Kod 14 / 44

# 9.1 MAKİNE ÖĞRENMESİ KIYASI (yalnız validasyon)

ML = {

    "Ridge": lambda: Ridge(alpha=1.0),

    "ElasticNet": lambda: ElasticNet(0.05, l1_ratio=0.5),

    "Huber": lambda: HuberRegressor(alpha=1.0, max_iter=5000),

    "SVR": lambda: SVR(C=1, epsilon=0.05, gamma=0.1),

    "RandomForest": lambda: RandomForestRegressor(100, min_samples_leaf=2, random_state=0),

    "ExtraTrees": lambda: ExtraTreesRegressor(100, min_samples_leaf=2, random_state=0),

    "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.06, random_state=0),

}

def ml_ileri(yap, b):

    """Makine öğrenmesi modelinin walk-forward validasyon tahmini."""

    X = kohortlar[[kolon_adi(k) for k in ADAY_ONCUL if oncul_ay(k) <= b]].to_numpy(float) * 100

    if MAKRO:

        X = np.column_stack([X, kohortlar[faiz_kolonu(b)]])

    p = np.full(len(kohortlar), np.nan)

    for fold in foldlar(VAL):

        e = bilinen(fold[0], b)

        p[fold] = make_pipeline(StandardScaler(), yap()).fit(X[e], Y[e] * 100).predict(X[fold]).ravel() / 100

    return p

ML_WMAPE = pd.DataFrame({ad: {isim: olc(ml_ileri(yap, b), VAL)["WMAPE"] for isim, yap in ML.items()}

                         for ad, b in MODEL_AY.items()}).sort_values(GEC)

print("Validasyon hatası (WMAPE, %)")

display(ML_WMAPE.style.format(tr))

# 10 - Model seçimi

# Kod 15 / 44

# 10 - MODEL SEÇİMİ (yalnız validasyon)

IYI_CARPAN = 1 - (KURAL["IYILESME_MIN"] or 0) / 100  # güncel modelin hatasıyla çarpılınca izin verilen en büyük hata

def hata_siniri(satirlar):

    """Verilen kohortlarda, güncel modele göre izin verilen en büyük WMAPE (kural kapalıysa sınırsız)."""

    return np.inf if KURAL["IYILESME_MIN"] is None else IYI_CARPAN * wmape(Y[satirlar], GUNCEL[satirlar])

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

        "katsayı yönü doğru, başvuru metriği iki yarıda da kazandırıyor": t["YON"] & t["METRIK_OK"] & t["FAIZ_YON"],

        "aşırı uyum yok" + kapali("ASIRI_UYUM_MAX", "ARALIK_KATI_MAX"):

            en_cok(t["ASIRI_UYUM"], KURAL["ASIRI_UYUM_MAX"]) & (t["ARALIK_DISI"] == 0),

        "naif tahminden iyi" + kapali("NAIFTEN_IYI"): t["NAIF_OK"] | (not KURAL["NAIFTEN_IYI"]),

        "aylık trendi yakalıyor" + kapali("YON_MIN", "KOR_MIN"):

            en_az(t["YON1"], KURAL["YON_MIN"]) & en_az(t["KOR1"], KURAL["KOR_MIN"]),

        f"gerçekleşenden sapma ≤ %{KURAL['KOTU_YARI_MAX'] or CONFIG['KABUL_SINIRI']:.0f}"

        + kapali("KOTU_YARI_MAX", "SINIR_ICI_MIN"):

            en_cok(t["EN_KOTU"], KURAL["KOTU_YARI_MAX"]) & en_az(t["SINIR_ICI"], KURAL["SINIR_ICI_MIN"]),

        f"güncel modelden en az %{KURAL['IYILESME_MIN'] or 0:.0f} düşük hata" + kapali("IYILESME_MIN"):

            t["WMAPE"] <= sinir,

    })

def sade_sec(t, sinir=np.inf):

    """En çok kuralı geçenlerden (ilk kural zorunlu), skoru en iyiye YAKINLIK kadar yakın olanların en sadesi."""

    k = kurallar(t, sinir)

    gecen = k.sum(axis=1).where(k.iloc[:, 0], -1)

    olcut = "SAGLAM" if "SAGLAM" in t else "SKOR"

    t = t.assign(GECEN=gecen)[gecen == gecen.max()]

    t = t[t[olcut] <= t[olcut].min() + CONFIG["YAKINLIK"]]

    return t.sort_values(["OGRENILEN", "GIRDI_N", olcut], kind="stable").iloc[0]

def huni(ad):

    """Kuralları sırayla geçen aday sayıları: [(kural, kalan aday)]."""

    b = MODEL_AY[ad]

    havuz = ADAY[ADAY["BILGI_AY"] <= b]

    gecen = kurallar(havuz, hata_siniri(VAL)).cummin(axis=1)  # bir kuralda kalan aday sonrakilere giremez

    return [(f"aday, en geç {b}. ay bilgisi", len(havuz) + int((ELENEN["BILGI_AY"] <= b).sum())),

            (f"{'faiz dışında ' if MAKRO else ''}en az {CONFIG['MIN_GIRDI']} girdi", len(havuz)),

            *[(k, int(v)) for k, v in gecen.sum().items()]]

SECIM = {}  # model adı → validasyonun seçtiği aday

sinir_yazisi = "kapalı" if KURAL["IYILESME_MIN"] is None else f"%{tr(hata_siniri(VAL))}"

print(f"Validasyonda güncel modelin hatası %{tr(wmape(Y[VAL], GUNCEL[VAL]))}; adaylar için üst sınır {sinir_yazisi}")

for ad, b in MODEL_AY.items():

    SECIM[ad] = sade_sec(ADAY[ADAY["BILGI_AY"] <= b], hata_siniri(VAL))

    sart(SECIM[ad]["GECEN"] > 0, "Katsayı yönü doğru olan aday yok; havuzu ya da dönemleri genişletin.")

    print(f"\n{SURUM} {ad} model")

    for kural, n in huni(ad):

        print(f"   {binlik(n):>6}  {kural}")

    if huni(ad)[-1][1] == 0:

        print(f"   UYARI: bütün kuralları geçen aday yok; "

              f"seçilen aday 6 kuralın {SECIM[ad]['GECEN']} tanesini geçiyor.")

    print(f"   Validasyonun seçtiği yapı: {SECIM[ad]['YAPI']} (ceza {tr(SECIM[ad]['CEZA'], 2)})")

goster(pd.concat([SECIM[ad].to_frame().T.assign(MODEL=ad) for ad in MODEL_AY]).infer_objects(), ["MODEL", *SUTUN])

# 10.1 Oran noktası, OOT kontrolü ve son karar

# Kod 16 / 44

# 10.1 ORAN NOKTASI, OOT KONTROLÜ VE SON KARAR

def nokta_sec(yapi, ceza):

    """Yapının oran noktası, validasyona göre. Dönen: (nokta, deneme tablosu)."""

    g = YAPI[yapi]

    liste = [[(a, ceza)] for a in ([onculler(g), g] if metrikler(g) else [g])]  # metriğin katkısı metriksiz hâline göre

    t = pd.concat([saglam_tara(liste, q)[0].tail(1).assign(NOKTA=q) for q in CONFIG["NOKTALAR"]], ignore_index=True)

    t["GEÇEN KURAL"] = kurallar(t, hata_siniri(VAL)).sum(axis=1)

    uyan = t[t["GEÇEN KURAL"] == t["GEÇEN KURAL"].max()]

    uyan = uyan[uyan["SAGLAM"] <= uyan["SAGLAM"].min() + CONFIG["YAKINLIK"]]

    return float(uyan.loc[(uyan["NOKTA"] - 0.50).abs().idxmin(), "NOKTA"]), t

def ad_yaz(m):

    """Modelin tam adı: girdiler, ceza (yalnız üs terimi varsa) ve oran noktası."""

    ceza = f"ceza {tr(m.ceza, 2)}, " if us_adlari(m) else ""

    return f"{girdi_yaz(m)} ({ceza}nokta {tr(m.nokta, 2)})"

def girdi_yaz(m):

    """Modelin girdileri, okunur hâlde."""

    return yapi_adi(m.girdi) + (" + ΔFaiz" if m.faiz else "")

def yedek_bul(b):

    """Model ayına uyan yedek yapı: o ayın ya da ondan önceki en yakın ayın kaydı. Havuzda yoksa None."""

    aylar = [a for a in CONFIG["YEDEK"] if a <= b]

    if not aylar:

        return None

    girdi, ceza = CONFIG["YEDEK"][max(aylar)]

    # tanınmayan, modelin ayından geç ya da havuzdan çıkarılmış girdi varsa yedek kullanılamaz

    return (yapi_adi(girdi), ceza) if yapi_adi(girdi) in YAPI and max(GIRDI_AYI[k] for k in girdi) <= b else None

ARAMA, YEDEK, denemeler = {}, {}, []  # validasyonun seçtiği model ve yedek model

for ad, b in MODEL_AY.items():

    for grup, durum, secim in ((ARAMA, "validasyonun seçtiği", (SECIM[ad]["YAPI"], float(SECIM[ad]["CEZA"]))),

                               (YEDEK, "yedek", yedek_bul(b))):

        grup[ad] = None

        if secim:

            nokta, t = nokta_sec(*secim)

            grup[ad] = Model(YAPI[secim[0]], MAKRO, secim[1], nokta)

            denemeler.append(t.assign(MODEL=ad, DURUM=durum, SEÇİLEN=np.where(t["NOKTA"] == nokta, "←", "")))

print("Oran noktası denemeleri (validasyon)")

tablo(pd.concat(denemeler)[["MODEL", "DURUM", "YAPI", "NOKTA", "GEÇEN KURAL", "SAGLAM", "WMAPE", "EN_KOTU", "SEÇİLEN"]],

      {"NOKTA": lambda v: tr(v, 2), **sayi(("SAGLAM", "WMAPE", "EN_KOTU"))})

def yedek_hatasi(k):

    """Yedek yapının OOT hatası, yazı olarak."""

    return "yedek yok" if np.isnan(k["YEDEK"]) else f"yedek %{tr(k['YEDEK'])}"

def oot_kontrolu(ad):

    """Seçilen modelin OOT'deki tek sınavı. Dönen: hatalar, geçti mi ve kullanılacak model."""

    hata = {k: wmape(Y[OOT], ileri(m, OOT)[OOT]) if m else np.nan

            for k, m in (("YENI", ARAMA[ad]), ("YEDEK", YEDEK[ad]))}

    gecti = bool(hata["YENI"] <= hata_siniri(OOT) and not hata["YENI"] > hata["YEDEK"])

    yedege_don = CONFIG["OOT_KONTROLU"] and not gecti and YEDEK[ad] is not None

    return {**hata, "GUNCEL": wmape(Y[OOT], GUNCEL[OOT]), "GECTI": gecti,

            "MODEL": YEDEK[ad] if yedege_don else ARAMA[ad]}

def donuk_model(b):

    """CONFIG'de sabitlenmiş model; bu ay için kayıt yoksa None."""

    kayit = CONFIG["DONUK"][SURUM].get(b)

    return Model(kayit[0], MAKRO, *kayit[1:]) if kayit else None

OOT_KONTROL = {ad: oot_kontrolu(ad) for ad in MODEL_AY}

MODELLER = {}  # defterin bundan sonra kullandığı modeller

for ad, b in MODEL_AY.items():

    k, donuk = OOT_KONTROL[ad], donuk_model(b)

    sart(donuk or not CONFIG["DONDUR"], f"DONDUR açık ama DONUK'ta {SURUM} için {b}. ay modeli yok.")

    MODELLER[ad] = donuk if CONFIG["DONDUR"] else k["MODEL"]

    print(f"\n{SURUM} {ad} | OOT hatası: {ad_yaz(ARAMA[ad])} %{tr(k['YENI'])}, {yedek_hatasi(k)},"

          f" güncel model %{tr(k['GUNCEL'])} → {'kontrolü geçti' if k['GECTI'] else 'kontrolü geçemedi'}")

    print(f"   KULLANILAN MODEL: {ad_yaz(MODELLER[ad])}{' (sabitlenmiş)' if CONFIG['DONDUR'] else ''}")

    if donuk:

        ayni = ad_yaz(k["MODEL"]) == ad_yaz(donuk)

        print("   27.12.2026'da sabitlenen modelle", "aynı." if ayni else f"farklı: {ad_yaz(donuk)}")

# 11 - Formüller

# Kod 17 / 44

# 11 - FORMÜLLER

def donusum_orani(model, egitim):

    """Öğrenilen dönüşüm oranı; ΔFaiz = 0, başvuru metriği ortalamasında iken. Dönen: (oran, metrik ortalamaları)."""

    a, k = katsayilar(model, egitim)

    orta = {ad: kohortlar[kolon_adi(ad)].to_numpy(float)[egitim].mean() for ad in metrikler(model.girdi)}

    return float(np.exp(a[0] + sum(k[ad][0] * v for ad, v in orta.items()))), orta

def formul(model):

    """Modelin açık formülü; katsayılar sonucu belli bütün kohortlardan."""

    k, g = katsayilar(model, OLGUN_NO)[1], onculler(model.girdi)

    oran, orta = donusum_orani(model, OLGUN_NO)

    ic = g[0] if len(g) == 1 else f"({carpim(g, ' × ')})^(1/{len(g)})"

    us = [f"{tr(k['ΔFaiz'][0], 4, True)}·ΔFaiz"] if model.faiz else []

    us += [f"{tr(k[ad][0], 5, True)}·({ad} − {tr(v, 0 if v > 10 else 4)})" for ad, v in orta.items()]

    return f"90_12 = {ic} × {tr(oran, 3)}" + (f" × exp({' '.join(us)})" if us else "")

for ad, m in MODELLER.items():

    print(f"{SURUM} {ad} | {formul(m)}")

    if m.faiz:

        g = katsayilar(m, OLGUN_NO)[1]["ΔFaiz"][0]

        print(f"   faiz 30 puan artmışsa dönüşüm {tr((np.exp(30 * g) - 1) * 100, 1, True)}%,"

              f" 8 puan inmişse {tr((np.exp(-8 * g) - 1) * 100, 1, True)}%")

satirlar = []

for fold in FOLDLAR:

    satir = {"FOLD": ("OOT " if fold[0] in OOT else "") + aralik(fold)}

    for ad, m in MODELLER.items():

        egitim = bilinen(fold[0], model_ayi(m))

        satir[f"{ad}: oran"] = donusum_orani(m, egitim)[0]

        satir.update({f"{ad}: {g} katsayısı": v[0] for g, v in katsayilar(m, egitim)[1].items()})

    satirlar.append(satir)

print("\nFold fold öğrenilen katsayılar" + (" (oran: ΔFaiz = 0 iken)" if MAKRO else ""))

tablo(pd.DataFrame(satirlar), {k: (lambda v, n=3 if "oran" in k else 4: tr(v, n)) for k in satirlar[0] if k != "FOLD"})

# 12 - Validasyon ve OOT performansı

# Kod 18 / 44

# 12 - PERFORMANS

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

tablo(perf_tablosu(WF), sayi(PF_KOLON), "-")

def zaman(s):

    """Satır numaralarından tarih (grafik ekseni için)."""

    return kohortlar["AY"].iloc[s].dt.to_timestamp()

def zaman_grafigi(ax, baslik_yazisi, bicim):

    """Zaman grafiklerinin ortak görünümü; OOT gölgelidir."""

    yarim_ay = pd.Timedelta(days=15)

    ax.axvspan(zaman(OOT).iloc[0] - yarim_ay, zaman(OOT).iloc[-1] + yarim_ay, color=RENK["OOT"], lw=0)

    ax.yaxis.set_major_formatter(FuncFormatter(bicim))

    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax.set_title(baslik_yazisi, loc="left", fontweight="bold")

    ax.set_ylim(0, None)

    ax.grid(axis="y", alpha=0.3)

    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(loc="lower left", frameon=False)

# Üst: gerçekleşen ve tahminler

fig, ax = plt.subplots(figsize=(16, 5))

ax.plot(zaman(OLGUN_NO), Y[OLGUN_NO] * 100, color=RENK["GERCEK"], lw=2.6, marker="o", ms=4, label="Gerçekleşen")

for ad, p in WF.items():

    ax.plot(zaman(VO), p[VO] * 100, color=RENK[ad], lw=2, marker="o", ms=3, label=f"{SURUM} {ad} model")

zaman_grafigi(ax, "Gerçekleşen ve walk-forward tahminler (gölgeli: OOT)", lambda v, _: f"%{tr(v)}")

plt.tight_layout()

plt.show()

# Alt: gerçekleşen dönüşüm oranı ve modelin o gün hesapladığı oran

fig, eksen = plt.subplots(1, 2, figsize=(16, 3.8))

for ax, (ad, m) in zip(eksen, MODELLER.items()):

    taban = girdi_hazirla(m, kohortlar)[0][0]

    ax.plot(zaman(OLGUN_NO), (Y / taban)[OLGUN_NO], color=RENK["GERCEK"], lw=2.2, marker="o", ms=4, label="Gerçekleşen oran")

    ax.plot(zaman(VO), WF[ad][VO] / taban[VO], color=RENK[ad], lw=2.4, marker="o", ms=3, label="Modelin o günkü oranı")

    zaman_grafigi(ax, f"{ad} model: dönüşüm oranı", lambda v, _: tr(v))

plt.tight_layout()

plt.show()

# 13 - Güncel modelle kıyas

# Kod 19 / 44

# 13 - GÜNCEL MODELLE KIYAS

def naif_tahmin(b, son=6):

    """Her kohortun kendi tahmin gününde sonucu belli son 6 kohortun ortalaması."""

    p = np.full(len(kohortlar), np.nan)

    for k in VO:

        p[k] = Y[bilinen(k, b)[-son:]].mean()

    return p

NAIF = {ad: naif_tahmin(model_ayi(m)) for ad, m in MODELLER.items()}

KIYAS = {**{f"{SURUM} {ad}": p for ad, p in WF.items()}, "Güncel model": GUNCEL,

         **{f"Naif ({ad} bilgi)": p for ad, p in NAIF.items()}}

tablo(perf_tablosu(KIYAS), sayi(PF_KOLON), "-")

# Kohort kohort tahmin ve fark

SERILER = {**WF, "Güncel": GUNCEL}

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

# 14 - İstatistik testleri

# Kod 20 / 44

# 14 - İSTATİSTİK TESTLERİ

UFUK = {ad: OLGUNLASMA_AY - model_ayi(m) for ad, m in MODELLER.items()}  # tahmin ufku (ay)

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

def fisher_yon(y, p, k):

    """k aylık yön isabeti şans mı? (Fisher kesin testi, tek yönlü p)"""

    a, b = y[k:] > y[:-k], p[k:] > p[:-k]

    return stats.fisher_exact([[(a & b).sum(), (a & ~b).sum()], [(~a & b).sum(), (~a & ~b).sum()]],

                              alternative="greater")[1]

def blok_bootstrap(fark, blok=6, tekrar=5000):

    """Hata kazancının %90 güven aralığı; 6 aylık bloklar yeniden örneklenir."""

    n = len(fark)

    bas = rastgele().integers(0, n - blok + 1, (tekrar, int(np.ceil(n / blok))))

    ornek = fark[(bas[..., None] + np.arange(blok)).reshape(tekrar, -1)[:, :n]]

    return np.quantile(ornek.mean(axis=1), [0.05, 0.95])

def sapma_p(e):

    """Ortalama hata sıfırdan farklı mı? (HAC, p)"""

    return hac(e, np.ones(len(e)), 6).pvalues[0]

def mincer_zarnowitz(y, p):

    """Tarafsızlık: gerçekleşen = sabit + eğim × tahmin; sabit 0, eğim 1 olmalı (HAC, p)."""

    m = hac(y, sm.add_constant(p), 6)

    return float(m.f_test((np.eye(2), np.array([0, 1]))).pvalue)

def test_degerleri(ad):

    """Bir modelin bütün test sonuçları (puan kartı da buradan okur)."""

    y, t, g = Y[VO] * 100, WF[ad][VO] * 100, GUNCEL[VO] * 100

    e, h = t - y, UFUK[ad]

    fark, naif = (hata_kazanci(WF[ad], VO, r) for r in (GUNCEL, NAIF[ad]))

    son_bilinen = np.array([Y[bilinen(k, model_ayi(MODELLER[ad]))[-1]] for k in VO]) * 100

    u2 = np.sqrt(np.mean(e ** 2) / np.mean((son_bilinen - y) ** 2))

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")  # KPSS, tablo sınırında p'yi yuvarladığını söyler

        adf, kps = adfuller(np.log(t / y), maxlag=1, autolag=None)[1], kpss(np.log(t / y), regression="c", nlags=2)[1]

    return {

        "iyi": fark.mean() > 0, "iyi_naif": naif.mean() > 0, "aralik": blok_bootstrap(fark), "u2": u2,

        "mz": mincer_zarnowitz(y, t), "adf": adf, "kpss": kps,

        "dm": hln_dm(fark, h), "wil": stats.wilcoxon(fark).pvalue,

        "isaret": stats.binomtest(int((fark > 0).sum()), len(fark)).pvalue,

        "kapsama": hac(y - t, sm.add_constant(g - t), h - 1).pvalues[1], "dm_naif": hln_dm(naif, h),

        "pt": pesaran_timmermann(Y[VO], WF[ad][VO]), "f1": fisher_yon(y, t, 1), "f3": fisher_yon(y, t, 3),

        "sapma": sapma_p(e), "lb": acorr_ljungbox(e, lags=[min(6, len(e) // 2)])["lb_pvalue"].iloc[0],

        "shapiro": stats.shapiro(e).pvalue, "bp": het_breuschpagan(e, sm.add_constant(t))[1]

    }

def test_satirlari(p):

    """Test tablosu: (test, soru, değer, iyi mi, tür). tür: 'kanıt' ya da 'tanı' (sorun var mı?)."""

    iyi, (alt, ust) = p["iyi"], p["aralik"]

    return [

        ("Diebold-Mariano (HLN)", "Güncel modelden iyi mi?", p["dm"], iyi and p["dm"] < 0.05, "kanıt"),

        ("Wilcoxon", "Güncel modelden iyi mi? (sıra)", p["wil"], iyi and p["wil"] < 0.05, "kanıt"),

        ("İşaret testi", "Güncel modelden daha çok kohortta mı yakın?", p["isaret"],

         iyi and p["isaret"] < 0.05, "kanıt"),

        ("Blok bootstrap", "Hata kazancının %90 aralığı (yüzde puan)", f"{tr(alt, 2, True)} … {tr(ust, 2, True)}",

         alt > 0, "kanıt"),

        ("Kapsama testi", "Güncel modelde bizde olmayan bilgi var mı?", p["kapsama"], p["kapsama"] >= 0.05, "tanı"),

        ("Diebold-Mariano (HLN)", "Naif tahminden iyi mi?", p["dm_naif"],

         p["iyi_naif"] and p["dm_naif"] < 0.05, "kanıt"),

        ("Pesaran-Timmermann", "Aylık yön isabeti şanstan iyi mi?", p["pt"], p["pt"] < 0.05, "kanıt"),

        ("Fisher, 1 aylık", "Aynı soru, kesin test", p["f1"], p["f1"] < 0.05, "kanıt"),

        ("Fisher, 3 aylık", "3 aylık yön isabeti şanstan iyi mi?", p["f3"], p["f3"] < 0.05, "kanıt"),

        ("Theil U2", "Son bilinen kohortu kopyalamaktan iyi mi? (< 1)", tr(p["u2"], 2), p["u2"] < 1, "kanıt"),

        ("Ortalama sapma (HAC)", "Sürekli yüksek ya da düşük mü?", p["sapma"], p["sapma"] >= 0.05, "tanı"),

        ("Mincer-Zarnowitz (HAC)", "Tahmin tarafsız mı?", p["mz"], p["mz"] >= 0.05, "tanı"),

        ("Ljung-Box", "Hatalar birbirini izliyor mu?", p["lb"], p["lb"] >= 0.05, "tanı"),

        ("ADF", "Hata durağan mı?", p["adf"], p["adf"] < 0.05, "tanı"),

        ("KPSS", "Hata durağan mı? (tersten)", p["kpss"], p["kpss"] >= 0.05, "tanı"),

        ("Shapiro-Wilk", "Hatalar normal dağılıyor mu?", p["shapiro"], p["shapiro"] >= 0.05, "tanı"),

        ("Breusch-Pagan", "Hatanın büyüklüğü sabit mi?", p["bp"], p["bp"] >= 0.05, "tanı"),

    ]

SONUC_YAZISI = {("kanıt", True): "kanıt var", ("kanıt", False): "kanıt yok",

                ("tanı", True): "sorun görünmüyor", ("tanı", False): "sorun var"}

TEST_P = {ad: test_degerleri(ad) for ad in MODELLER}

TEST = {ad: test_satirlari(p) for ad, p in TEST_P.items()}

TEST_TABLO = pd.DataFrame([{

    "TEST": satir[0], "SORU": satir[1],

    **{k: v for ad in MODELLER for k, v in (

        (ad, TEST[ad][i][2] if isinstance(TEST[ad][i][2], str) else f"p {p_yaz(TEST[ad][i][2])}"),

        (f"{ad} sonuç", SONUC_YAZISI[TEST[ad][i][4], bool(TEST[ad][i][3])]))}

} for i, satir in enumerate(TEST[ERKEN])])

def kirmizi(*kotu):

    """Verilen yazıları tabloda kırmızı ve kalın gösterir."""

    return lambda v: f"color:{RENK['GUNCEL']};font-weight:bold" if v in kotu else ""

display(TEST_TABLO.style.map(kirmizi("sorun var", "kanıt yok")).hide(axis="index"))

# 14.1 Faizin katkısı gerçek mi? (yalnız V26)

# Kod 21 / 44

# 14.1 FAİZİN KATKISI

def clark_west(p, q, gecikme):

    """Clark-West testi (q: faizsiz, p: faizli tahmin); tek yönlü p."""

    fark = ((Y[VO] - q[VO]) ** 2 - (Y[VO] - p[VO]) ** 2 + (q[VO] - p[VO]) ** 2) * 1e4

    return stats.t.sf(hac(fark, np.ones(len(VO)), gecikme).tvalues[0], len(VO) - 1)

def sahte_faiz(rng, blok=6):

    """Politika faizinin aylık değişimleri bloklar hâlinde yeniden örneklenir; yönü de rastgele çevrilir."""

    degisim = np.diff(FAIZ.to_numpy())

    parcalar = []

    while sum(map(len, parcalar)) < len(degisim):

        i = rng.integers(0, len(degisim) - blok + 1)

        parcalar.append(degisim[i:i + blok])

    yol = np.cumsum(np.concatenate(parcalar)[:len(degisim)] * rng.choice([-1, 1]))

    return pd.Series(FAIZ.iloc[0] + np.r_[0, yol], index=FAIZ.index)

def p_degeri(iyi, n):

    """Rastgele sınamada p değeri: gerçek kadar iyi çıkan deneme payı (+1 düzeltmesiyle)."""

    return (iyi + 1) / (n + 1)

FAIZSIZ, PLASEBO = {}, {}  # aynı formülün faizsiz tahmini; sahte faiz testinin p değeri

satirlar = []

for ad, m in MODELLER.items() if MAKRO else ():

    p, q = WF[ad], val_oot_tahmin(m._replace(faiz=False))

    FAIZSIZ[ad] = q

    rng = rastgele()

    gercek = olc(p, VAL)["WMAPE"]

    sahte = [olc(ileri(m, VAL, veri=faiz_ekle(kohortlar.copy(), sahte_faiz(rng))), VAL)["WMAPE"]

             for _ in range(CONFIG["TEKRAR"])]

    iyi = int((np.array(sahte) <= gercek).sum())

    PLASEBO[ad] = p_degeri(iyi, len(sahte))

    X = sm.add_constant(girdi_hazirla(m, kohortlar)[1][OLGUN_NO])  # sütunlar: sabit, varsa metrik, en sonda ΔFaiz

    satirlar.append({

        "MODEL": ad, "VAL. HATASI faizsiz → faizli": f"{tr(olc(q, VAL)['WMAPE'])} → {tr(gercek)}",

        "OOT HATASI faizsiz → faizli": f"{tr(olc(q, OOT)['WMAPE'])} → {tr(olc(p, OOT)['WMAPE'])}",

        "FAİZLİ DAHA YAKIN": f"{int((hata_kazanci(p, VO, q) > 0).sum())}/{len(VO)}",

        "CLARK-WEST p": p_yaz(clark_west(p, q, UFUK[ad] - 1)),

        "VIF": tr(variance_inflation_factor(X, X.shape[1] - 1), 1),

        "GERÇEKTEN İYİ ÇIKAN SAHTE FAİZ": f"{iyi}/{len(sahte)}", "SAHTE FAİZ p": p_yaz(PLASEBO[ad])

    })

tablo(pd.DataFrame(satirlar)) if MAKRO else print("V25'te faiz yok; bu bölüm atlandı.")

# 15 - Veri sızıntısı ve aşırı uyum testleri

# Kod 22 / 44

# 15.1 GELECEĞİ BOZMA VE HEDEF KARIŞTIRMA

def en_buyuk_fark(p, q):

    """İki tahmin arasındaki en büyük fark. Biri boşken öteki doluysa sonsuz döner; boş değer sızıntıyı gizleyemez."""

    p, q = np.asarray(p, float), np.asarray(q, float)

    dolu = ~np.isnan(p) & ~np.isnan(q)

    if (np.isnan(p) != np.isnan(q)).any() or not dolu.any():

        return np.inf

    return float(np.abs(p - q)[dolu].max())

def gelecek_boz(tahmin_gunu, rng):

    """Tahmin gününde bilinmeyen her değeri (hedef, öncül, metrik, sonraki faiz) rastgele sayıyla değiştirir."""

    veri = kohortlar.copy()

    gec = (veri["HEDEF_ERISIM"] >= tahmin_gunu).to_numpy()

    veri.loc[gec, HEDEF] = rng.uniform(0.001, 0.2, gec.sum())

    for k in ONCUL_KODLARI:

        gec = (veri["AY"] + oncul_ay(k) >= tahmin_gunu).to_numpy()

        veri.loc[gec, kolon_adi(k)] = rng.uniform(0.001, 0.2, gec.sum())

    gec = (veri["AY"] >= tahmin_gunu).to_numpy()  # başvuru metrikleri: henüz açılmamış kohortlar

    for k in METRIK_KOLONLARI:

        veri.loc[gec, k] *= rng.uniform(0.5, 2, gec.sum())

    faiz = FAIZ.copy()

    faiz[faiz.index >= tahmin_gunu] = rng.uniform(5, 90, (faiz.index >= tahmin_gunu).sum())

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

print(f"Kontrol (bilerek sızıntılı eğitim): fark {KONTROL:.1e} → test {'çalışıyor' if KONTROL > 0 else 'ÇALIŞMIYOR'}\n")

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

# 15.2 Sahte girdi: aramanın tamamı sahte veriyle

# Kod 23 / 44

# 15.2 SAHTE GİRDİ

def en_iyi_skor(veri=None):

    """Aramanın tamamını yapar; her model için ulaşılan en iyi skor."""

    t = tara(GRUPLAR, veri, yalniz_skor=True)[0]

    return {ad: t.loc[(t["BILGI_AY"] <= b) & (t["GIRDI_N"] >= CONFIG["MIN_GIRDI"]), "SKOR"].min()

            for ad, b in MODEL_AY.items()}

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

# 15.3 Sürecin yeniden oynatılması

# Kod 24 / 44

# 15.3 SÜRECİN YENİDEN OYNATILMASI: seçim ve katsayılar yalnız o gün bilinenle

def o_gun_sec(e, b, veri):

    """Bölüm 10'un yapı seçimi, yalnız verilen kohortlarla (komşu düzen ve güncel model kıyası olmadan)."""

    havuz = [liste for liste in GRUPLAR if max(GIRDI_AYI[k] for k in liste[0][0]) <= b]

    t = tara(havuz, veri, satirlar=e, egitim=e, blok=True)[0]

    s = sade_sec(t[t["GIRDI_N"] >= CONFIG["MIN_GIRDI"]])

    return Model(YAPI[s["YAPI"]], MAKRO, float(s["CEZA"]), CONFIG["ILK_NOKTA"])

def zamaninda_secim(b, boz=None, sizdir=False):

    """Süreci zaman içinde yeniden oynatır. Dönen: (tahminler, seçim kaydı).

    boz: rastgele sayı üreteci verilirse gelecek her fold'da bozulur | sizdir: seçim bilerek geleceğe bakar."""

    p, kayit = np.full(len(kohortlar), np.nan), []

    girdiler = [*[oncul_kolon(k) for k in ONCUL_KODLARI if oncul_ay(k) <= b], *METRIK_KOLONLARI,

                *[k for k in FAIZ_KOLONLARI if k in map(faiz_kolonu, range(ILK_AY, b + 1))]]

    for fold in FOLDLAR:

        veri = kohortlar if boz is None else gelecek_boz(kohortlar["AY"].iloc[fold[0]] + b + 1, boz)

        if boz is not None:  # fold'un sonraki kohortları kendi gününde, kendi girdisiyle tahmin edilir

            veri.loc[fold[1:], girdiler] = kohortlar.loc[fold[1:], girdiler]

        e = bilinen(fold[0], b, veri)

        if len(e) < max(CONFIG["MIN_TREND_KOHORT"], CONFIG["BLOK_AY"] + CONFIG["BLOK_MIN_TRAIN"]):  # seçime yetmez

            continue

        m = o_gun_sec(np.r_[e, fold] if sizdir else e, b, veri)

        p[fold] = ileri(m, fold, veri=veri)[fold]

        kayit.append({"FOLD": aralik(fold), "BİLİNEN KOHORT": len(e), "O GÜN SEÇİLEN": girdi_yaz(m)})

    return p, pd.DataFrame(kayit)

SIZINTI_SECIM = {}  # seçim dahil geleceği bozma farkı (0 olmalı)

OYNATMA = {}  # hatalar: (o günkü seçim, seçilen model, güncel model)

for ad, b in MODEL_AY.items():

    p, kayit = zamaninda_secim(b)

    secilen_fold = [k for k in FOLDLAR if np.isfinite(p[k]).all()]

    for isim, q in (("O GÜNKÜ SEÇİMİN HATASI %", p), ("SEÇİLEN MODELİN HATASI %", WF[ad]),

                    ("GÜNCEL MODELİN HATASI %", GUNCEL)):

        kayit[isim] = [wmape(Y[k], q[k]) for k in secilen_fold]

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

print(f"Kontrol (seçim bilerek geleceğe baksaydı): fark {KONTROL_SECIM:.1e} →"

      f" test {'çalışıyor' if KONTROL_SECIM > 0 else 'ÇALIŞMIYOR'}")

# OOT'nin bütün değerleri bozulur, arama ve oran noktası denemeleri baştan yapılır

oot_bozuk = kohortlar.copy()

for k in [HEDEF, *ONCUL_KOLONLARI, *METRIK_KOLONLARI, *FAIZ_KOLONLARI]:

    oot_bozuk.loc[OOT, k] *= rng.uniform(0.2, 5, len(OOT))

yeniden = tara(GRUPLAR, oot_bozuk)[0]

def nokta_skorlari(veri):

    """Validasyonun seçtiği yapıların, her oran noktasındaki skoru."""

    return [olc(ileri(m._replace(nokta=q), VAL, veri=veri), VAL, veri)["SKOR"]

            for m in ARAMA.values() for q in CONFIG["NOKTALAR"]]

sinir = hata_siniri(VAL)

OOT_FARK = max(en_buyuk_fark(yeniden["SKOR"], HAM["SKOR"]),

               float((kurallar(yeniden, sinir) != kurallar(HAM, sinir)).to_numpy().sum()),

               en_buyuk_fark(nokta_skorlari(oot_bozuk), nokta_skorlari(kohortlar)))

print(f"OOT bozulunca {binlik(len(HAM))} adayın skorundaki en büyük fark {OOT_FARK:.0e} →"

      f" {'seçim OOT bilgisini kullanmıyor' if OOT_FARK == 0 else 'OOT SEÇİME SIZIYOR'}")

# 15.4 Duyarlılık ve seçimin kararlılığı

# Kod 25 / 44

# 15.4 DUYARLILIK VE SEÇİMİN KARARLILIĞI

DIGER_PENCERELER = [w for w in CONFIG["FAIZ_PENCERE_DENEME"] if w != CONFIG["FAIZ_PENCERE"]] if MAKRO else []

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

satirlar = []

for ad, m in MODELLER.items():

    satirlar.append(dene(ad, "seçilen model", m))

    satirlar += [dene(ad, f"{k} aylık fold", m, fold_ay=k) for k in range(1, 7) if k != FOLD_AY]

    satirlar.append(dene(ad, "ilk 3 ay eğitimden atılırsa", m, egitim_sec=ilk_3_haric))

    satirlar += [dene(ad, f"oran noktası {tr(q, 2)}", m._replace(nokta=q)) for q in CONFIG["NOKTALAR"] if q != m.nokta]

    if us_adlari(m):

        satirlar += [dene(ad, f"ceza {tr(c, 2)}", m._replace(ceza=c)) for c in CONFIG["CEZALAR"] if c != m.ceza]

    for pencere in DIGER_PENCERELER:

        with faiz_penceresi(pencere):

            satirlar.append(dene(ad, f"faiz penceresi {' ve '.join(map(str, pencere))} ay", m))

tablo(pd.DataFrame(satirlar), sayi(("VAL. HATASI", "SEÇİLEN MODEL, AYNI KOHORTLAR", "OOT HATASI")), "-")

def duzen_denemesi():

    """Seçilen modeller sabit; başlangıç × fold × OOT uzunluğunun bütün birleşimlerinde OOT hatası."""

    simdi = {**CONFIG, "FOLD_AY": FOLD_AY}

    d = {k: sorted({*v, simdi[k]}) for k, v in CONFIG["DUZEN_DENEME"].items()}  # şu anki düzen de eklenir

    satirlar = []

    for baslangic in d["BASLANGIC"]:

        veri = faiz_ekle(kohort_tablosu(baslangic))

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

    sonuc = {

        f"{diger_fold} aylık fold": max(artis(ileri(model, VAL, diger_fold), p0, VAL),

                                        artis(blok_cv(model, GEL, 1), q0, GEL)),

        "ilk 3 ay eğitimden atılırsa": artis(ileri(model, VAL, egitim_sec=ilk_3_haric), p0, VAL),

        "blok CV'de 3 ay ambargo": artis(blok_cv(model, GEL, ambargo=3), q0, GEL)

    }

    for pencere in DIGER_PENCERELER:

        with faiz_penceresi(pencere):

            sonuc[f"faiz penceresi {pencere}"] = max(artis(ileri(model, VAL), p0, VAL),

                                                     artis(blok_cv(model, GEL), q0, GEL))

    return sonuc

def secim_kararliligi(b):

    """Skor ağırlıkları oynatılır, validasyondan bir blok atılır, seçim yinelenir. Dönen: kazananların payı (%)."""

    rng, say = rastgele(), Counter()

    w0 = np.array(list(CONFIG["AGIRLIK"].values()))

    sec = ((HAM["BILGI_AY"] <= b) & (HAM["GIRDI_N"] >= CONFIG["MIN_GIRDI"]) & kurallar(HAM).iloc[:, 0]).to_numpy()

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

# 16 - Puan kartı (100 üzerinden)

# Kod 26 / 44

# 16 - PUAN KARTI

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

        "Seçim kararlılığı (%)": sum(v for a, v in KARARLILIK[ad].items() if set(YAPI[a]) == set(model.girdi)),

        "Duyarlılık: en büyük artış (puan)": max(DUYARLILIK[ad].values()),

        "OOT − validasyon farkı (puan)": oot["WMAPE"] - val["WMAPE"],

    }

def on_kosullar(ad, m):

    """Ön koşullar: biri bile sağlanmazsa model geçemez."""

    return {

        "Geleceği bozma farkı 0": SIZINTI[ad] == 0 and SIZINTI_SECIM[ad] == 0,

        "Test bilerek konan sızıntıyı yakalıyor": min(KONTROL, KONTROL_SECIM) > 0,

        "OOT bozulunca seçim değişmiyor": OOT_FARK == 0,

        "90+ girdi yok": not any("_90_" in kolon_adi(g) for g in m.girdi),

        f"En az {CONFIG['MIN_GIRDI']} farklı girdi": len(set(m.girdi)) >= CONFIG["MIN_GIRDI"],

        "Katsayı yönleri doğru": isaret_dogru(m),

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

    print(f"{SURUM} {ad} model: {tr(PUAN[ad])} / 100 → {'GEÇTİ' if GECTI[ad] else 'KALDI'}"

          f" (geçme notu {CONFIG['GECME_NOTU']})")

# 17 - Gelecek tahmini

# Kod 27 / 44

# 17 - GELECEK TAHMİNİ

def hata_bandi(model, e):

    """%80 tahmin bandı, çarpan olarak (alt, üst). √(1 + 1/n) ve t dağılımı küçük örnek payıdır."""

    hata = np.log(Y[e] / blok_cv(model, e, 1)[e])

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

    if model.faiz:

        degerler["ΔFaiz"] = kohortlar[faiz_kolonu(model_ayi(model))].to_numpy(float)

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

# 18 - Canlı izleme

# Kod 28 / 44

# 18 - CANLI İZLEME

def alarmlar(ad):

    """Alarm kuralları: [(kural, ayrıntı)]; ayrıntı boşsa alarm yoktur."""

    m, p, g = MODELLER[ad], WF[ad], GELECEK[ad].dropna()

    son3, son6 = OLGUN_NO[-3:], OLGUN_NO[-6:]

    kayma = [f"{DONEM[k]} ({', '.join(v)})" for k, v in zip(g.index, aralik_disi(m, g.index)) if v]

    disarda = []

    for k in son3:  # her kohort, kendi gününde kurulan bantla

        alt, ust = hata_bandi(m, bilinen(k, model_ayi(m)))

        if not alt <= Y[k] / p[k] <= ust:

            disarda.append(str(DONEM[k]))

    son6 = son6[np.isfinite(p[son6])]

    ayni_yon = len(set(np.sign(p[son6] - Y[son6]))) == 1

    liste = [

        ("Girdi eğitim aralığının dışında", ", ".join(kayma)),

        ("Son 3 sonuçtan en az 2'si bandın dışında", ", ".join(disarda) if len(disarda) >= 2 else ""),

        ("Son 6 sonuçta hata hep aynı yönde", "evet" if ayni_yon else ""),

        ("Biriken 90+ şimdiden tahmini geçti", ", ".join(str(DONEM[k]) for k in g.index if BIRIKEN[k] > g[k])),

    ]

    if MAKRO:

        faizli, faizsiz = (np.abs(q[son6] - Y[son6]).mean() * 100 for q in (p, FAIZSIZ[ad]))

        liste.append(("Son 6 sonuçta aynı formülün faizsiz hâli daha yakın", "evet" if faizsiz < faizli else ""))

    return liste

IZLEME = pd.DataFrame([{"MODEL": ad, "KURAL": kural, "DURUM": "ALARM" if ayrinti else "tamam",

                        "AYRINTI": ayrinti or "-"}

                       for ad in MODELLER for kural, ayrinti in alarmlar(ad)])

display(IZLEME.style.map(kirmizi("ALARM"), subset=["DURUM"]).hide(axis="index"))

def canli_sinav(m):

    """Modelin karar modeli olmasına engel nedenler (boşsa hazır)."""

    kor = np.array([k for k in OLGUN_NO if DONEM[k] >= CONFIG["CANLI_BASLANGIC"]], int)

    if len(kor) < CONFIG["CANLI_MIN_KOHORT"]:

        return [f"sonucu gelmiş yeni kohort {len(kor)}/{CONFIG['CANLI_MIN_KOHORT']}"]

    p = np.array([ileri(m, [k])[k] for k in kor])  # her kohort kendi gününün bilgisiyle

    y, neden = Y[kor], []

    sapma, yuksek = (p - y).mean() / y.mean() * 100, int((p > y).sum())

    if wmape(y, p) > CONFIG["KABUL_SINIRI"]:

        neden.append(f"hata %{tr(wmape(y, p))}")

    if not wmape(y, p) <= hata_siniri(kor):  # güncel modelin tahmini eksikse de buraya girer

        neden.append("güncel modelden yeterince iyi değil ya da güncel modelin tahmini eksik")

    if yuksek in (0, len(kor)) or abs(sapma) > CONFIG["CANLI_SAPMA_MAX"]:

        neden.append(f"hatalar tek yönlü ({yuksek}/{len(kor)} yüksek, ortalama sapma %{tr(sapma)})")

    return neden

for ad, m in MODELLER.items():

    neden = canli_sinav(m)

    print(f"{SURUM} {ad} model: {'GÖLGE İZLEME (' + '; '.join(neden) + ')' if neden else 'karar modeli olmaya hazır'}")

# 19 - Özet ve yorum

# Kod 29 / 44

# 19 - ÖZET VE YORUM

def ozet_tablosu():

    """İki model ve güncel model yan yana."""

    satirlar = []

    for ad, p in {**WF, "Güncel model": GUNCEL}.items():

        biz = ad in MODELLER

        satirlar.append({

            "MODEL": f"{SURUM} {ad}" if biz else ad, "FORMÜL": formul(MODELLER[ad])[8:] if biz else "-",

            "VALİDASYON HATASI": f"%{tr(wmape(Y[VAL], p[VAL]))}", "OOT HATASI": f"%{tr(wmape(Y[OOT], p[OOT]))}",

            "DÖNÜŞ (VAL. / VAL.+OOT)": f"{donus_yaz(p, VAL)} · {donus_yaz(p, VO)}",

            "YÜKSEK TAHMİN": f"{int((p[VO] > Y[VO]).sum())}/{len(VO)}",

            "PUAN": f"{tr(PUAN[ad])} ({'geçti' if GECTI[ad] else 'kaldı'})" if biz else "-"

        })

    return pd.DataFrame(satirlar)

def yorum(ad):

    """Modelin güçlü ve zayıf yanları, sonuçlardan yazılır."""

    p, k, m = WF[ad], OOT_KONTROL[ad], MODELLER[ad]

    val, oot = (wmape(Y[s], p[s]) for s in (VAL, OOT))

    g_val, g_oot = (wmape(Y[s], GUNCEL[s]) for s in (VAL, OOT))

    yuksek, n = int((p[VO] > Y[VO]).sum()), len(VO)

    sapma = (p[VO] - Y[VO]).mean() / Y[VO].mean() * 100

    yakin = int((hata_kazanci(p, OOT, GUNCEL) > 0).sum())

    c = []

    def fark(a, b):

        """'%37 daha düşük' yazısı."""

        return f"%{abs(1 - a / b) * 100:.0f} daha {'düşük' if a <= b else 'YÜKSEK'}"

    c.append(f"**Güncel modele karşı:** hata validasyonda {fark(val, g_val)}, OOT'de {fark(oot, g_oot)};"

             f" OOT'nin {len(OOT)} kohortunun {yakin} tanesinde daha yakın.")

    c.append(f"**Trend:** yön değiştiren {donus_noktasi(p, VO)[1]} ayın {donus_noktasi(p, VO)[0]} tanesini bildi.")

    if not k["GECTI"]:

        kullanilan = "yedek yapı kullanılıyor" if k["MODEL"] is YEDEK[ad] else "yine de kullanılıyor, dikkat"

        c.append(f"**OOT kontrolü:** validasyonun seçtiği {girdi_yaz(ARAMA[ad])} OOT'de geçemedi"

                 f" (%{tr(k['YENI'])}; {yedek_hatasi(k)}); {kullanilan}.")

    else:

        c.append("**OOT kontrolü:** validasyonun seçtiği yapı kontrolü geçti.")

    if yuksek >= 0.75 * n or yuksek <= 0.25 * n:

        c.append(f"**Tek yöne sapıyor:** {n} kohortun {yuksek} tanesinde yüksek tahmin,"

                 f" ortalama sapma {'+' if sapma > 0 else '−'}%{tr(abs(sapma))}.")

    if oot > 1.5 * val:

        c.append(f"**OOT hatası validasyondan yüksek:** beklenen hata %{tr(val)} değil, %{tr(oot)} civarıdır.")

    fazla = PUAN[ad] - CONFIG["GECME_NOTU"]

    if fazla < 2:  # notun altında ya da sınıra çok yakın

        zayif = KART.assign(kayip=KART["AĞIRLIK"] - KART[f"{ad} puan"]).nlargest(3, "kayip")["ÖLÇÜ"]

        c.append(f"**Geçme notu{'nun altında' if fazla < 0 else 'na çok yakın'}:** {tr(PUAN[ad])}"

                 f" (not {CONFIG['GECME_NOTU']}). En çok puan kaybettiren ölçüler: {', '.join(zayif)}.")

    if not KOSUL[ad].all():

        c.append("**Ön koşul sağlanmadı:** puanı ne olursa olsun model geçemez (Bölüm 16).")

    if MAKRO:

        kanit = "faizin katkısı destekleniyor" if PLASEBO[ad] < 0.05 else "faizin katkısı kesin kanıtlanmış sayılmaz"

        c.append(f"**Faiz:** sahte faiz testinde p = {tr(PLASEBO[ad], 3)}; {kanit}.")

    c.append(f"**Seçim az veriye dayanıyor:** model her fold'da o günkü bilgiyle yeniden seçilseydi"

             f" hata %{tr(OYNATMA[ad][0])} olurdu (bu model %{tr(OYNATMA[ad][1])}, güncel model %{tr(OYNATMA[ad][2])}).")

    asan = [k for k in TAHMIN_NO if BIRIKEN[k] > GELECEK[ad][k]]

    if asan:

        c.append("**Şimdiden aşılan tahminler:** " + ", ".join(

            f"{DONEM[k]} (biriken %{tr(BIRIKEN[k], 2)}, tahmin %{tr(GELECEK[ad][k], 2)})" for k in asan)

            + ". Bu kohortlar büyük olasılıkla tahminden yüksek kapanır.")

    return f"**{SURUM} {ad} model** — `{formul(m)}`\n\n" + "\n".join(f"* {s}" for s in c)

tablo(ozet_tablosu())

uyum = []  # Bölüm 5'te kendiliğinden kısalan ayarlar

if MIN_TRAIN < CONFIG["MIN_TRAIN"]:

    uyum.append(f"en az eğitim {CONFIG['MIN_TRAIN']} yerine {MIN_TRAIN} kohort (az eğitim sonucu daha oynak yapar)")

if FOLD_AY < CONFIG["FOLD_AY"]:

    uyum.append(f"fold uzunluğu {CONFIG['FOLD_AY']} yerine {FOLD_AY} ay (en az {CONFIG['MIN_FOLD']} fold için)")

if uyum:

    display(Markdown(f"**Düzen uyumu:** {'; '.join(uyum)}."))

display(Markdown("\n\n".join(map(yorum, MODELLER))))

sizinti_yok = KOSUL.iloc[:3].to_numpy().all()

display(Markdown(

    f"**Veri sızıntısı:** {'bütün testler temiz' if sizinti_yok else 'TESTLERDEN BİRİ KALDI, sonuçları kullanmayın'}."

    f" Boşluk 2.1'deki ayarlardan bağımsız, modelin ayından hesaplandı.\n\n"

    f"**Sınırlar:** validasyon {len(VAL)}, OOT {len(OOT)} kohort; veri az, küçük farklar şansa bağlı olabilir."

    f" OOT kararda bir kez kullanıldı; tarafsız sınav {CONFIG['CANLI_BASLANGIC']} ve sonrasıdır."))

# 20 - Sunum

# Kod 30 / 44

# 20 - SUNUM: ortak görünüm ve sayfa düzeni

TURUNCU, MOR, SOLUK = RENK["TURUNCU"], RENK["MOR"], RENK["SOLUK"]

SAYFA_N = 14

SAYFALAR = {}  # sayfa numarası → (başlık, sayfa resmi)

yazi_tipleri = {f.name for f in font_manager.fontManager.ttflist}

YAZI_TIPI = "Arial" if "Arial" in yazi_tipleri else "DejaVu Sans"

STIL = {

    "font.family": YAZI_TIPI, "font.size": 12, "text.color": RENK["GERCEK"], "axes.labelcolor": RENK["YAZI"],

    "xtick.color": RENK["YAZI"], "ytick.color": RENK["YAZI"], "axes.edgecolor": RENK["IZGARA"],

    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,

    "xtick.major.size": 0, "ytick.major.size": 0

}

def yazi_tipi(px, kalin=False):

    """Sayfa başlığı ve dipnotu için yazı tipi (piksel boyuyla)."""

    ozellik = font_manager.FontProperties(family=YAZI_TIPI, weight="bold" if kalin else "normal")

    return ImageFont.truetype(font_manager.findfont(ozellik), px)

def satirlara_bol(yazi, tip, en):

    """Yazı sığmıyorsa iki dengeli satıra böler; ':' işaretinden sonra bölmeyi yeğler."""

    if tip.getlength(yazi) <= en:

        return [yazi]

    k = yazi.split(" ")

    ikili = [(" ".join(k[:i]), " ".join(k[i:])) for i in range(1, len(k))]

    return list(min(ikili, key=lambda s: max(map(tip.getlength, s)) - 0.18 * en * s[0].endswith(":")))

def baslik(fig, yazi, alt=None):

    """Sayfanın başlığını ve alt başlığını kaydeder; sayfa_yap() üstte yazar."""

    fig.sayfa_basligi = (yazi, alt)

def sayfa_yap(no, ciz, *girdi, dipnot=None, kirp=True):

    """Bir slaydı çizer, 16:9 sayfaya yerleştirir (başlık, grafik, dipnot, sayfa no), gösterir ve saklar."""

    with plt.rc_context(STIL):

        fig = ciz(*girdi)

        bellek = io.BytesIO()

        fig.savefig(bellek, dpi=200, bbox_inches="tight" if kirp else None, pad_inches=0.06, facecolor="white")

        plt.close(fig)

    en, boy, kenar, alt_kenar = 3200, 1800, 120, 118

    sayfa = Image.new("RGB", (en, boy), "white")

    kalem, genislik, y = ImageDraw.Draw(sayfa), en - 2 * kenar, 84

    yazi, alt = fig.sayfa_basligi

    for satir in satirlara_bol(yazi, yazi_tipi(72, True), genislik):

        kalem.text((kenar, y), satir, font=yazi_tipi(72, True), fill=RENK["GERCEK"])

        y += 90

    for i, satir in enumerate(satirlara_bol(alt, yazi_tipi(40), genislik) if alt else ()):

        kalem.text((kenar, y + 10 + 54 * i), satir, font=yazi_tipi(40), fill=RENK["YAZI"])

        y += 64 if i == 0 else 0

    ust = max(y + 56, 250)

    yer = boy - alt_kenar - ust - (70 if dipnot else 0)  # grafiğe kalan yükseklik

    govde = Image.open(bellek).convert("RGB")

    oran = min(genislik / govde.width, yer / govde.height, 1.05)

    govde = govde.resize((round(govde.width * oran), round(govde.height * oran)), Image.LANCZOS)

    sol, tepe = kenar + (genislik - govde.width) // 2, ust + round(min((yer - govde.height) * 0.3, 110))

    sayfa.paste(govde, (sol, tepe))

    if dipnot:

        kalem.text((sol + round(28 * oran), tepe + govde.height + 18), dipnot, font=yazi_tipi(36), fill=RENK["YAZI"])

    kalem.text((kenar, boy - 84), f"{no} / {SAYFA_N}", font=yazi_tipi(34), fill="#8A93A3")

    SAYFALAR[no] = (yazi, sayfa)

    display(sayfa.resize((en // 2, boy // 2), Image.LANCZOS))

def ay_adi(i):

    """Satır numarasından dönem adı: '2025-07'."""

    return str(kohortlar["AY"].iloc[i])

def donem_adi(kod):

    """202302 → '2023-02'."""

    return f"{str(kod)[:4]}-{str(kod)[4:]}"

def kutu_ekseni(fig, yer, zemin):

    """Zemini boyalı, çerçevesiz yazı kutusu (0-1 koordinatlı)."""

    ax = fig.add_axes(yer)

    ax.set(facecolor=zemin, xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))

    ax.spines[:].set_visible(False)

    return ax

# modele giren girdi → model adı (rengi)

giren = {g: ad for ad, m in reversed(MODELLER.items()) for g in m.girdi}

# Sayfa 1 · Özet

# Kod 31 / 44

# Sayfa 1 - Özet

def slayt1_ozet():

    """Amaç, hedef, aday girdiler, veri ve altı adım."""

    fig = plt.figure(figsize=(15, 7.25))

    baslik(fig, f"L12M90 Erken Uyarı Modeli · {SURUM}")

    cizici = fig.canvas.get_renderer()

    # Üst satır: amaç, formül gibi okunur

    parcalar = [f"Öncül gecikme (ilk {ILK_AY}–{SON_AY} ay)", "×", "Dönüşüm oranı"]

    parcalar += ["×", "Politika faizi değişimi"] if MAKRO else []

    fig.text(0, 0.93, "Proje amacı:", fontweight="bold", fontsize=13, va="center")

    x = 0.108

    for parca in [*parcalar, "→", "12 aylık tutarsal 90+ tahmini"]:

        isaret, sonuc = parca in "×→", parca.startswith("12")

        zemin = RENK["YESIL"] if sonuc else "#DCE6F5"

        kutu = None if isaret else {"boxstyle": "round,pad=0.55", "fc": zemin, "ec": "none"}

        t = fig.text(x + (0 if isaret else 0.012), 0.93, parca, va="center", fontsize=15 if isaret else 13, bbox=kutu,

                     color="white" if sonuc else RENK["GERCEK"], fontweight="bold" if sonuc else "normal")

        x = t.get_window_extent(cizici).x1 / fig.bbox.width + (0.008 if isaret else 0.02)

    # Orta: üç kart; her satır (koyu yazı, açıklama)

    metrik_adi = {"KKB": "KKB skoru", "MM": "MM skoru", "PD": "kalibre PD", "LIMIT": "ortalama limit"}

    metrik = [metrik_adi[k] for k in METRIK_KOLON if {k, f"{k}3"} & set(ADAY_METRIK)]

    kartlar = [

        (0, 0.25, "Hedef", [

            (HEDEF, ""), ("", "Kredi kartı kohortunun ilk 12 ayında\n90+ gün gecikmeye düşen tutar oranı."),

            ("Öncül X_Y:", "Y. ayda X+ gün\ngecikmedeki tutarın oranı.")]),

        (0.265, 0.47, f"Aday girdiler ({len(ADAY_ONCUL) + len(metrik) + MAKRO} değişken)", [

            (f"Gecikme öncülleri ({len(ADAY_ONCUL)}):", textwrap.fill(" · ".join(ADAY_ONCUL), 50)),

            (f"Başvuru anı ({len(metrik)}):", " · ".join(metrik) + "\n(kendileri ve 3 aylık ortalamaları)"),

            ("Makro (1):" if MAKRO else "Makro:", "politika faizi değişimi (ΔFaiz)" if MAKRO else "yok"),

            ("İki model:",

             f"{ERKEN} model {MODEL_AY[ERKEN]}. ayın, {GEC} model {MODEL_AY[GEC]}. ayın sonunda hazır.")]),

        (0.75, 0.25, "Veri", [

            ("Kohort:", f"{ay_adi(0)} – {ay_adi(TAHMIN_NO[-1])}"), ("Sonucu bilinen:", f"{len(OLGUN_NO)}"),

            ("Tahmin edilecek:", f"{len(TAHMIN_NO)}"), ("Bilgi ayı:", str(BILGI)), ("Birim:", "aylık kart kohortu")]),

    ]

    for x0, en, ad, satirlar in kartlar:

        ax = kutu_ekseni(fig, [x0, 0.405, en, 0.43], RENK["KUTU"])

        sol, y = 0.0112 / en, 0.69

        ax.text(sol, 0.845, ad, fontsize=14.5, fontweight="bold")

        for koyu, duz in satirlar:

            t = ax.text(sol, y, koyu, fontsize=11.5, fontweight="bold", color=RENK["GERCEK"] if duz else RENK["MAVI"])

            girinti = t.get_window_extent(cizici).width / ax.bbox.width + 0.003 / en if koyu else 0

            for i, parca in enumerate(duz.split("\n") if duz else ()):

                y -= 0.095 if i else 0

                ax.text(sol + (girinti if i == 0 else 0), y, parca, fontsize=11.5, color=RENK["YAZI"])

            y -= 0.125

    # Alt: altı adım

    adimlar = [

        ("1 · Veri", f"{ay_adi(0)}'den başlar;\nsonucu belli olmayan\nkohort eğitime girmez"),

        ("2 · Havuz",

         f"En az {CONFIG['MIN_GIRDI']} girdi\n{'(faiz hariç):' if MAKRO else 'birlikte:'}\n{binlik(len(ADAY))} aday"),

        ("3 · Walk-forward",

         f"{len(VAL)} kohort validasyon:\n{len(foldlar(VAL))}-fold, her fold'da\nen çok {FOLD_AY} ay"),

        ("4 · Seçim", f"Trend, ±%{CONFIG['KABUL_SINIRI']:.0f} sapma, aşırı\nuyum, güncel modelden\n"

                      f"en az %{KURAL['IYILESME_MIN'] or 0:.0f} düşük hata"),

        ("5 · OOT", f"{len(OOT)} kohort; seçilen model\nburada son kez\nkontrol edildi"),

        ("6 · Tahmin", f"{len(OLGUN_NO)} kohortla eğitim,\n{len(TAHMIN_NO)} kohort tahmin"),

    ]

    for i, (ust, alt) in enumerate(adimlar):

        ax = kutu_ekseni(fig, [i * 0.1703, 0.03, 0.1483, 0.30], RENK["GERCEK"])

        ax.text(0.07, 0.86, ust, va="top", fontsize=13.5, fontweight="bold", color="#8DB4EC")

        ax.text(0.07, 0.64, alt, va="top", fontsize=12, color="white", linespacing=1.4)

        if i:

            fig.text(i * 0.1703 - 0.011, 0.18, "→", ha="center", va="center", fontsize=13, color=RENK["YAZI"])

    return fig

sayfa_yap(1, slayt1_ozet, kirp=False)

# Sayfa 2 · 12M90 sık yön değiştiriyor

# Kod 32 / 44

# Sayfa 2 - 12M90 sık yön değiştiriyor

def slayt2_tarihce():

    """Aylık 12M90 çubukları; yönün değiştiği aylar turuncu. Altta başvuru adedi ve ortalama limit."""

    y = Y[OLGUN_NO] * 100

    x = np.arange(len(OLGUN_NO))

    # Dönüş: bir önceki büyük değişime göre yönü değişen ay

    dy = np.diff(y)

    buyuk = np.flatnonzero(np.abs(dy) > CONFIG["YON_TOLERANSI"] * 100)  # küçük oynamalar yok sayılır

    donus = buyuk[1:][np.sign(dy[buyuk[1:]]) != np.sign(dy[buyuk[:-1]])] + 1

    fig = plt.figure(figsize=(16, 7.4))

    baslik(fig, f"12M90 sık yön değiştiriyor: {len(y)} ayda {len(donus)} dönüş",

           "Eksen başvuru ayı. Turuncu: yönün değiştiği ay. Modelden istenen, bu dönüşleri önceden görmek.")

    izgara = fig.add_gridspec(3, 1, height_ratios=[4.4, 1.2, 1.2], left=0.075, right=0.99, top=0.84, bottom=0.06,

                              hspace=0.3)

    # Üst panel: aylık 12M90 ve yıl ortalamaları

    ax = fig.add_subplot(izgara[0])

    ax.bar(x, y, width=0.78, color=[TURUNCU if i in donus else RENK["MAVI"] for i in x])

    for xi, v in zip(x, y):

        ax.text(xi, v + 0.03, tr(v, 2), ha="center", va="bottom", fontsize=10)

    yil = kohortlar["AY"].iloc[OLGUN_NO].dt.year.to_numpy()

    for k in np.unique(yil):

        a, b = x[yil == k][[0, -1]]

        ax.plot([a - 0.4, b + 0.4], [y.max() * 1.17] * 2, color=RENK["GRI"], lw=1.2)

        ax.text((a + b) / 2,

                y.max() * 1.19, f"{k} ortalaması %{tr(y[yil == k].mean(), 2)}", ha="center", va="bottom",

                fontweight="bold")

    ax.set(ylim=(0, y.max() * 1.27), yticks=[])

    alanlar = [ax]

    # Alt iki şerit: aylık başvuru (bin) ve ortalama limit; ilk, en yüksek ve son değer yazılır

    for no, seri, bicim in [(1, kohortlar["BASVURU_ADEDI"].to_numpy(float) / 1000, binlik),

                            (2, kohortlar["ORTALAMA_LIMIT"].to_numpy(float), lambda v: f"\\${binlik(v)}")]:

        ax = fig.add_subplot(izgara[no])

        v = seri[OLGUN_NO]

        ax.bar(x, v, width=0.78, color=SOLUK)

        for i in sorted({0, int(v.argmax()), len(v) - 1}):

            ax.text(i, v[i] + v.max() * 0.04, bicim(v[i]), ha="center", va="bottom", fontweight="bold", fontsize=11)

        ax.set(ylim=(0, v.max() * 1.3), yticks=[])

        alanlar.append(ax)

    # Panel adları ve ortak zaman ekseni

    for ax, ad in zip(alanlar, ["12M90\n(%)", "Başvuru\nbin / ay", "Ortalama\nlimit"]):

        ax.text(-0.012, 0.45, ad, transform=ax.transAxes, ha="right", va="center", fontweight="bold")

        ax.set(xlim=(-0.6, len(x) - 0.4), xticks=[])

    alanlar[-1].set_xticks(x[::3], [ay_adi(i) for i in OLGUN_NO[::3]])

    return fig

sayfa_yap(2, slayt2_tarihce)

# Sayfa 3 · Öncüller 12M90 ile birlikte hareket ediyor

# Kod 33 / 44

# Sayfa 3 - Öncüller 12M90 ile birlikte hareket ediyor

def egilim_paneli(ax, ad, kolon, renk, bicim, carpan=100):

    """Aylık eğilim. Gri çizgi 12M90'ın kendisi, panelin ölçeğine yayılmış: yalnız yön karşılaştırılır."""

    v = kohortlar[kolon].to_numpy(float) * carpan

    h = Y * 100

    # 2. ayı dolmamış kohortta başvuru sayısı çok az

    dolu = np.flatnonzero(np.isfinite(v) & (kohortlar["GOZLENEN_AY"].to_numpy() >= 2))

    alt = v[dolu].min()

    ust = v[dolu].max()

    son = dolu[-1]

    # Yeşil alan: sonucu henüz belli olmayan kohortlar | gri çizgi: 12M90 | renkli çizgi: girdinin kendisi

    ax.axvspan(OLGUN_NO[-1] + 0.5, len(kohortlar) - 0.5, color=RENK["TAHMIN"], lw=0)

    ax.plot(OLGUN_NO, (h[OLGUN_NO] - h[OLGUN_NO].min()) / np.ptp(h[OLGUN_NO]) * (ust - alt) + alt, color=RENK["GRI"],

            lw=1.6)

    ax.plot(dolu, v[dolu], color=renk, lw=2.4)

    ax.plot(son, v[son], "o", ms=6, color=renk, clip_on=False)

    ax.set(xlim=(-0.5, len(kohortlar) - 0.5), ylim=(alt - (ust - alt) * 0.08, ust + (ust - alt) * 0.1), xticks=[],

           yticks=[])

    ax.spines["bottom"].set_visible(False)

    def yaz(x, y, yazi, **ek):

        """Panelin içine, eksen oranlarıyla (0-1) yazı koyar."""

        return ax.text(x, y, yazi, transform=ax.transAxes, **ek)

    yaz(0, 1.05, ad, fontweight="bold", fontsize=13)

    yaz(1, 1.05, f"kor. {tr(np.corrcoef(v[OLGUN_NO], h[OLGUN_NO])[0, 1], 2, True)}", ha="right")

    yaz(0, -0.05, f"{ay_adi(0)}: {bicim(v[0])}", va="top", color=RENK["YAZI"], fontsize=10.5)

    yaz(1, -0.05, f"{ay_adi(son)}: {bicim(v[son])}", va="top", ha="right", color=renk, fontweight="bold", fontsize=10.5)

def egilim_lejanti(fig, cizgiler):

    """Eğilim slaytlarının ortak lejantı."""

    ogeler = [Line2D([], [], color=r, lw=2.4, label=y) for r, y in cizgiler] + [

        Line2D([], [], color=RENK["GRI"], lw=1.6, label="12M90 (ayrı ölçek)"),

        Patch(color=RENK["TAHMIN"], label="Sonucu henüz belli olmayan kohortlar")

    ]

    fig.legend(handles=ogeler, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.5 / fig.get_figheight()),

               ncol=len(ogeler), frameon=False, columnspacing=1.8)

def slayt3_onculler():

    """Öncüllerin aylık eğilimi; modele girenler modelin rengiyle çizilir."""

    satir_n = int(np.ceil(len(ONCUL_KODLARI) / 6))

    fig, eksen = plt.subplots(satir_n, 6, figsize=(16, 3.3 * satir_n))

    fig.subplots_adjust(left=0.012, right=0.988, top=0.78, bottom=0.07, hspace=0.55, wspace=0.12)

    baslik(fig, "Öncüller 12M90 ile birlikte hareket ediyor")

    egilim_lejanti(fig, [(RENK[ad], f"{ad} modelde") for ad in MODELLER] + [(MOR, "Modele girmeyen")])

    for ax, k in zip(eksen.flat, ONCUL_KODLARI):

        egilim_paneli(ax, k, kolon_adi(k), RENK[giren[k]] if k in giren else MOR, lambda v: f"%{tr(v, 2)}")

    for ax in eksen.flat[len(ONCUL_KODLARI):]:

        ax.axis("off")

    return fig

sayfa_yap(3, slayt3_onculler)

# Sayfa 4 · Başvuru metrikleri

# Kod 34 / 44

# Sayfa 4 - Başvuru metrikleri

def slayt4_basvuru():

    """Başvuru metriklerinin (KKB, MM, PD, limit) aylık eğilimi."""

    fig, eksen = plt.subplots(1, 4, figsize=(16, 4.4))

    fig.subplots_adjust(left=0.012, right=0.988, top=0.66, bottom=0.12, wspace=0.1)

    giren_ek = [k for k in TUM_METRIKLER if k in giren]

    baslik(fig, f"Başvuru metriklerinden modele giren: {' ve '.join(giren_ek)}" if giren_ek

           else "Başvuru metrikleri modele girmedi")

    giren_modeller = [(RENK[ad], f"{ad} modelde") for ad in dict.fromkeys(giren[k] for k in giren_ek)]

    egilim_lejanti(fig, [*giren_modeller, (MOR, "Modele girmeyen")])

    metrikler_ = [  # 3 aylık ortalamalar da denendi; çizim aylık değerlerle

        ("KKB skoru", "KKB", 1, binlik), ("MM skoru", "MM", 100, lambda v: f"%{tr(v, 1)}"),

        ("Kalibre PD", "PD", 100, lambda v: f"%{tr(v, 2)}"), ("Ortalama limit", "LIMIT", 1, lambda v: f"\\${binlik(v)}")

    ]

    for ax, (ad, k, carpan, bicim) in zip(eksen, metrikler_):

        renk_modeli = giren.get(k) or giren.get(f"{k}3")  # kendisi ya da 3 aylık ortalaması modeldeyse

        egilim_paneli(ax, ad, TUM_METRIKLER[k], RENK[renk_modeli] if renk_modeli else MOR, bicim, carpan)

    return fig

sayfa_yap(4, slayt4_basvuru)

# Sayfa 5 · Dönüşüm oranı (V25) ya da faiz etkisi (V26)

# Kod 35 / 44

# Sayfa 5 - Dönüşüm oranı (V25) ya da faiz etkisi (V26)

def slayt5_donusum():

    """V25: modelin öğrendiği dönüşüm oranı ve öncüllerin oran oynaklığı."""

    fig, (sol, sag) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [2, 1]})

    fig.subplots_adjust(left=0.04, right=0.985, top=0.79, bottom=0.08, wspace=0.12)

    baslik(fig, "Modelin öğrendiği tek sayı: dönüşüm oranı",

           "Dönüşüm oranı = 12. aydaki 90+ ÷ erken gecikme. Kesikli çizgi: bugün kullanılan oran.")

    for ad, m in MODELLER.items():

        # Sol: gerçekleşen oran ÷ modelin bugün kullandığı oran

        oran = Y / girdi_hazirla(m, kohortlar)[0][0]

        merkez = donusum_orani(m, OLGUN_NO)[0]

        sol.plot(OLGUN_NO, oran[OLGUN_NO] / merkez, color=RENK[ad], lw=2.4, marker="o", ms=4,

                 label=f"{ad} model: bugünkü oran {tr(merkez, 3)}")

    sol.axhline(1, color=RENK["GERCEK"], lw=1.4, ls=(0, (5, 3)))

    sol.set_xticks(OLGUN_NO[::3], [ay_adi(i)[2:] for i in OLGUN_NO[::3]])

    sol.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1)))

    sol.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)

    sol.legend(loc="upper right", frameon=False)

    sol.set_title("Gerçekleşen oran ÷ bugün kullanılan oran", loc="left", fontweight="bold", fontsize=13)

    # Sağ: her öncülün dönüşüm oranının oynaklığı (standart sapma / ortalama)

    r = {k: Y[OLGUN_NO] / kohortlar[kolon_adi(k)].to_numpy(float)[OLGUN_NO] for k in ONCUL_KODLARI}

    oynak = pd.Series({k: v.std() / v.mean() * 100 for k, v in r.items()}).sort_values()

    sag.barh(range(len(oynak)), oynak, height=0.68,

             color=[RENK[giren[k]] if k in giren else SOLUK for k in oynak.index])

    for i, v in enumerate(oynak):

        sag.text(v + 0.4, i, f"%{tr(v)}", va="center", fontweight="bold" if oynak.index[i] in giren else "normal")

    sag.set(yticks=range(len(oynak)), yticklabels=oynak.index, xticks=[], xlim=(0, oynak.max() * 1.15))

    sag.invert_yaxis()

    sag.spines["bottom"].set_visible(False)

    sag.set_title("Oranın oynaklığı (renkli: modele giren)", loc="left", fontweight="bold", fontsize=13)

    return fig

def slayt5_faiz():

    """V26: dönüşüm oranı ile ΔFaiz birlikte; sağda aynı formülün faizsiz ve faizli hatası."""

    b = model_ayi(MODELLER[GEC])

    degisim = kohortlar[faiz_kolonu(b)].to_numpy()[OLGUN_NO]

    x = np.arange(len(OLGUN_NO))

    fig, (ust, alt) = plt.subplots(2, 1, figsize=(16, 7.6), sharex=True)

    fig.subplots_adjust(left=0.045, right=0.74, top=0.85, bottom=0.06, hspace=0.3)

    korlar = []

    for ad, m in MODELLER.items():

        # Üst: dönüşüm oranı, kendi ortancasına göre

        oran = Y[OLGUN_NO] / girdi_hazirla(m, kohortlar)[0][0, OLGUN_NO] * 100

        kor = np.corrcoef(oran, kohortlar[faiz_kolonu(model_ayi(m))].to_numpy()[OLGUN_NO])[0, 1]

        korlar.append(kor)

        ust.plot(x, oran / np.median(oran), color=RENK[ad], lw=2.6, marker="o", ms=4,

                 label=f"{carpim(onculler(m.girdi))} → 90_12 (ΔFaiz ile korelasyon {tr(kor, 2, True)})")

    baslik(fig, "Faiz hızla artınca aynı gecikme daha çok 90+’ya dönüşüyor" if all(k > 0 for k in korlar)

           else "Faiz ve dönüşüm oranı")

    ust.axhline(1, color=RENK["GRI"], lw=1)

    ust.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1)))

    ust.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)

    ust.legend(loc="upper right", frameon=False)

    ust.set_title("Dönüşüm oranı ÷ kendi ortancası", loc="left", fontweight="bold", fontsize=13)

    # Alt: ΔFaiz çubukları (artış turuncu, düşüş mavi)

    alt.bar(x, degisim, width=0.75, color=np.where(degisim >= 0, TURUNCU, RENK["MAVI"]))

    alt.axhline(0, color=RENK["YAZI"], lw=1)

    alt.set(xlim=(-1, len(x)))

    alt.set_xticks(x[::3], [ay_adi(i) for i in OLGUN_NO[::3]])

    alt.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 0, True) if v else "0"))

    alt.set_title(f"ΔFaiz: politika faizinin son {PENCERE_YAZI} aylık değişimi (puan, kohortun {b}. ayında)",

                  loc="left",

                  fontweight="bold", fontsize=13)

    # Sağ: faiz eklenince hata nasıl değişti?

    fig.text(0.77, 0.85, "Hata (WMAPE)", fontweight="bold", fontsize=13)

    fig.text(0.77, 0.815, "aynı formül: faizsiz → faizli", color=RENK["YAZI"])

    for i, ad in enumerate(MODELLER):

        for j, (donem, s) in enumerate({"validasyon": VAL, "OOT": OOT}.items()):

            y = 0.72 - 0.33 * i - 0.12 * j

            fig.text(0.77, y, f"%{tr(wmape(Y[s], FAIZSIZ[ad][s]))} → %{tr(wmape(Y[s], WF[ad][s]))}", fontsize=20,

                     fontweight="bold", color=RENK[ad])

            fig.text(0.77, y - 0.03, f"{ad} model, {donem}", color=RENK["YAZI"])

    return fig

sayfa_yap(5, slayt5_faiz if MAKRO else slayt5_donusum)

# Sayfa 6 · Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı

# Kod 36 / 44

# Sayfa 6 - Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı

def slayt6_walk_forward(ad):

    """Walk-forward şeması. Her satır bir fold: eğitim, sonucu o gün bilinmeyenler ve tahmin edilen aylar."""

    b = model_ayi(MODELLER[ad])

    renkler = {

        "Eğitim": RENK["EGITIM"], "Sonucu o gün bilinmeyen": RENK["BOSLUK"], "Validasyon": TURUNCU, "OOT": MOR,

        "Tahmin": RENK["YESIL"]

    }

    n_olgun = len(OLGUN_NO)

    n_son = int(np.flatnonzero(np.isfinite(GELECEK[ad].reindex(range(len(kohortlar)))))[-1]) + 1

    adimlar = [("Validasyon", k) for k in foldlar(VAL)] + [("OOT", k) for k in foldlar(OOT)]

    boy = max(6.4, 0.37 * len(adimlar) + 2.7)  # fold kısalınca satır artar, grafik uzar

    fig, ax = plt.subplots(figsize=(16, boy))

    fig.subplots_adjust(left=0.115, right=0.99, top=1 - 0.83 / boy, bottom=0.9 / boy)

    baslik(fig, "Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı",

           f"{len(foldlar(VAL))}-fold walk-forward validation, her fold'da en çok {FOLD_AY} ay validasyon"

           f" ({ad} model). Etiketteki sayı, o gün eğitimde kullanılan kohort sayısı.")

    def cubuk(satir, bas, n, tur, yazi=None):

        """Bir satıra renkli çubuk ve (varsa) üstüne yazı koyar."""

        ax.barh(satir, n, left=bas, height=0.68, color=renkler[tur], edgecolor="white", lw=1.2)

        if yazi:

            ax.text(bas + n / 2, satir, yazi, ha="center", va="center", fontweight="bold",

                    color=RENK["GERCEK"] if tur == "Eğitim" else "white")

    # İlk satır: verinin bölünmesi (ilk eğitim, validasyon, OOT, tahmin)

    etiketler = ["Bölme"]

    cubuk(0, 0, VAL[0], "Eğitim", f"İlk eğitim · {VAL[0]}")

    cubuk(0, VAL[0], len(VAL), "Validasyon", f"Validasyon · {len(VAL)}")

    cubuk(0, OOT[0], len(OOT), "OOT", f"OOT · {len(OOT)}")

    cubuk(0, n_olgun, n_son - n_olgun, "Tahmin", f"Tahmin · {n_son - n_olgun}")

    # Fold satırları: o gün eğitimde kullanılan kohortlar ve tahmin edilen fold

    for satir, (tur, fold) in enumerate(adimlar, 1):

        n = len(bilinen(fold[0], b))

        cubuk(satir, 0, n, "Eğitim")

        cubuk(satir, n, fold[0] - n, "Sonucu o gün bilinmeyen")

        cubuk(satir, fold[0], len(fold), tur)

        etiketler.append(f"{'OOT ' if tur == 'OOT' else ''}{ay_adi(fold[0])} · {n}")

    # Son satır: üretim (sonucu bilinen bütün kohortlarla eğitim, gelecek tahmini)

    cubuk(len(adimlar) + 1, 0, n_olgun, "Eğitim")

    cubuk(len(adimlar) + 1, n_olgun, n_son - n_olgun, "Tahmin")

    etiketler.append(f"Üretim · {n_olgun}")

    yer = np.arange(0, n_son, 3)

    ax.set(yticks=range(len(etiketler)), yticklabels=etiketler, xticks=yer, xticklabels=[ay_adi(i) for i in yer],

           xlim=(0, n_son))

    ax.invert_yaxis()

    ax.spines["bottom"].set_visible(False)

    fig.legend(handles=[Patch(color=r, label=k) for k, r in renkler.items()], loc="lower left",

               bbox_to_anchor=(0.11, 0.0), ncol=5, frameon=False)

    return fig

sayfa_yap(6, slayt6_walk_forward, ERKEN)

# Sayfa 7 · Aday taraması

# Kod 37 / 44

# Sayfa 7 - Aday taraması

def slayt7_arama():

    """Aday taramasının özeti: her panelde grubun en iyi adayı; son panel makine öğrenmesi kıyası."""

    def en_iyi(grup):

        """Grubun en iyi adayı: (skor, WMAPE); grup boşsa None."""

        return tuple(grup.sort_values("SKOR").iloc[0][["SKOR", "WMAPE"]]) if len(grup) else None

    uygun, elenen = ADAY[ADAY["YON"]], ELENEN[ELENEN["YON"]]  # katsayı yönü doğru adaylar

    m = uygun["METRIK"]

    # Dört panel; her birinde etiket → o gruptaki en iyi aday

    paneller = {

        "Bilgi ayı": {f"{k}. ay": en_iyi(uygun[uygun["BILGI_AY"] == k]) for k in range(ILK_AY, SON_AY + 1)},

        "Girdi sayısı (faiz hariç)": {

            **{f"{k} (filtre dışı)": en_iyi(elenen[elenen["GIRDI_N"] == k]) for k in range(1, CONFIG["MIN_GIRDI"])},

            **{str(k): en_iyi(uygun[uygun["GIRDI_N"] == k]) for k in sorted(uygun["GIRDI_N"].unique())}},

        "Başvuru metriği": {"Yok": en_iyi(uygun[m == ""]), **{

            ad: en_iyi(uygun[m.str.startswith(k)])

            for ad, k in (("MM", "MM"), ("KKB", "KKB"), ("Limit", "LIMIT"), ("PD", "PD"))}},

        "Metriğin hâli": {"Aylık": en_iyi(uygun[(m != "") & ~m.str.endswith("3")]),

                          "3 ay ort.": en_iyi(uygun[m.str.endswith("3")])},

    }

    fig = plt.figure(figsize=(16, 5.2))

    eksen = [

        fig.add_axes([x, 0.03, w, 0.71])

        for x, w in [(0.048, 0.115), (0.25, 0.115), (0.44, 0.115), (0.63, 0.115), (0.865, 0.115)]

    ]

    baslik(fig, f"{binlik(len(ADAY) + len(ELENEN))} aday denendi; seçimi kurallar yaptı")

    kucuk = 1 - 0.62 / 5.2

    fig.text(0.012, kucuk, "Gruptaki en iyi aday:", color=RENK["YAZI"])

    fig.text(0.125, kucuk, f"{SURUM} skoru", fontweight="bold")

    fig.text(0.192, kucuk, f"{SURUM} hatası (WMAPE, %)", fontweight="bold", color=MOR)

    fig.text(0.34, kucuk, "(düşük iyi; mavi: en iyi grup)", color=RENK["YAZI"])

    # İlk dört panel: çubuk = skor; en iyi grup mavi

    ust = max(v[0] for p in paneller.values() for v in p.values() if v)

    for ax, (ad, satirlar) in zip(eksen, paneller.items()):

        satirlar = {k: v for k, v in satirlar.items() if v}

        enk = min((v[0] for v in satirlar.values()), default=0)

        for i, (skor, w) in enumerate(satirlar.values()):

            ax.barh(i, skor / ust * 11, height=0.6, color=RENK["MAVI"] if skor == enk else SOLUK)

            ax.text(17, i, tr(skor), ha="right", va="center", fontweight="bold")

            ax.text(22, i, tr(w), ha="right", va="center", color=MOR)

        ax.set(xlim=(0, 22), ylim=(max(5.6, len(satirlar) - 0.4), -0.6), xticks=[],

               yticks=range(len(satirlar)), yticklabels=list(satirlar))

        ax.spines["bottom"].set_visible(False)

        ax.set_title(ad, loc="left", fontweight="bold", fontsize=13, x=-0.3 if ad == "Bilgi ayı" else -0.38)

    # Beşinci panel: makine öğrenmesi modellerinin validasyon hatası

    ax = eksen[-1]

    for j, ad in enumerate(MODELLER):

        for i, v in enumerate([wmape(Y[VAL], WF[ad][VAL]), *ML_WMAPE[ad]]):

            ax.text(10 + j * 13, i, tr(v), ha="right", va="center", color=RENK[ad],

                    fontweight="bold" if i == 0 else "normal")

        ax.text(10 + j * 13, -0.62, ad, ha="right", va="center", color=RENK[ad], fontsize=11)

    ax.set(xlim=(0, 24), xticks=[], yticks=range(len(ML_WMAPE) + 1), yticklabels=[SURUM, *ML_WMAPE.index])

    ax.set_ylim(len(ML_WMAPE) + 0.6, -0.6)

    ax.spines["bottom"].set_visible(False)

    ax.set_title("Makine öğrenmesi, val. hatası", loc="left", fontweight="bold", fontsize=13, x=-0.72, pad=16)

    return fig

sayfa_yap(7, slayt7_arama)

# Sayfa 8 · Adaylardan iki sade modele

# Kod 38 / 44

# Sayfa 8 - Binlerce adaydan iki sade modele

METRIK_ACIKLAMA = {

    "KKB": "ortalama KKB skoru", "MM": "ortalama MM skoru", "PD": "kalibre PD", "LIMIT": "ortalama limit"

}

# Başvuru metriği kodu → slayttaki açıklaması (aylık değer ve 3 aylık ortalama)

TERIM = {f"{k}{e}": v + (" (3 ay ort.)" if e else "") for k, v in METRIK_ACIKLAMA.items() for e in ("", "3")}

def fonksiyon_yaz(model):

    """Bölüm 11'deki formül, sayfaya uygun aralıklarla. Oranlar yüzde olarak girilir ve çıkar."""

    return formul(model).replace("(+", "(").replace(" −", " − ").replace(" +", " + ").replace("  ", " ")

def terim_yaz(model):

    """Fonksiyondaki her terimin anlamı."""

    pencere = " ve ".join(str(w) for w in CONFIG["FAIZ_PENCERE"])

    terimler = [

        f"{k}: {GIRDI_AYI[k]}. ayda {k.split('_')[0]}+ gün gecikmedeki tutarın oranı (%)"

        for k in dict.fromkeys(onculler(model.girdi))

    ]

    terimler += [f"{k}: {TERIM[k]}" for k in metrikler(model.girdi)]

    if model.faiz:

        terimler.append(

            f"ΔFaiz: {model_ayi(model)}. aydaki politika faizi − {pencere} ay önceki faizlerin ortalaması (puan)")

    return terimler

def slayt8_huni():

    """Aday hunisi (hangi kuralı kaç aday geçti) ve altında seçilen modellerin açık fonksiyonu."""

    fig, eksen = plt.subplots(2, 2, figsize=(16, 8.0), gridspec_kw={"height_ratios": [5.1, 1.75]})

    fig.subplots_adjust(left=0.012, right=0.988, top=0.835, bottom=0.015, wspace=0.03, hspace=0.06)

    baslik(fig, f"{binlik(len(ADAY) + len(ELENEN))} adaydan iki sade modele",

           "Kurallar validasyonda sırayla uygulandı; son satır OOT kontrolünden sonraki karardır.")

    satir_n = max(len(huni(ad)) for ad in MODELLER) + 2  # iki panelde satır yüksekliği aynı olsun

    for ax, kutu, ad in zip(*eksen, MODELLER):

        # Huni Bölüm 10'daki sayılardan çizilir; son satır karardır

        k = OOT_KONTROL[ad]

        kontrol = "OOT kontrolünü geçti" if k["GECTI"] else "OOT kontrolünde elendi"

        durum = ("sabitlenmiş model" if CONFIG["DONDUR"] else "seçilen model" if k["MODEL"] is ARAMA[ad]

                 else "önceki yapıya dönüldü")

        adimlar = [*huni(ad), (f"validasyonun seçtiği: {girdi_yaz(ARAMA[ad])} → {kontrol}", 1),

                   (f"{durum}: {girdi_yaz(MODELLER[ad])}", 1)]

        for i, (yazi, adet) in enumerate(adimlar):  # çubuk boyu adım sırasını gösterir, sayıyla orantılı değildir

            genislik = 40 - 3.6 * i

            son = i == len(adimlar) - 1

            ax.barh(i, genislik, height=0.8, color=RENK["GERCEK"] if son else RENK[ad])

            ax.text(1.5, i, binlik(adet), color="white", fontsize=16, fontweight="bold", va="center")

            ax.text(genislik + 1.5, i, yazi, va="center", color=RENK["GERCEK"] if son else RENK["YAZI"], fontsize=12.5,

                    fontweight="bold" if son else "normal")

        ax.set(xlim=(0, 100), ylim=(satir_n - 0.5, -0.5))

        ax.set_title(f"{ad} model", loc="left", fontweight="bold", fontsize=14, color=RENK[ad])

        ax.axis("off")

        # Altta: modelin açık fonksiyonu ve terimlerin anlamı

        kutu.set(facecolor=RENK["KUTU"], xticks=[], yticks=[])

        kutu.spines[:].set_visible(False)

        kutu.text(0.02, 0.91, f"{ad} modelin fonksiyonu", transform=kutu.transAxes, va="top", fontsize=12,

                  fontweight="bold", color=RENK[ad])

        yazi = fonksiyon_yaz(MODELLER[ad])

        kutu.text(0.02, 0.72, yazi, transform=kutu.transAxes, va="top", fontweight="bold",

                  fontsize=min(14, 14 * 74 / len(yazi)))  # uzun formül tek satıra sığsın

        kutu.text(0.02, 0.07, "\n".join(terim_yaz(MODELLER[ad])), transform=kutu.transAxes, va="bottom", fontsize=11.5,

                  color=RENK["YAZI"], linespacing=1.4)

    return fig

sayfa_yap(8, slayt8_huni)

# Sayfa 9 · Hata: güncel model ve yeni modeller

# Kod 39 / 44

# Sayfa 9 - Hata: güncel model ve bu sürüm

def slayt9_hata():

    """Sol: validasyon ve OOT hatası (WMAPE). Sağ: kohort başına yüzde fark; gölgeli bant ±%15."""

    fig, (sol, sag) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 2.1]})

    fig.subplots_adjust(left=0.035, right=0.985, top=0.8, bottom=0.12, wspace=0.12)

    seriler = [("Güncel model", GUNCEL, RENK["GUNCEL"]), *[(f"{SURUM} {ad}", p, RENK[ad]) for ad, p in WF.items()]]

    for i, (ad, p, renk) in enumerate(seriler):

        for j, s in enumerate((VAL, OOT)):

            v = wmape(Y[s], p[s])

            sol.bar(j + (i - 1) * 0.27, v, width=0.25, color=renk, label=ad if j == 0 else None)

            sol.text(j + (i - 1) * 0.27, v + 0.3, tr(v), ha="center", fontweight="bold")

    sol.set_xticks([0, 1], ["Validasyon", "OOT"])

    sol.set_yticks([])

    sol.set_title("Hata, WMAPE (%)", loc="left", fontweight="bold", fontsize=13)

    # Sağ panel: kohort kohort fark

    sinir = CONFIG["KABUL_SINIRI"]

    sag.axhspan(-sinir, sinir, color=RENK["SERIT"], lw=0)

    sag.axhline(0, color=RENK["GRI"], lw=1)

    for ad, p, renk in seriler:

        sag.plot(VO, (p[VO] / Y[VO] - 1) * 100, color=renk, lw=2.2, marker="o", ms=4,

                 ls=(0, (5, 3)) if ad == "Güncel model" else "-")

    # eksen −%20 ile +%34 arası; daha büyük fark varsa genişler

    uc = np.concatenate([(p[VO] / Y[VO] - 1) * 100 for _, p, _ in seriler])

    alt, ust = min(-20, uc.min() - 2), max(34, uc.max() + 2)

    sag.axvline(OOT[0] - 0.5, color=TURUNCU, lw=1.2, ls=":")

    sag.text(OOT[0] - 0.4, ust - 1, "OOT", color=TURUNCU, fontweight="bold", va="top")

    sag.set(ylim=(alt, ust), xticks=VO[::2], xticklabels=[ay_adi(i) for i in VO[::2]])

    sag.tick_params(axis="x", labelsize=10)

    sag.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("+" if v > 0 else "−") + f"%{abs(v):.0f}" if v else "0"))

    sag.set_title(f"Kohort başına fark (gölgeli: ±%{sinir:.0f})", loc="left", fontweight="bold", fontsize=13)

    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.925), ncol=3, frameon=False)

    def ok(ad, s):

        """'güncel model → bu model' hata yazısı."""

        return f"%{tr(wmape(Y[s], GUNCEL[s]))} → %{tr(wmape(Y[s], WF[ad][s]))}"

    baslik(fig, f"Güncel modelden {SURUM} {ERKEN} modele hata: validasyon {ok(ERKEN, VAL)}, OOT {ok(ERKEN, OOT)}")

    return fig

sayfa_yap(9, slayt9_hata)

# Sayfa 10 · Trend değişimi

# Kod 40 / 44

# Sayfa 10 - Trend değişimi

def slayt10_trend():

    """Bir önceki aya göre değişim. Koyu çubuk: gerçekleşen; renkli çubuk: modelin tahmini."""

    fig, eksen = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)

    fig.subplots_adjust(left=0.04, right=0.985, top=0.78, bottom=0.12, wspace=0.05)

    dg = np.diff(Y[VO]) * 100

    for ax, (ad, p) in zip(eksen, WF.items()):

        ax.bar(np.arange(len(dg)) - 0.2, dg, width=0.38, color=RENK["GERCEK"], label="Gerçekleşen")

        ax.bar(np.arange(len(dg)) + 0.2, np.diff(p[VO]) * 100, width=0.38, color=RENK[ad], label=f"{SURUM} {ad}")

        ax.axhline(0, color=RENK["GRI"], lw=1)

        ax.set_xticks(range(0, len(dg), 3), [ay_adi(i) for i in VO[1:][::3]])

        (dv, nv), (dt, nt) = donus_noktasi(p, VAL), donus_noktasi(p, VO)

        ax.set_title(f"{ad} model: dönüşlerin validasyonda {dv}/{nv}, OOT dahil {dt}/{nt} tanesi doğru", loc="left",

                     fontweight="bold", fontsize=13)

        ax.legend(frameon=False, loc="upper right")

    eksen[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1, True) if v else "0"))

    baslik(fig, "Trend değişimi: bir önceki aya göre değişim (puan)")

    return fig

sayfa_yap(10, slayt10_trend)

# Sayfa 11-12 · Tahminler

# Kod 41 / 44

# Sayfa 11-12 - Tahminler

def tahmin_tablosu(ax, ad):

    """Grafiğin altındaki tablo: bütün modellerin aylık tahminleri (%).

    Grafikteki model koyu yazılır ve bandı eklenir."""

    def yaz(v):

        """Sayı 2 basamakla; değer yoksa '–'."""

        return tr(v, 2) if np.isfinite(v) else "–"

    satirlar = [("Tahmin (%)", [ay_adi(i) for i in TAHMIN_NO], "baslik")]

    for m in MODELLER:

        satirlar.append((f"{SURUM} {m} model", [yaz(v) for v in GELECEK[m]], "secili" if m == ad else ""))

        if m == ad:

            satirlar.append(

                ("%80 hata bandı",

                 [f"{yaz(v * BANT[m][0])} – {yaz(v * BANT[m][1])}" if np.isfinite(v) else "–"

                  for v in GELECEK[m]], "bant"))

    satirlar.append(("Güncel model", [yaz(v) for v in GUNCEL[TAHMIN_NO] * 100], ""))

    ilk = 0.15  # ilk sütunun genişliği

    en = (1 - ilk) / len(TAHMIN_NO)

    for i, (isim, degerler, tur) in enumerate(satirlar):

        if tur in ("secili", "bant"):

            ax.axhspan(i - 0.5, i + 0.5, color=RENK[ad], alpha=0.10, lw=0)

        if tur != "secili":  # modelin satırı ile bandı arasına çizgi çekilmez

            ax.axhline(i + 0.5, color=RENK["GRI"] if tur == "baslik" else RENK["IZGARA"], lw=1)

        bicim = {

            "va": "center", "fontsize": 11 if tur == "bant" else 12.5,

            "fontweight": "bold" if tur in ("baslik", "secili") else "normal",

            "color": RENK[ad] if tur == "secili" else RENK["YAZI"] if tur in ("baslik", "bant") else RENK["GERCEK"]

        }

        ax.text(0.008, i, isim, **bicim)

        for j, deger in enumerate(degerler):

            ax.text(ilk + (j + 0.5) * en, i, deger, ha="center", **bicim)

    ax.set(xlim=(0, 1), ylim=(len(satirlar) - 0.5, -0.5))

    ax.axis("off")

def slayt11_tahmin(ad):

    """Tahmin grafiği (gerçekleşen, model, %80 hata bandı, güncel model) ve altında tahmin tablosu."""

    p = WF[ad]

    gelecek = GELECEK[ad].dropna()

    taban = 1.0  # eksen %1'den başlar, dönüşler okunsun diye

    fig, (ax, alt) = plt.subplots(2, 1, figsize=(16, 9.4), gridspec_kw={"height_ratios": [5.6, 1.85]})

    fig.subplots_adjust(left=0.045, right=0.985, top=0.87, bottom=0.015, hspace=0.14)

    # Arka plan: OOT (turuncu) ve tahmin dönemi (yeşil)

    ax.axvspan(OOT[0] - 0.5, OOT[-1] + 0.5, color=RENK["OOT"], lw=0)

    ax.axvspan(OOT[-1] + 0.5, len(kohortlar) - 0.5, color=RENK["TAHMIN"], lw=0)

    ax.fill_between(gelecek.index, gelecek * BANT[ad][0], gelecek * BANT[ad][1], color=RENK[ad], alpha=0.14, lw=0,

                    label="%80 hata bandı")

    g = np.flatnonzero(np.isfinite(GUNCEL) & (np.arange(len(kohortlar)) >= VAL[0] - 3))

    ax.plot(g, GUNCEL[g] * 100, color=RENK["GUNCEL"], lw=2, ls=(0, (5, 3)), label="Güncel model")

    o = OLGUN_NO[OLGUN_NO >= VAL[0] - 3]

    ax.plot(o, Y[o] * 100, color=RENK["GERCEK"], lw=2.8, marker="o", ms=5, label="Gerçekleşen")

    ax.plot(VO, p[VO] * 100, color=RENK[ad], lw=2.4, marker="o", ms=4, label=f"{SURUM} {ad} model")

    ax.plot(np.r_[VO[-1], gelecek.index], np.r_[p[VO[-1]] * 100, gelecek], color=RENK[ad], lw=2.4, marker="o", ms=5,

            mfc="white", mew=2)

    # Tahmin etiketleri: güncel modelin çizgisine değmeyecek yere yazılır

    for k, v in gelecek.items():

        alta = np.isfinite(GUNCEL[k]) and GUNCEL[k] * 100 >= v - 0.05  # etiket, güncel modelin çizgisine değmesin

        onceki = gelecek.get(k - 1, p[VO[-1]] * 100)

        sonraki = gelecek.get(k + 1, v)

        yon = np.sign(v - onceki) + np.sign(sonraki - v)  # +2: çıkıyor, 0: dönüyor, -2: iniyor

        # Alttaki etiketin yatay kayması: komşu noktaların etiketine çarpmasın

        if not alta:

            kay = 0

        elif yon == 2 and min(v - onceki, sonraki - v) > 0.05:

            kay = 17

        elif v - onceki > 0.05:

            kay = 3

        elif sonraki > v + 0.05:

            kay = 0

        else:

            kay = -9

        etiket_yeri = (20, -4) if alta and k == gelecek.index[-1] else (kay, -20 if alta else 10)

        ax.annotate(tr(v, 2), (k, v), textcoords="offset points", xytext=etiket_yeri, ha="center", color=RENK[ad],

                    fontweight="bold", fontsize=11, path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    ust = max(np.nanmax(GUNCEL[g]) * 100, (gelecek * BANT[ad][1]).max(), Y[o].max() * 100) + 0.2

    ax.set(xlim=(VAL[0] - 3.5, len(kohortlar) - 0.4), ylim=(taban, ust))

    ax.text(OOT[0] - 0.4, ust - 0.02, "OOT", va="top", fontweight="bold", color=TURUNCU)

    ax.text(OOT[-1] + 0.6, ust - 0.02, "Tahmin", va="top", fontweight="bold", color=RENK["YESIL"])

    # Renk atama güncellemesinin yapıldığı kohortun işareti

    if CONFIG["RENK_ATAMA"] in DONEM:

        renk_atama = int(np.flatnonzero(DONEM == CONFIG["RENK_ATAMA"])[0])

        ax.axvline(renk_atama, color=RENK["GRI"], lw=1.2, ls=":")

        ax.text(renk_atama - 0.12, taban + 0.04, "Renk atama\ngüncellemesi", ha="right", va="bottom", fontsize=10.5,

                color=RENK["YAZI"])

    yer = np.arange(VAL[0] - 3, len(kohortlar), 3)

    ax.set_xticks(yer, [ay_adi(i) for i in yer])

    ax.tick_params(axis="x", pad=9)

    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"%{tr(v)}"))

    ax.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)

    ax.set_axisbelow(True)

    v, o_, gv, go = (tr(wmape(Y[s], q[s])) for q in (p, GUNCEL) for s in (VAL, OOT))

    baslik(fig, f"{SURUM} {ad} model: tahmin {model_ayi(MODELLER[ad])}. ayın sonunda hazır",

           f"Hata (WMAPE): validasyon %{v}, OOT %{o_}   ·   güncel model aynı kohortlarda %{gv} ve %{go}")

    h, e = ax.get_legend_handles_labels()

    sira = [e.index(k) for k in ("Gerçekleşen", f"{SURUM} {ad} model", "%80 hata bandı", "Güncel model")]

    ax.legend([h[i] for i in sira], [e[i] for i in sira], loc="lower left", bbox_to_anchor=(0, 0.995), ncol=4,

              frameon=False)

    tahmin_tablosu(alt, ad)

    return fig

def uyari_notu():

    """Dipnot: biriken 90+'sı tahminleri geçen ya da onlara yaklaşan kohortlar; öncüllerin aralık dışı olduğu aylar."""

    asan, yakin = [], []

    for k in TAHMIN_NO:

        t = [GELECEK[ad][k] for ad in MODELLER if np.isfinite(GELECEK[ad][k])]

        yazi = f"{ay_adi(k)} (%{tr(BIRIKEN[k], 2)})"

        if BIRIKEN[k] > max(t):

            asan.append(yazi)

        elif BIRIKEN[k] > min(t) - 0.03:

            yakin.append(yazi)

    notlar = [f"{' ve '.join(asan)} şimdiden iki tahminin de üstünde"] if asan else []

    notlar += [f"{' ve '.join(yakin)} tahminlere çok yakın"] if yakin else []

    disi = [any(o in onculler(m.girdi) for m in MODELLER.values() for o in aralik_disi(m, [k])[0]) for k in TAHMIN_NO]

    ilk = next((i for i in range(len(disi)) if all(disi[i:])), None)  # bu aydan sonra hep aralık dışı

    cumleler = ["; ".join(notlar)] if notlar else []

    if ilk is not None:

        cumleler.append(f"{ay_adi(TAHMIN_NO[ilk])}'den itibaren öncüller eğitimde görülmemiş seviyede.")

    return ". ".join(cumleler) or None

for no, ad in enumerate(MODELLER, 11):

    sayfa_yap(no, slayt11_tahmin, ad, dipnot=uyari_notu())

# Sayfa 13 · Sınav düzeni nasıl seçildi?

# Kod 42 / 44

# Sayfa 13 - Sınav düzeni nasıl seçildi (27.12.2026 taramasının kaydı)

DUZEN_KAYDI = {  # ortalama düzen puanı: 1,00 = ortadaki düzen, düşük iyi

    "Eğitim başlangıcı": {"2023-01": 1.123, "2023-02": 1.020, "2023-03": 1.105, "2023-04": 1.104, "2023-05": 1.097,

                          "2023-06": 1.148, "2023-07": 1.203},

    "En az eğitim": {"4 ay": 1.158, "6 ay": 1.104, "8 ay": 0.959},

    "Fold uzunluğu": {"2 ay": 1.107, "3 ay": 1.101, "4 ay": 1.0996, "5 ay": 1.091},

}

EN_IYI_DUZENLER = [("2023-02", "8 ay", "5 ay", 0.863), ("2023-02", "8 ay", "4 ay", 0.875),

                   ("2023-03", "8 ay", "5 ay", 0.885), ("2023-03", "8 ay", "4 ay", 0.892),

                   ("2023-02", "8 ay", "3 ay", 0.895)]

def slayt13_duzen():

    """Üç kırılımda ortalama düzen puanı, en iyi 5 düzen ve şu anki düzen."""

    simdi = (donem_adi(CONFIG["BASLANGIC"]), f"{MIN_TRAIN} ay", f"{FOLD_AY} ay")

    fig = plt.figure(figsize=(15, 7.25))

    ayni = simdi == EN_IYI_DUZENLER[0][:3]  # şu anki ayar, taramanın seçtiği düzen mi?

    baslik(fig, f"Eğitim {simdi[0]}'den başlıyor: 84 düzen denendi" if ayni

           else "Düzen taraması kaydı (27.12.2026): 84 düzen denendi",

           "7 başlangıç ayı × 3 eğitim uzunluğu × 4 fold uzunluğu. Son 6 ay (OOT) bu seçimde kapalı tutuldu."

           " Düzen V25 ve V26 için ortak seçildi.")

    fig.text(0.004, 0.965, "Ortalama düzen puanı: hata ve aylık değişim hatası birlikte."

             " 1,00 = ortadaki düzen; düşük iyi. Mavi: şu anki ayar"

             + ("." if ayni else " (kayıtta varsa)."), fontsize=11.5, color=RENK["YAZI"], va="center")

    for (ad, d), secilen, (x0, en) in zip(DUZEN_KAYDI.items(), simdi, ((0, 0.43), (0.485, 0.20), (0.74, 0.26))):

        ax = fig.add_axes([x0, 0.56, en, 0.30])

        ax.bar(range(len(d)), d.values(), width=0.68, color=[RENK["MAVI"] if k == secilen else "#C9D1DD" for k in d])

        for i, (k, v) in enumerate(d.items()):

            ax.text(i, v + 0.025, tr(v, 2), ha="center", fontweight="bold" if k == secilen else "normal")

        ax.set(ylim=(0, 1.38), yticks=[], xlim=(-0.5, len(d) - 0.5))

        ax.set_xticks(range(len(d)), list(d), fontsize=11.5)

        fig.text(x0 + 0.004, 0.905, ad, fontsize=13.5, fontweight="bold", va="center")

    # Sol alt: en iyi 5 düzen

    fig.text(0.009, 0.478, "En iyi 5 düzen", fontsize=13.5, fontweight="bold", va="center")

    ax = fig.add_axes([0, 0.02, 0.47, 0.43])

    ax.axis("off")

    ax.set(xlim=(0, 1), ylim=(6, 0))

    for i, satir in enumerate([("Başlangıç", "En az eğitim", "Fold", "Düzen puanı"), *EN_IYI_DUZENLER]):

        secili = satir[:3] == simdi

        if secili:

            ax.axhspan(i, i + 1, color=RENK["MAVI"], alpha=0.10, lw=0)

        for x, v in zip((0.02, 0.34, 0.60, 0.98), satir):

            ax.text(x, i + 0.5, v if isinstance(v, str) else tr(v, 3), va="center", ha="right" if x > 0.9 else "left",

                    fontsize=12, fontweight="bold" if secili or i == 0 else "normal",

                    color=RENK["YAZI" if i == 0 else "GERCEK"])

        ax.axhline(i + 1, color=RENK["GRI"] if i == 0 else RENK["IZGARA"], lw=1 if i == 0 else 0.7)

    # Sağ alt: okuma kutusu

    ax = kutu_ekseni(fig, [0.52, 0.02, 0.48, 0.48], RENK["KUTU"])

    kutular = [

        ("Seçilen düzen" if ayni else "Şu anki düzen (taramanın seçtiğinden farklı)",

         (f"Eğitim {simdi[0]}'den, en az {simdi[1]}." if ayni else

          f"Başlangıç {simdi[0]}, en az {simdi[1]} eğitim, fold {simdi[2]}.")

         + f" Validasyon {len(VAL)} ay\n({ay_adi(VAL[0])} – {ay_adi(VAL[-1])}),"

         f" OOT {len(OOT)} ay ({ay_adi(OOT[0])} – {ay_adi(OOT[-1])})."),

        ("Ne önemli?", "Başlangıç ayı ve en az 8 ay eğitim.\nFold uzunluğu neredeyse fark etmiyor."),

        ("OOT uzunluğu nasıl seçildi?", "Sonuca bakılmadan, baştan sabitlendi. OOT sonucuna bakıp uzunluk\n"

                                        "seçmek veri sızıntısı olurdu; öteki uzunluklar sonraki sayfada."),

    ]

    for i, (koyu, duz) in enumerate(kutular):

        ax.text(0.035, 0.93 - i * 0.31, koyu, va="top", fontsize=12.5, fontweight="bold", color=RENK["MAVI"])

        ax.text(0.035, 0.85 - i * 0.31, duz, va="top", fontsize=12, linespacing=1.35)

    return fig

sayfa_yap(13, slayt13_duzen, kirp=False)

# Sayfa 14 · Düzen değişse de sonuç değişiyor mu?

# Kod 43 / 44

# Sayfa 14 - Düzen değişince sonuç

def slayt14_duzen_denemesi():

    """Sol: OOT uzunluğuna göre hata (şu anki başlangıç ve fold'la). Sağ: bütün düzenlerde güncel modele göre kazanç."""

    sinir = KURAL["IYILESME_MIN"] or 0

    kazanc = {ad: DUZEN[f"{ad} kazanç"].to_numpy() for ad in MODELLER}

    hep_iyi = min(v.min() for v in kazanc.values()) > 0

    fig = plt.figure(figsize=(15, 7.25))

    baslik(fig, "Düzen değişse de hata güncel modelin altında kalıyor" if hep_iyi

           else "Düzen değişince hata bazı düzenlerde güncel modeli aşıyor",

           "Seçilen iki model; başlangıç, fold ve OOT uzunluğunun bütün birleşimlerinde yeniden sınandı.")

    # Sol: OOT uzunluğu

    d = DUZEN[(DUZEN["BASLANGIC"] == CONFIG["BASLANGIC"]) & (DUZEN["FOLD_AY"] == FOLD_AY)]

    ax = fig.add_axes([0.03, 0.17, 0.44, 0.70])

    ax.axvspan(CONFIG["OOT_AY"] - 0.4, CONFIG["OOT_AY"] + 0.4, color=RENK["OOT"], lw=0)

    ax.plot(d["OOT_AY"], d["GUNCEL"], color=RENK["GUNCEL"], lw=2.6, ls=(0, (5, 3)), marker="o", ms=5,

            label="Güncel model")

    for ad in MODELLER:

        ax.plot(d["OOT_AY"], d[ad], color=RENK[ad], lw=2.6, marker="o", ms=5, label=f"{SURUM} {ad}")

    for s in d.to_dict("records"):

        ustteki = max(MODELLER, key=lambda ad: s[ad])  # iki modelin etiketi çakışmasın: üstteki üste, alttaki alta

        for ad, renk in (("GUNCEL", RENK["GUNCEL"]), *((ad, RENK[ad]) for ad in MODELLER)):

            alta = ad in MODELLER and ad != ustteki

            ax.text(s["OOT_AY"], s[ad] + (-0.75 if alta else 0.6), tr(s[ad]), ha="center",

                    va="top" if alta else "bottom", fontsize=10.5, color=renk, fontweight="bold")

    ax.set(ylim=(0, d[["GUNCEL", *MODELLER]].to_numpy().max() * 1.2), yticks=[])

    ax.set_xticks(d["OOT_AY"], [f"{n} ay" for n in d["OOT_AY"]], fontsize=11.5)

    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1), ncol=3, frameon=False, fontsize=11.5)

    fig.text(0.03, 0.965, "OOT uzunluğuna göre hata (WMAPE, %)", fontsize=13.5, fontweight="bold", va="center")

    fig.text(0.03, 0.085, f"Gölgeli: bu sunumdaki OOT uzunluğu ({CONFIG['OOT_AY']} ay)."

             " Uzun OOT, kısa OOT'nin aylarını da içerir.", fontsize=11, color=RENK["YAZI"], va="center")

    # Sağ: bütün düzenler

    ax = fig.add_axes([0.60, 0.17, 0.39, 0.70])

    for i, (ad, v) in enumerate(kazanc.items()):

        ax.scatter(v, i + np.random.default_rng(0).uniform(-0.26, 0.26, len(v)), s=16, color=RENK[ad], alpha=0.4, lw=0)

        ax.plot([np.median(v)] * 2, [i - 0.36, i + 0.36], color=RENK["GERCEK"], lw=2.4)

        ax.text(np.median(v), i - 0.40, f"ortanca %{np.median(v):.0f}", ha="center", fontsize=11.5, fontweight="bold")

        ax.text(-0.04, i, f"{SURUM} {ad}\n{DUZEN_IYI[ad]} / {len(v)}", transform=ax.get_yaxis_transform(),

                ha="right", va="center", fontsize=12.5, fontweight="bold", color=RENK[ad], linespacing=1.5)

    ax.axvline(sinir, color=RENK["GUNCEL"], lw=1.6, ls=(0, (5, 3)))

    ax.text(sinir + 0.8, 1.5, f"sınır: %{sinir:.0f}", color=RENK["GUNCEL"], fontsize=11, va="center")

    ax.set(ylim=(1.6, -0.6), xlim=(min(0, *(v.min() - 3 for v in kazanc.values())), 90), yticks=[])

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"%{v:.0f}".replace("-", "−")))

    ax.tick_params(axis="x", labelsize=11.5)

    fig.text(0.505, 0.965, f"{len(DUZEN)} düzen birleşiminde OOT hatası güncel modelden ne kadar düşük?", fontsize=13.5,

             fontweight="bold", va="center")

    fig.text(0.505, 0.915, "Her nokta bir düzen: başlangıç × fold uzunluğu × OOT uzunluğu", fontsize=11.5,

             color=RENK["YAZI"], va="center")

    fig.text(0.505, 0.085, "Seçilen modeller sabit; yalnız düzen değişiyor. Bu sınav seçimde kullanılmadı.",

             fontsize=11, color=RENK["YAZI"], va="center")

    return fig

sayfa_yap(14, slayt14_duzen_denemesi, kirp=False)

# Sunum dosyaları

# Kod 44 / 44

# SUNUM DOSYALARI

def sunumu_kaydet(ad):

    """Sayfaları PDF ve PPTX olarak kaydeder."""

    sayfalar = [SAYFALAR[no] for no in sorted(SAYFALAR)]

    resimler = [resim for _, resim in sayfalar]

    resimler[0].save(f"{ad}.pdf", save_all=True, append_images=resimler[1:], resolution=240, quality=95)

    print(f"Kaydedildi: {ad}.pdf ({len(sayfalar)} sayfa)")

    try:

        from pptx import Presentation

        from pptx.util import Inches

    except ImportError:

        print("PPTX yazılamadı: python-pptx kurulu değil (kurmak için: pip install python-pptx).")

        return

    sunum = Presentation()

    sunum.slide_width, sunum.slide_height = Inches(13.333), Inches(7.5)

    for yazi, resim in sayfalar:

        bellek = io.BytesIO()

        resim.save(bellek, "PNG")

        slayt = sunum.slides.add_slide(sunum.slide_layouts[6])  # 6: boş sayfa düzeni

        gorsel = slayt.shapes.add_picture(bellek, 0, 0, width=sunum.slide_width)

        gorsel.name = yazi[:60]

    sunum.save(f"{ad}.pptx")

    print(f"Kaydedildi: {ad}.pptx")

if CONFIG["SUNUM_KAYDET"]:

    sunumu_kaydet(f"L12M90_{SURUM}_1_sunum")

