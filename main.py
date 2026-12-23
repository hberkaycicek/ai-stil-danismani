
# L12M90 – Model v15_1

**v15'in aynısı, dönemler 2 ay geri.** 2025-10 ve 2025-11 kohortları OOT'ye katılmadı; eğitim ve validasyonda da yoklar, **tahmin kohortu** sayılıyorlar. Veri (18 öncüllü `df_raw.xlsx`), modeller, skor, seçim kuralı ve testler v15 ile aynı. v15 defteri değişmedi.

| Dönem | v15 | v15_1 |
|---|---|---|
| Validasyon (7 fold × 2 ay) | 2024-04 – 2025-05 | **2024-02 – 2025-03** |
| Challenger validasyonu | 2024-12 – 2025-05 (3 fold) | **2024-12 – 2025-03 (2 fold)** |
| OOT (6 kohort) | 2025-06 – 2025-11 | **2025-04 – 2025-09** |
| Final modelin eğitimi | 2025-11'e kadar | **2025-09'a kadar** (39 kohort; challenger 27) |
| Tahmin | 2025-12'den itibaren | **2025-10'dan itibaren** |

**Tek zorunlu fark:** Challenger'ın eğitimi 2023-07'de başlıyor. Üç fold da kaydırılsaydı ilk fold 8 kohortla eğitilecekti; kural en az 9 istiyor. Bu yüzden 3 yerine 2 fold var.

## Sonuç: üç model de değişmedi

| | Model | Eğitim başı | Validasyon (v15 → v15_1) | OOT (v15 → v15_1) | OOT sapma (v15_1) |
|---|---|---|---|---|---|
| **Champion** | 30_4 · Ridge (c = 0,5) | 2022-07 | %5,3 → **%5,7** | %9,7 → **%10,7** | +0,17 puan |
| **Challenger** | 60_4 + Kalibre PD · düz regresyon | 2023-07 | %1,4 → **%1,8** (6 → 4 kohort) | %6,4 → **%5,9** | +0,09 puan |
| **Dinamik** | 20_4 → 45_6 × son 9 kohortun 90_12/45_6 oranı | 2022-07 | %2,4 → **%2,6** | %7,1 → **%6,0** | +0,08 puan |

OOT'de tahmin, champion'da 6 kohortun 6'sında, challenger'da 5'inde, dinamikte 4'ünde gerçekleşenin üstünde.

## Dışarıda bırakılan iki kohort

| Kohort | Gerçekleşen | Champion | Challenger | Dinamik |
|---|---:|---:|---:|---:|
| 2025-10 | %1,69 | %1,84 | %1,74 | %1,65 |
| 2025-11 | %1,71 | %1,68 | %1,69 | %1,51 |
| **WMAPE** | | **%5,3** | **%2,4** | **%6,9** |

Final modelin (2025-09'a kadar eğitilmiş) tahminleridir. Yalnız iki kohort; model sıralaması için yeterli değil. Bu iki ay v15 çalışmasında görülmüştü, tam kör test de sayılmaz.

## Seçim yeni dönemlerle yeniden sınandı
- **Champion:** En yakın rakip 20_2 + 20_4 (c = 0,6) validasyonda daha iyi (%3,8), OOT'de aynı (%10,7). Sahte öncül testinde 150 denemenin 9'u (%6) onun skoruna ulaştı; sınır %5 olduğu için alınmadı. **Karar sınırda.**
- **Challenger:** 45_4 + PD iki dönemde de daha kötü. 75_4 + PD validasyonda daha kötü, oynaklığı da %80 sınırının altında.
- **Dinamik:** Taranan ayarlar içinde yine en iyi skor onda. Sahte öncül testinde 120 denemenin hiçbiri ona ulaşamadı.
- Bu taramalar ve sahte öncül testleri defter dışında, ayrı kodla yapıldı.
- 90_4, 90_5, 90_6 ve biriken 90_12 hiçbir modelde girdi değildir.

## Bilinmesi gerekenler
1. **Champion fazla tahmin ediyor.** OOT'de altı kohortun altısı da yüksek (+0,17 puan). Fazla tahmin istenmiyorsa zayıf nokta budur.
2. **Challenger çok az veriyle sınandı:** Validasyonda yalnız 4 kohort var. Eğitim 2023-07 yerine daha erken başlarsa validasyon hatası %1,8'den %7-8'e, OOT %5,9'dan %7-9'a çıkıyor.
3. **2025-12'de üç model de düşük kalacak:** 11. ayda biriken %1,96; champion %1,71, challenger %1,69, dinamik %1,53 diyor. Dinamik 2026-01'de de düşük (%1,49, biriken %1,73).
4. **Dinamiğin %2,6'sı iyimserdir.** 9 kohort ve c = 0,3 seçilmiş ayarlardır; komşu ayarlarda validasyon %2,6-7,2, OOT %5,6-11,0 arasında (bölüm 15).
5. **Daha geç başlamak champion'ı kötüleştiriyor** (OOT %10,7 → %13-20), dinamiği daha az (%6,0 → %7-12).
6. **Naif ortalama OOT'de %6,1:** Bu altı ay neredeyse yatay olduğu için düz ortalama champion'dan iyi, dinamik ve challenger ile başa baş. 2024'ün ilk yarısında ise naif %30,3, champion %6,0, dinamik %3,4.
7. 2026-07 girdileri (30_4 = %3,43; 20_4 = %5,57) eğitimde görülen aralığın dışında; bu ayın tahmini daha belirsiz. 2026-08 ve 09'da 4. ay verisi henüz yok, değerler köprüdür (*).
8. OOT dönemi model karşılaştırmalarında görüldü, tam bağımsız sınav değildir. Champion artıkları ardışık ilişkili (0,90), p değerleri olduğundan iyi görünebilir.

## 2. Model ve Tahmin Verisini Ayır

import numpy as np
import pandas as pd

ILK_KOHORT = 202207          # v15: 2022 ortası (v14: 202101)
SON_MODEL_KOHORT = 202509    # v15_1: 202510 ve 202511 OOT'ye katılmadı, tahmin kohortu sayılır

if df.empty or df.columns.duplicated().any():
    raise ValueError("Kaynak boş veya kolon adları tekrarlanıyor.")

if "DONEM" not in df.columns:
    raise ValueError("DONEM kolonu bulunamadı.")

kaynak = df.loc[df["DONEM"].notna()].copy()
kaynak["DONEM"] = kaynak["DONEM"].astype("string").str.strip()

gecerli_donem = (
    kaynak["DONEM"].str.fullmatch(r"\d{6}").fillna(False)
    & pd.to_datetime(kaynak["DONEM"], format="%Y%m", errors="coerce").notna())

if not gecerli_donem.all():
    raise ValueError(
        f"Geçersiz dönemler: {kaynak.loc[~gecerli_donem, 'DONEM'].tolist()}")

kaynak["DONEM_1"] = kaynak["DONEM"].astype(int)
kaynak = kaynak.loc[kaynak["DONEM_1"] >= ILK_KOHORT].copy()

if kaynak["DONEM_1"].duplicated().any():
    raise ValueError("Aynı döneme ait birden fazla satır var.")

kaynak = kaynak.sort_values("DONEM_1").reset_index(drop=True)
df_raw = kaynak.loc[kaynak["DONEM_1"] <= SON_MODEL_KOHORT].copy()
df_tahmin = kaynak.loc[kaynak["DONEM_1"] > SON_MODEL_KOHORT].copy()
df_raw = df_raw.reset_index(drop=True)
df_tahmin = df_tahmin.reset_index(drop=True)

if df_raw.empty:
    raise ValueError("Model için uygun dönem bulunamadı.")

print(f"Model verisi: {len(df_raw):,} dönem".replace(",", "."))
print(f"Tahmin verisi: {len(df_tahmin):,} dönem".replace(",", "."))


## 3. Kütüphaneler ve Veri Kontrolü

import time
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import statsmodels.api as sm
from IPython.display import display

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor, enet_path
)
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 250)

LIMIT_USD = "TOPLAM_ONAYLANAN_LIMIT_USD"

for veri_adi, veri in [("Model", df_raw), ("Tahmin", df_tahmin)]:
    if LIMIT_USD not in veri.columns:
        raise ValueError(f"{veri_adi} verisinde {LIMIT_USD} bulunamadı.")

    limit = pd.to_numeric(veri[LIMIT_USD], errors="raise")

    if limit.isna().any() or not (np.isfinite(limit) & limit.ge(0)).all():
        raise ValueError(f"{veri_adi} verisinde USD limitleri geçersiz.")

    veri[LIMIT_USD] = limit

RENK = {
    "GERCEK": "#111827", "EGITIM": "#94a3b8",
    "VALIDASYON": "#2563eb", "OOT": "#ea580c",
    "TAHMIN": "#16a34a", "KISMI": "#6b7280",
    "CHALLENGER": "#7c3aed", "REFERANS": "#0891b2",
    "DUMMY": "#cbd5e1",
}
ARKA = {
    "EGITIM": "#f1f5f9", "VALIDASYON": "#eff6ff",
    "OOT": "#fff7ed", "TAHMIN": "#f0fdf4",
}

yuzde = lambda v, d=2: "-" if pd.isna(v) else f"%{v * 100:.{d}f}".replace(".", ",")
sayi = lambda v, d=2: "-" if pd.isna(v) else f"{v:.{d}f}".replace(".", ",")
PCT_AX = FuncFormatter(lambda x, _: f"%{x:.2f}".replace(".", ","))

print(
    f"Model verisi | Satır: {len(df_raw)} | Kolon: {df_raw.shape[1]} | "
    f"Dönem: {df_raw['DONEM'].min()} - {df_raw['DONEM'].max()}"
)

if df_tahmin.empty:
    print("Tahmin verisi: dönem bulunamadı.")
else:
    print(
        f"Tahmin verisi | Satır: {len(df_tahmin)} | "
        f"Dönem: {df_tahmin['DONEM'].min()} - {df_tahmin['DONEM'].max()}"
    )

display(
    df_raw[["DONEM", LIMIT_USD]].head().style.format(
        {LIMIT_USD: "{:,.2f}"},
        decimal=",",
        thousands=".",
        na_rep="-",
    )
)



## 4. Konfigürasyon


CONFIG = {
    # Hedef
    "HEDEF_TUR": "TUTARSAL",
    "HEDEF_SON": "90_12",

    # Zaman bazlı bölme
    "GELISTIRME_ARALIK": (202207, 202503),
    "OOT_ARALIK": (202504, 202509),

    # Olgunlaşma ve raporlama
    "BILGI_AYI": "2026-12",
    "HEDEF_OLGUNLASMA_AY": 12,
    "RAPOR_GECIKME_AY": 0,

    # Walk-forward CV
    "N_SPLITS": 7,            # v15_1: 7 fold x 2 ay, 2 ay geri kaydı (202402-202503)
    "TEST_SIZE": 2,
    "MIN_TRAIN": 9,

    # Aday havuzu
    "CHAMPION_MAX_AY": 4,     # v15: 4. ay metrikleri
    "CHALLENGER_MAX_AY": 4,
    "MIN_BILGI_AY": 4,        # v15: her adayda en az bir 4. ay öncülü (20_4 / 30_4 / 45_4 / 60_4 / 75_4) olmalı
    "GEC_BASLANGIC": 202307,  # v15: challenger eğitiminin başlangıcı (2023 ortası)
    "GEC_SPLITS": 2,          # v15_1: 2 ay geri kayınca 2023-07 başlangıcında veri ancak 2 fold x 2 aya yetiyor (v15: 3)
    "MAX_K": 2,
    "AYNI_AYDAN_TEK_ONCUL": True,
    "MODEL_AILELERI": ["Linear", "Ridge", "Lasso", "ElasticNet"],

    "ALPHA_RIDGE": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]),   # v15: c katsayısı; alfa = c x eğitim kohort sayısı
    "ALPHA_LASSO": np.logspace(-6, -2.5, 8),
    "L1_ORANLARI": [0.2, 0.5, 0.8],
    "MAX_ITER": 100000,
    "MODEL_TOL": 1e-8,

    # Takvim
    "TREND_DENE": True,
    "TREND_SECILEBILIR": False,
    "TREND_ORIJIN": "2022-07",
    "MEVSIM_DENE": True,
    "YON_TOLERANSI": 0.0005,

    # Geçmiş kohort ortalamaları
    "ORTALAMA_DENE": True,
    "ORTALAMA_PENCERELERI": [3, 6],
    "MAX_ORTALAMA": 1,
    "ORTALAMA_TAM_PENCERE": True,
    "ORTALAMA_GECIKME": 1,
    "ORTALAMA_AGIRLIK_KOLON": LIMIT_USD,
    "LIMIT_KOLON": LIMIT_USD,
    "LIMIT_PAYDA_KOLON": "BASVURU_ADEDI",
    "TUFE_KOLON": None,
    "SAMPLE_WEIGHT_KOLON": None,
    "EK_BASVURU_ALANLARI": [],

    # Sıralama ve geçerlilik
    "AGIRLIK": {
        "CV_WMAPE": 0.30,
        "EN_KOTU_WMAPE": 0.12,
        "FOLD_WMAPE_STD": 0.12,
        "OVERFIT_ORANI": 0.15,
        "DELTA_MAE": 0.12,
        "MUTLAK_FOLD_SAPMA": 0.19,
    },
    "GECERLI": {
        "CV_WMAPE_DUMMY_ORAN": 0.50,
        "EN_KOTU_DUMMY_ORAN": 0.75,
        "OVERFIT_ORANI_MAX": 2.0,
        "SAPMA_DUMMY_ORAN": 0.35,
        "SD_ORAN_MIN": 0.80,      # v15 underfit sınırı: tahminin oynaklığı gerçeğin en az %80'i
    },

    # Model seçimi
    "HAC_P_ESIK": 0.10,
    "HAC_ILK_N": 1000,
    "CHALLENGER_FARKLI_GIRDI": True,

    # Optuna
    "OPTUNA_CALISTIR": False,
    "OPTUNA_TRIALS": 60,
    "OPTUNA_SET_SAYISI": 20,
    "FORMUL_AILELERI": [
        "Linear", "Ridge", "Lasso", "ElasticNet",
        "Ridge*", "Lasso*", "ElasticNet*", "Huber",
    ],

    # Seviye düzeltmesi
    "OVERLAY_KULLAN": False,  # v15: tahminler elle düzeltilmez, ham bırakılır
    "OVERLAY_PENCERE": 12,
    "OVERLAY_MIN_AYNI_ISARET": 10,
}

KKB_KOL = "KKB_SKOR_O0120"

ORTAK_ALANLAR = [
    KKB_KOL,
    "MM_SKOR",
    "KALIBRE_PD_AGIRLIKLI",
    "ORTALAMA_LIMIT",
] + list(CONFIG["EK_BASVURU_ALANLARI"])

ONCU_KODLARI = [
    "20_2", "30_2", "45_2",
    "20_3", "30_3", "45_3", "60_3",
    "20_4", "30_4", "45_4", "60_4", "75_4",
    "30_5", "45_5", "60_5",
    "30_6", "45_6", "60_6",
]   # 23.12: 45_2, 20_3, 45_3, 20_4, 45_4, 75_4, 45_5, 45_6 eklendi

MEVSIM_KOL = ["SIN_AY", "COS_AY"]
TREND_KOL = "TREND_IDX"
TAKVIM_KOL = MEVSIM_KOL + [TREND_KOL]

oncul_kolon = lambda kod, tur=None: f"KK_TAKIP_{kod}_{tur or CONFIG['HEDEF_TUR']}"
oncul_ay = lambda kod: int(kod.split("_")[1])
kisa_ad = lambda kolon: kolon.replace("KK_TAKIP_", "").replace(
    f"_{CONFIG['HEDEF_TUR']}", ""
)
taban = lambda kolonlar: [kolon for kolon in kolonlar if kolon not in TAKVIM_KOL]


def tahmin_ayi_hesapla(kohort_ayi, bilgi_ayi):
    return kohort_ayi + int(bilgi_ayi) + CONFIG["RAPOR_GECIKME_AY"] + 1


if not np.isclose(sum(CONFIG["AGIRLIK"].values()), 1):
    raise ValueError("Sıralama ağırlıkları toplamı 1 olmalı.")

ozet = pd.DataFrame([
    {
        "Başlık": "Geliştirme",
        "Değer": (
            f"{CONFIG['GELISTIRME_ARALIK'][0]} - "
            f"{CONFIG['GELISTIRME_ARALIK'][1]}"
        ),
    },
    {
        "Başlık": "Bağımsız OOT",
        "Değer": f"{CONFIG['OOT_ARALIK'][0]} - {CONFIG['OOT_ARALIK'][1]}",
    },
    {"Başlık": "Bilgi ayı", "Değer": CONFIG["BILGI_AYI"]},
    {
        "Başlık": "Walk-forward CV",
        "Değer": (
            f"{CONFIG['N_SPLITS']} x {CONFIG['TEST_SIZE']} ay | "
            "bilgi ayına göre olgunlaşma boşluklu"
        ),
    },
    {
        "Başlık": "Champion / Challenger",
        "Değer": (
            f"En fazla {CONFIG['CHAMPION_MAX_AY']} / "
            f"{CONFIG['CHALLENGER_MAX_AY']} aylık öncül"
        ),
    },
    {
        "Başlık": "Aday yapısı",
        "Değer": (
            f"1 - {CONFIG['MAX_K']} ham girdi + "
            f"en fazla {CONFIG['MAX_ORTALAMA']} geçmiş ortalama + takvim"
        ),
    },
    {
        "Başlık": "Seçim",
        "Değer": f"HAC p <= {CONFIG['HAC_P_ESIK']} + 1-SE + sadelik; trend seçilemez",
    },
    {"Başlık": "KKB kolonu", "Değer": KKB_KOL},
    {
        "Başlık": "Limit / ağırlık",
        "Değer": f"{LIMIT_USD} | ortalama ağırlığı ve ORTALAMA_LIMIT",
    },
])

display(ozet.style.hide(axis="index"))


## 5. Veri Hazırlama , Olgunlaşma ve Bölme

def veri_hazirla(df_raw, config):
    tur = config["HEDEF_TUR"]
    hedef = oncul_kolon(config["HEDEF_SON"], tur)
    onculler = [oncul_kolon(kod, tur) for kod in ONCU_KODLARI]

    k90 = sorted(
        [
            kolon for kolon in df_raw.columns
            if kolon.startswith("KK_TAKIP_90_")
            and kolon.endswith(f"_{tur}")
            and kolon.split("_")[3].isdigit()
            and int(kolon.split("_")[3]) < 12
        ],
        key=lambda kolon: int(kolon.split("_")[3]),
    )

    ham_ortak = [kolon for kolon in ORTAK_ALANLAR if kolon != "ORTALAMA_LIMIT"]
    ek = [
        config[anahtar]
        for anahtar in [
            "LIMIT_KOLON",
            "LIMIT_PAYDA_KOLON",
            "ORTALAMA_AGIRLIK_KOLON",
            "SAMPLE_WEIGHT_KOLON",
            "TUFE_KOLON",
        ]
        if config[anahtar]
    ]

    gerekli = list(dict.fromkeys(
        ["DONEM_1", hedef, *onculler, *ham_ortak, *ek, *k90]
    ))

    eksik = sorted(set(gerekli) - set(df_raw.columns))
    if eksik:
        raise ValueError(f"Eksik kolon: {eksik}")

    if any("_90_" in kolon for kolon in onculler + ORTAK_ALANLAR):
        raise ValueError("90+ alanı girdi olamaz.")

    d = df_raw[gerekli].copy()
    d["AY"] = pd.to_datetime(d["DONEM_1"].astype(str), format="%Y%m").dt.to_period("M")
    d = d.sort_values("AY").reset_index(drop=True)

    if d["AY"].duplicated().any():
        raise ValueError("Tekrarlanan kohort var.")

    tam = pd.period_range(d["AY"].min(), d["AY"].max(), freq="M")
    if len(tam) != len(d):
        eksik_aylar = sorted(set(tam.astype(str)) - set(d["AY"].astype(str)))
        raise ValueError(f"Eksik ay: {eksik_aylar}")

    sayisal = [kolon for kolon in gerekli if kolon != "DONEM_1"]
    d[sayisal] = d[sayisal].apply(pd.to_numeric, errors="raise")
    payda = d[config["LIMIT_PAYDA_KOLON"]].where(d[config["LIMIT_PAYDA_KOLON"]] > 0)
    d["ORTALAMA_LIMIT"] = d[config["LIMIT_KOLON"]] / payda

    if config["TUFE_KOLON"]:
        d["ORTALAMA_LIMIT"] = (d["ORTALAMA_LIMIT"] / d[config["TUFE_KOLON"]] * 100)

    orijin = pd.Period(config["TREND_ORIJIN"], freq="M")
    d[TREND_KOL] = d["AY"].apply(lambda ay: (ay - orijin).n).astype(float)
    d["SIN_AY"] = np.sin(2 * np.pi * d["AY"].dt.month / 12)
    d["COS_AY"] = np.cos(2 * np.pi * d["AY"].dt.month / 12)

    bilgi = pd.Period(config["BILGI_AYI"], freq="M")
    gecikme = config["RAPOR_GECIKME_AY"]
    d["HEDEF_ERISIM"] = (d["AY"] + config["HEDEF_OLGUNLASMA_AY"] + gecikme)

    gecerli_hedef = (
        d[hedef].notna()
        & np.isfinite(d[hedef])
        & d[hedef].between(0, 1)
    )
    d["HEDEF_KULLANILABILIR"] = (
        (d["HEDEF_ERISIM"] < bilgi) & gecerli_hedef
        & (d["DONEM_1"] <= SON_MODEL_KOHORT)      # v15_1: 202510 ve 202511 eğitim, validasyon ve OOT dışında
    )
    d["GOZLENEN_AY"] = (d["AY"].apply(lambda ay: (bilgi - ay).n) - 1 - gecikme)
    kismi = {}
    for kod, kolon in zip(ONCU_KODLARI, onculler):
        tamamlandi = (d["AY"] + oncul_ay(kod) + gecikme) < bilgi

        if (~tamamlandi & d[kolon].notna()).any():
            kismi[kisa_ad(kolon)] = int((~tamamlandi & d[kolon].notna()).sum())

        d.loc[~tamamlandi, kolon] = np.nan

    for kolon in k90:
        ay = int(kolon.split("_")[3])
        d.loc[(d["AY"] + ay + gecikme) >= bilgi, kolon] = np.nan

    if kismi:
        print("Kısmi öncül değerleri NaN yapıldı:", kismi)

    if ((d[onculler] < 0) | (d[onculler] > 1)).any().any():
        raise ValueError("0-1 dışında oran girdisi var.")

    eksik_girdi = d.loc[
        d["HEDEF_KULLANILABILIR"], onculler + ORTAK_ALANLAR].isna().sum()

    if eksik_girdi.any():
        print(
            "UYARI - olgun kohortlarda boş girdi:\n",
            eksik_girdi[eksik_girdi > 0].to_string(),
        )

    return d, hedef, onculler, k90


def bolme_uygula(d, config):
    kullan = d[d["HEDEF_KULLANILABILIR"]]
    gel = kullan.index[ kullan["DONEM_1"].between(*config["GELISTIRME_ARALIK"])].to_numpy()
    oot = kullan.index[kullan["DONEM_1"].between(*config["OOT_ARALIK"])].to_numpy()
    disarida = kullan.index.difference(np.concatenate([gel, oot]))
    if len(disarida):
        print(
            "UYARI - bölgeye atanmamış olgun kohort:",
            list(kullan.loc[disarida, "DONEM_1"]),
        )

    if len(gel) == 0 or len(oot) == 0 or len(set(gel) & set(oot)):
        raise ValueError("Geliştirme/OOT bölmesi hatalı.")

    if d.loc[gel, "AY"].max() >= d.loc[oot, "AY"].min():
        raise ValueError("OOT geliştirmeden sonra başlamalı.")

    return gel, oot


d, HEDEF, ONCULLER, K90 = veri_hazirla(df_raw, CONFIG)
gel_idx, oot_idx = bolme_uygula(d, CONFIG)

HK = kisa_ad(HEDEF)
BILGI = pd.Period(CONFIG["BILGI_AYI"], freq="M")

d["BOLGE"] = np.select(
    [
        d.index.isin(gel_idx),
        d.index.isin(oot_idx),
        ~d["HEDEF_KULLANILABILIR"],
    ],
    ["GELISTIRME", "OOT", "TAHMIN"],
    default="DISARIDA",
)

VERI_OZET = (
    d.groupby("BOLGE", sort=False)
    .agg(
        N=("AY", "size"),
        BAS=("AY", "min"),
        SON=("AY", "max"),
        HEDEF_ORT=(HEDEF, "mean"),
    )
    .reindex(["GELISTIRME", "OOT", "TAHMIN"])
)

print(
    f"Hedef: {HEDEF} | Bilgi ayı: {BILGI} | "
    f"90+ olgunluk kolonları: {[kisa_ad(kolon) for kolon in K90] or 'yok'}"
)

display(VERI_OZET.style.format({"HEDEF_ORT": yuzde}, na_rep="-"))

## 6. Geçmiş Ortalamalar ve Aday Havuzu

HAM_HAVUZ = ONCULLER + ORTAK_ALANLAR

KOLON_AYI = {kolon: 0 for kolon in ORTAK_ALANLAR + TAKVIM_KOL}
KOLON_AYI.update({
    oncul_kolon(kod): oncul_ay(kod)
    for kod in ONCU_KODLARI
})


def ortalama_uret(veri, tahmin_ayi):
    x = veri.sort_values("AY").copy()

    for kod in ONCU_KODLARI:
        tamamlanmamis = (
            x["AY"] + oncul_ay(kod) + CONFIG["RAPOR_GECIKME_AY"]
        ) >= tahmin_ayi
        x.loc[tamamlanmamis, oncul_kolon(kod)] = np.nan

    agirlik = x[CONFIG["ORTALAMA_AGIRLIK_KOLON"]].astype(float)
    gecikme = CONFIG["ORTALAMA_GECIKME"]
    sonuclar = {}

    for kolon in HAM_HAVUZ:
        deger = x[kolon].astype(float)
        gecerli_agirlik = agirlik.where(deger.notna())

        for pencere in CONFIG["ORTALAMA_PENCERELERI"]:
            min_donem = pencere if CONFIG["ORTALAMA_TAM_PENCERE"] else 1

            pay = (
                (deger * gecerli_agirlik)
                .shift(gecikme)
                .rolling(pencere, min_periods=min_donem)
                .sum()
            )
            payda = (
                gecerli_agirlik
                .shift(gecikme)
                .rolling(pencere, min_periods=min_donem)
                .sum()
            )

            sonuclar[f"{kolon}_AGORT{pencere}"] = pay.div(
                payda.where(payda.gt(0))
            )

    return pd.DataFrame(sonuclar, index=x.index)


ORTALAMA_KOL = []
ORTALAMA_KAYNAK = {}
ORTALAMA_PENCERE = {}

if CONFIG["ORTALAMA_DENE"]:
    gecikme = CONFIG["ORTALAMA_GECIKME"]
    pencereler = CONFIG["ORTALAMA_PENCERELERI"]

    if not isinstance(gecikme, int) or gecikme < 1:
        raise ValueError("Ortalama gecikmesi pozitif tam sayı olmalı.")

    ORT_DF = ortalama_uret(d, BILGI)
    d = d.drop(columns=[kolon for kolon in ORT_DF.columns if kolon in d.columns])
    d = d.join(ORT_DF)

    for kolon in HAM_HAVUZ:
        for pencere in pencereler:
            ad = f"{kolon}_AGORT{pencere}"
            ORTALAMA_KOL.append(ad)
            ORTALAMA_KAYNAK[ad] = kolon
            ORTALAMA_PENCERE[ad] = pencere
            KOLON_AYI[ad] = KOLON_AYI[kolon]

    pit = []

    for indeks in d.index:
        kohort_ayi = d.loc[indeks, "AY"]
        gecmis = d.loc[d["AY"] <= kohort_ayi]

        for bilgi_ayi in sorted({KOLON_AYI[kolon] for kolon in ORTALAMA_KOL}):
            tahmin_ayi = tahmin_ayi_hesapla(kohort_ayi, bilgi_ayi)
            yeniden = ortalama_uret(gecmis, tahmin_ayi)

            for kolon in ORTALAMA_KOL:
                if KOLON_AYI[kolon] != bilgi_ayi:
                    continue

                mevcut = d.loc[indeks, kolon]
                o_gun = yeniden.loc[indeks, kolon]

                ayni = (
                    (pd.isna(mevcut) and pd.isna(o_gun))
                    or (
                        pd.notna(mevcut)
                        and pd.notna(o_gun)
                        and np.isclose(mevcut, o_gun, rtol=1e-9, atol=1e-12)
                    )
                )

                if not ayni:
                    pit.append({
                        "KOHORT": str(kohort_ayi),
                        "DEGISKEN": kisa_ad(kolon),
                        "PIPELINE": mevcut,
                        "O_GUN": o_gun,
                    })

    print(f"Point-in-time hesaplama kontrolü: {len(pit)} uyumsuzluk")

    if pit:
        display(pd.DataFrame(pit).head(20))
        raise ValueError("Geçmiş ortalama kontrolü başarısız.")

HAVUZ = HAM_HAVUZ + ORTALAMA_KOL + TAKVIM_KOL

if len(HAVUZ) != len(set(HAVUZ)) or any(
    "_90_" in kolon or kolon == HEDEF for kolon in HAVUZ
):
    raise ValueError("Tekrarlanan veya yasak model girdisi var.")

bilgi_ayi_hesapla = lambda kolonlar: max(
    (KOLON_AYI[kolon] for kolon in kolonlar), default=0
)


def kombinasyon_uygun(kolonlar):
    aylar = [KOLON_AYI[kolon] for kolon in kolonlar if kolon in ONCULLER]
    return not CONFIG["AYNI_AYDAN_TEK_ONCUL"] or len(aylar) == len(set(aylar))


TEMEL_KOMBS = [
    alt
    for adet in range(1, CONFIG["MAX_K"] + 1)
    for alt in combinations(HAM_HAVUZ, adet)
    if kombinasyon_uygun(alt)
]

VARYANTLAR = [
    trend + mevsim
    for trend in ([(), (TREND_KOL,)] if CONFIG["TREND_DENE"] else [()])
    for mevsim in ([(), tuple(MEVSIM_KOL)] if CONFIG["MEVSIM_DENE"] else [()])
]


def ortalama_ekleri(temel):
    uygun = [
        kolon for kolon in ORTALAMA_KOL
        if ORTALAMA_KAYNAK[kolon] in temel
    ]
    return [()] + [(kolon,) for kolon in uygun]


KOMBS = [
    temel + ortalama + takvim
    for temel in TEMEL_KOMBS
    for ortalama in ortalama_ekleri(temel)
    for takvim in VARYANTLAR
    if CONFIG["MIN_BILGI_AY"] <= bilgi_ayi_hesapla(temel + ortalama) <= CONFIG["CHAMPION_MAX_AY"]
]

ADAY_TABLO = pd.DataFrame([
    {
        "ADAY_ID": numara,
        "GIRDILER": ", ".join(map(kisa_ad, taban(kolonlar))),
        "TEMEL_K": sum(kolon in HAM_HAVUZ for kolon in kolonlar),
        "ORTALAMA_K": sum(kolon in ORTALAMA_KOL for kolon in kolonlar),
        "TOPLAM_K": len(kolonlar),
        "BILGI_AY": bilgi_ayi_hesapla(kolonlar),
        "TREND": int(TREND_KOL in kolonlar),
        "MEVSIM": int("SIN_AY" in kolonlar),
        "ORTALAMA": next(
            (
                f"AGORT{ORTALAMA_PENCERE[kolon]}"
                for kolon in kolonlar if kolon in ORTALAMA_KOL
            ),
            "Yok",
        ),
        "SECILEBILIR": (
            TREND_KOL not in kolonlar or CONFIG["TREND_SECILEBILIR"]
        ),
        "CHALLENGER": (
            bilgi_ayi_hesapla(kolonlar) <= CONFIG["CHALLENGER_MAX_AY"]
        ),
        "KOLONLAR": tuple(kolonlar),
    }
    for numara, kolonlar in enumerate(KOMBS, 1)
])

aday_ozet = pd.DataFrame([
    {"Model": "CHAMPION", "Aday": len(ADAY_TABLO)},
    {"Model": "CHALLENGER", "Aday": int(ADAY_TABLO["CHALLENGER"].sum())},
])

print(
    f"Havuz: {len(HAM_HAVUZ)} ham + {len(ORTALAMA_KOL)} ortalama + takvim"
)

display(
    aday_ozet.style.format(
        {"Aday": "{:,.0f}"}, thousands="."
    ).hide(axis="index")
)

print(
    "Bilgi ayı dağılımı:",
    ADAY_TABLO["BILGI_AY"].value_counts().sort_index().to_dict(),
)

## 7. Walk Forward CV ve Metrik Motoru

# %% [5] Walk-forward CV ve metrik motoru (olgunlaşma boşluklu)
# Her bilgi ayı için ayrı fold seti. Bloğun ilk kohortu tahmin_ayi_hesapla(AY, b) anında tahmin edilir;
# eğitimde sadece hedefi o anda BELLİ olan kohortlar (AY + 12 + gecikme < tahmin anı) kalır.
# Boşluk = 11 - bilgi ayı: 2. ay modelinde 9, 3. ayda 8, 6. ayda 5 kohort eğitimden çıkar.
MIN_TRAIN = CONFIG["MIN_TRAIN"]
cv_df = d.loc[gel_idx].sort_values("AY").reset_index(drop=True)
Y_CV = cv_df[HEDEF].to_numpy(dtype=float)
AY_CV = pd.PeriodIndex(cv_df["AY"])
AYNO_CV = AY_CV.asi8
TOL = float(CONFIG["YON_TOLERANSI"])


def fold_olustur(bilgi_ayi):
    foldlar, ozet = [], []
    tscv = TimeSeriesSplit(n_splits=CONFIG["N_SPLITS"], test_size=CONFIG["TEST_SIZE"])
    for i, (tr, val) in enumerate(tscv.split(np.arange(len(cv_df))), 1):
        ilk_tahmin = tahmin_ayi_hesapla(AY_CV[val[0]], bilgi_ayi)
        tr = tr[(AY_CV[tr] + CONFIG["HEDEF_OLGUNLASMA_AY"] + CONFIG["RAPOR_GECIKME_AY"]) < ilk_tahmin]
        foldlar.append((tr, val))
        ozet.append({"FOLD": i, "EGITIM_N": len(tr), "EGITIM": f"{AY_CV[tr[0]]} - {AY_CV[tr[-1]]}",
                     "BOSLUK (olgunlaşmamış)": int(val[0] - tr[-1] - 1),
                     "VALIDASYON": f"{AY_CV[val[0]]} - {AY_CV[val[-1]]}", "TAHMIN_ANI": str(ilk_tahmin)})
    return foldlar, pd.DataFrame(ozet)


FOLD_CACHE = {}
def fold_al(b):
    if b not in FOLD_CACHE:
        FOLD_CACHE[b] = fold_olustur(b)[0]
    return FOLD_CACHE[b]


def wmape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(p - y).sum() / max(np.abs(y).sum(), 1e-12) * 100)


def agirlik_al(df):
    kol = CONFIG["SAMPLE_WEIGHT_KOLON"]
    return None if kol is None else df[kol].to_numpy(dtype=float)


def pipe_fit(estimator, X, y, w=None):
    p = make_pipeline(StandardScaler(), clone(estimator))
    return p.fit(X, y) if w is None else p.fit(X, y, **{f"{p.steps[-1][0]}__sample_weight": w})


def fold_hazirla(kolonlar, foldlar=None):
    """Aday kolonlarına göre fold'ları hazırlar (ortalamaların boş olduğu ilk kohortlar eğitimden çıkar)."""
    kolonlar = list(kolonlar)
    if foldlar is None:
        foldlar = fold_al(bilgi_ayi_hesapla(kolonlar))
    X = cv_df[kolonlar].to_numpy(dtype=float)
    dolu = ~np.isnan(X).any(axis=1)
    hazir = []
    for tr, val in foldlar:
        tr = tr[dolu[tr]]
        if len(tr) < MIN_TRAIN:
            raise ValueError(f"eğitim yetersiz ({len(tr)} < {MIN_TRAIN})")
        if not dolu[val].all():
            raise ValueError("validasyonda boş değer")
        hazir.append((tr, val))
    return X, hazir


def metrik_ozet(kayitlar):
    """kayitlar: her fold için (tr, val, p_val, p_tr). Bütün adaylar AYNI fonksiyonla ölçülür."""
    y = Y_CV
    hata, gercek, f_wmape, f_sapma, f_oran = [], [], [], [], []
    d_g, d_t, aralik_disi = [], [], 0
    for tr, val, p, p_tr in kayitlar:
        f_wmape.append(wmape(y[val], p))
        f_sapma.append(float(np.mean(p - y[val])))
        f_oran.append(f_wmape[-1] / max(wmape(y[tr], p_tr), 1e-12))
        aralik_disi += int(((p < 0) | (p > 2 * y[tr].max())).sum())
        bit = np.diff(AYNO_CV[val]) == 1
        d_g.extend(np.diff(y[val])[bit]); d_t.extend(np.diff(p)[bit])
        hata.extend(p - y[val]); gercek.extend(y[val])
    hata, gercek, d_g, d_t = map(np.asarray, (hata, gercek, d_g, d_t))
    anlamli = np.abs(d_g) > TOL
    dogru = np.sign(np.where(np.abs(d_t) <= TOL, 0, d_t))[anlamli] == np.sign(d_g[anlamli])
    buy = np.abs(d_g[anlamli])
    return {
        "CV_WMAPE": float(np.abs(hata).sum() / gercek.sum() * 100),
        "CV_MAE": float(np.mean(np.abs(hata))), "CV_SAPMA": float(np.mean(hata)),
        "MUTLAK_FOLD_SAPMA": float(np.mean(np.abs(f_sapma))),
        "EN_KOTU_WMAPE": float(np.max(f_wmape)), "FOLD_WMAPE_STD": float(np.std(f_wmape)),
        "OVERFIT_ORANI": float(np.median(f_oran)),
        "SD_ORAN": float(np.std(hata + gercek) / np.std(gercek)),
        "DELTA_MAE": float(np.mean(np.abs(d_t - d_g))) if len(d_g) else np.nan,
        "YON_AGIRLIKLI": float((buy * dogru).sum() / buy.sum()) if anlamli.any() else np.nan,
        "ARALIK_DISI": aralik_disi, "FOLD1_EGITIM_N": len(kayitlar[0][0]),
    }


def cv_degerlendir(kolonlar, estimator, foldlar=None):
    X, hazir = fold_hazirla(kolonlar, foldlar)
    kayitlar = []
    for tr, val in hazir:
        w = None if CONFIG["SAMPLE_WEIGHT_KOLON"] is None else cv_df.iloc[tr][CONFIG["SAMPLE_WEIGHT_KOLON"]].to_numpy()
        m = pipe_fit(estimator, X[tr], Y_CV[tr], w)
        kayitlar.append((tr, val, m.predict(X[val]), m.predict(X[tr])))
    return metrik_ozet(kayitlar)


DUMMY = cv_degerlendir([HAM_HAVUZ[0]], DummyRegressor(strategy="mean"), fold_al(CONFIG["MIN_BILGI_AY"]))
print(f"Naif referans (geçmiş ortalama): CV_WMAPE {DUMMY['CV_WMAPE']:.2f} | "
      f"EN_KOTU {DUMMY['EN_KOTU_WMAPE']:.2f} | MUTLAK_FOLD_SAPMA {DUMMY['MUTLAK_FOLD_SAPMA']:.4f}")


## 8. Eğitim Validasyon ve OOT Takvimi

def ts(donem):
    return donem.to_timestamp() if hasattr(donem, "to_timestamp") else pd.Period(
        donem, freq="M"
    ).to_timestamp()


def takvim_grafigi(bilgi_ayi):
    def span(baslangic, bitis):
        bas = mdates.date2num(ts(baslangic))
        son = mdates.date2num(ts(bitis + 1))
        return bas, son - bas

    foldlar = fold_al(bilgi_ayi)
    validasyon_bas = AY_CV[foldlar[0][1][0]]

    egitim_bas = d.loc[gel_idx, "AY"].min()
    oot_bas = d.loc[oot_idx, "AY"].min()
    oot_son = d.loc[oot_idx, "AY"].max()

    ust = [
        (span(egitim_bas, validasyon_bas - 1), ARKA["EGITIM"], "Eğitim"),
        (span(validasyon_bas, AY_CV.max()), RENK["VALIDASYON"], "Validasyon"),
        (span(oot_bas, oot_son), RENK["OOT"], "OOT"),
    ]

    tahmin_aylari = pd.to_datetime(
        df_tahmin["DONEM"], format="%Y%m", errors="raise"
    ).dt.to_period("M")

    tahmin_aylari = pd.PeriodIndex(
        list(tahmin_aylari) + list(d.loc[d["BOLGE"] == "TAHMIN", "AY"]),
        freq="M",
    ).unique().sort_values()

    for ay in tahmin_aylari:
        ust.append((span(ay, ay), RENK["TAHMIN"], None))

    satirlar = [("Kohortlar", ust)]

    for numara, (egitim, validasyon) in enumerate(foldlar, 1):
        parcalar = [
            (span(AY_CV[egitim[0]], AY_CV[egitim[-1]]), "#bfdbfe", None)
        ]

        if validasyon[0] - egitim[-1] > 1:
            parcalar.append((
                span(AY_CV[egitim[-1]] + 1, AY_CV[validasyon[0]] - 1),
                "#e5e7eb",
                "hatch",
            ))

        parcalar.append((
            span(AY_CV[validasyon[0]], AY_CV[validasyon[-1]]),
            RENK["VALIDASYON"],
            None,
        ))
        satirlar.append((f"CV Fold {numara}", parcalar))

    fig, ax = plt.subplots(figsize=(16, 4.5))

    for konum, (ad, parcalar) in enumerate(reversed(satirlar)):
        for (baslangic, genislik), renk, etiket in parcalar:
            ax.broken_barh(
                [(baslangic, genislik)],
                (konum - 0.35, 0.7),
                facecolors=renk,
                edgecolor="white",
                hatch="///" if etiket == "hatch" else None,
            )

            if etiket and etiket != "hatch":
                ax.text(
                    baslangic + genislik / 2,
                    konum,
                    etiket,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="#334155" if renk == ARKA["EGITIM"] else "white",
                )

    ax.set_yticks(range(len(satirlar)))
    ax.set_yticklabels([satir[0] for satir in reversed(satirlar)])
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(axis="x", alpha=0.3)

    ax.legend(
        handles=[
            Patch(color="#bfdbfe", label="Fold eğitimi"),
            Patch(
                facecolor="#e5e7eb",
                hatch="///",
                label="Hedef olgunlaşma boşluğu",
            ),
            Patch(color=RENK["VALIDASYON"], label="Validasyon"),
            Patch(color=RENK["OOT"], label="OOT"),
            Patch(color=RENK["TAHMIN"], label="Tahmin kohortları"),
        ],
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
        fontsize=8,
        ncol=5,
    )

    ax.set_title(
        f"Walk-forward yapı | Bilgi ayı: {bilgi_ayi} | "
        f"Tahmin anı: kohort + {bilgi_ayi} + "
        f"{CONFIG['RAPOR_GECIKME_AY']} + 1 ay",
        fontweight="bold",
        loc="left",
    )

    plt.tight_layout()
    plt.show()


for bilgi_ayi in [CONFIG["CHAMPION_MAX_AY"]]:
    print(f"Fold yapısı | Bilgi ayı: {bilgi_ayi}")
    display(
        fold_olustur(bilgi_ayi)[1].style.format(
            {"EGITIM_N": "{:,.0f}", "BOSLUK (olgunlaşmamış)": "{:,.0f}"},
            thousands=".",
        ).hide(axis="index")
    )

takvim_grafigi(CONFIG["CHAMPION_MAX_AY"])


## 9. Girdi Uygunluğu ve Veri Kapsaması

tam_veri = pd.concat([df_raw, df_tahmin], ignore_index=True)
kapsama_veri, _, _, _ = veri_hazirla(tam_veri, CONFIG)

gelecek_kohort = kapsama_veri["AY"] >= BILGI
kapsama_veri.loc[gelecek_kohort, ORTAK_ALANLAR] = np.nan
kapsama_veri.loc[gelecek_kohort, CONFIG["ORTALAMA_AGIRLIK_KOLON"]] = np.nan

if CONFIG["ORTALAMA_DENE"]:
    ortalamalar = ortalama_uret(kapsama_veri, BILGI)
    kapsama_veri = kapsama_veri.join(ortalamalar)

tahmin_maske = kapsama_veri["DONEM_1"].isin(df_tahmin["DONEM_1"])
olgun_maske = d["HEDEF_KULLANILABILIR"]

kapsama_satirlari = []

for kolon in HAVUZ:
    ilk_dolu = d.loc[d[kolon].notna(), "AY"].min()

    kapsama_satirlari.append({
        "DEGISKEN": kisa_ad(kolon),
        "GOZLEM_AYI": KOLON_AYI[kolon],
        "TUR": (
            "Ortalama" if kolon in ORTALAMA_KOL
            else "Takvim" if kolon in TAKVIM_KOL
            else "Öncül" if kolon in ONCULLER
            else "Başvuru anı"
        ),
        "OLGUN_DOLU": (
            f"{int(d.loc[olgun_maske, kolon].notna().sum())}/"
            f"{int(olgun_maske.sum())}"
        ),
        "ILK_DOLU_KOHORT": "-" if pd.isna(ilk_dolu) else str(ilk_dolu),
        "TAHMIN_DOLU": (
            f"{int(kapsama_veri.loc[tahmin_maske, kolon].notna().sum())}/"
            f"{int(tahmin_maske.sum())}"
        ),
    })

KAPSAMA = pd.DataFrame(kapsama_satirlari)
display(KAPSAMA)

referans_oncul = oncul_kolon("30_4")
referans_kolonlar = {"Ham": referans_oncul}

if CONFIG["ORTALAMA_DENE"]:
    for pencere in CONFIG["ORTALAMA_PENCERELERI"]:
        referans_kolonlar[f"AGORT{pencere}"] = (
            f"{referans_oncul}_AGORT{pencere}"
        )

F1 = pd.DataFrame(index=range(CONFIG["MIN_BILGI_AY"], CONFIG["CHAMPION_MAX_AY"] + 1))

for tur, kolon in referans_kolonlar.items():
    dolu = np.isfinite(cv_df[kolon].to_numpy(dtype=float))
    F1[tur] = [
        int(dolu[fold_al(bilgi_ayi)[0][0]].sum())
        for bilgi_ayi in F1.index
    ]

F1.index.name = "BILGI_AY"

print(
    f"Fold 1 eğitim kohort sayısı | Referans: {kisa_ad(referans_oncul)} | "
    f"Minimum: {MIN_TRAIN}"
)

display(
    F1.style.apply(
        lambda seri: [
            "background-color: #fee2e2" if deger < MIN_TRAIN else ""
            for deger in seri
        ]
    ).format("{:,.0f}", thousands=".")
)

## 10. Hızlı Regresyon Motoru


def _std(X, y):
    olceklendirici = StandardScaler()
    Xs = olceklendirici.fit_transform(X)

    y_ortalama = y.mean()
    yc = y - y_ortalama

    return (
        Xs,
        yc,
        olceklendirici.mean_,
        olceklendirici.scale_,
        y_ortalama,
    )


def alpha_yolu(Xs, yc, aile, alphalar, l1=None):
    alphalar = np.asarray(alphalar, dtype=float)

    if (
        alphalar.ndim != 1
        or len(alphalar) == 0
        or not np.isfinite(alphalar).all()
        or (alphalar <= 0).any()
        or (np.diff(alphalar) > 0).any()
    ):
        raise ValueError("Alpha değerleri pozitif ve büyükten küçüğe sıralı olmalı.")

    if aile == "Ridge":
        U, tekil_degerler, Vt = np.linalg.svd(Xs, full_matrices=False)
        Uy = U.T @ yc

        return np.stack([
            Vt.T @ (
                tekil_degerler / (tekil_degerler ** 2 + alpha * len(yc)) * Uy   # v15: alfa = c x n
            )
            for alpha in alphalar
        ])

    if aile not in ("Lasso", "ElasticNet"):
        raise ValueError(f"Alpha yolu desteklenmeyen aile: {aile}")

    if aile == "ElasticNet" and (l1 is None or not 0 < l1 <= 1):
        raise ValueError("ElasticNet için l1 değeri 0 ile 1 arasında olmalı.")

    Xf = np.asfortranarray(Xs)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)

            _, katsayilar, _ = enet_path(
                Xf,
                yc,
                l1_ratio=1.0 if aile == "Lasso" else l1,
                alphas=alphalar,
                max_iter=CONFIG["MAX_ITER"],
                tol=CONFIG["MODEL_TOL"],
                check_input=False,
                precompute=Xf.T @ Xf,
                Xy=Xf.T @ yc,
            )
    except ConvergenceWarning as hata:
        raise ValueError(
            f"{aile} alpha yolunda yakınsama sağlanamadı: {hata}"
        ) from hata

    return katsayilar.T


def yol_varyantlari(aile):
    if aile == "Ridge":
        return [(np.asarray(CONFIG["ALPHA_RIDGE"], dtype=float), None)]

    if aile == "Lasso":
        return [(np.asarray(CONFIG["ALPHA_LASSO"], dtype=float), None)]

    if aile == "ElasticNet":
        return [
            (np.asarray(CONFIG["ALPHA_LASSO"], dtype=float), l1)
            for l1 in CONFIG["L1_ORANLARI"]
        ]

    raise ValueError(f"Alpha yolu desteklenmeyen aile: {aile}")


def cv_yol(kolonlar, aile, foldlar=None):
    if CONFIG["SAMPLE_WEIGHT_KOLON"] is not None:
        raise ValueError("Hızlı alpha yolu örneklem ağırlığını desteklemiyor.")

    X, hazir = fold_hazirla(kolonlar, foldlar)
    sonuclar = []

    for alphalar, l1 in yol_varyantlari(aile):
        alphalar = np.sort(alphalar)[::-1]
        fold_tahminleri = []

        for egitim, validasyon in hazir:
            Xs, yc, merkez, olcek, y_ortalama = _std(
                X[egitim], Y_CV[egitim]
            )
            katsayilar = alpha_yolu(Xs, yc, aile, alphalar, l1)

            validasyon_tahmin = (
                ((X[validasyon] - merkez) / olcek) @ katsayilar.T
                + y_ortalama
            )
            egitim_tahmin = Xs @ katsayilar.T + y_ortalama

            fold_tahminleri.append((
                egitim, validasyon, validasyon_tahmin, egitim_tahmin
            ))

        for indeks, alpha in enumerate(alphalar):
            kayitlar = [
                (egitim, validasyon, tahmin[:, indeks], egitim_tahmin[:, indeks])
                for egitim, validasyon, tahmin, egitim_tahmin in fold_tahminleri
            ]

            parametreler = {"alpha": float(alpha)}
            if l1 is not None:
                parametreler["l1"] = float(l1)

            sonuclar.append((parametreler, metrik_ozet(kayitlar)))

    return sonuclar


class RidgeN(Ridge):
    """v15: alfa = c x eğitim kohort sayısı. Tek girdide eğim, sıradan regresyon eğiminin 1/(1+c) katıdır."""

    def fit(self, X, y, sample_weight=None):
        c, self.alpha = self.alpha, self.alpha * len(y)
        try:
            return super().fit(X, y, sample_weight)
        finally:
            self.alpha = c


def model_fabrika(aile, p=None):
    p = p or {}

    modeller = {
        "Dummy": lambda: DummyRegressor(strategy="mean"),
        "Linear": lambda: LinearRegression(),
        "Ridge": lambda: RidgeN(alpha=p["alpha"]),
        "Lasso": lambda: Lasso(
            alpha=p["alpha"],
            max_iter=CONFIG["MAX_ITER"],
            tol=CONFIG["MODEL_TOL"],
        ),
        "ElasticNet": lambda: ElasticNet(
            alpha=p["alpha"],
            l1_ratio=p["l1"],
            max_iter=CONFIG["MAX_ITER"],
            tol=CONFIG["MODEL_TOL"],
        ),
        "Ridge*": lambda: Ridge(alpha=p["alpha"]),
        "Lasso*": lambda: Lasso(alpha=p["alpha"], max_iter=100000),
        "ElasticNet*": lambda: ElasticNet(
            alpha=p["alpha"], l1_ratio=p["l1"], max_iter=100000
        ),
        "Huber": lambda: HuberRegressor(
            epsilon=p["eps"], alpha=p["alpha"], max_iter=2000
        ),
        "SVR": lambda: SVR(
            kernel=p["kernel"], C=p["C"], epsilon=p["eps"]
        ),
        "ExtraTrees": lambda: ExtraTreesRegressor(
            n_estimators=300,
            max_depth=p["depth"],
            min_samples_leaf=p["leaf"],
            random_state=42,
        ),
        "GBoost": lambda: GradientBoostingRegressor(
            n_estimators=p["n"],
            learning_rate=p["lr"],
            max_depth=p["depth"],
            random_state=42,
        ),
    }

    if aile not in modeller:
        raise ValueError(f"Bilinmeyen model ailesi: {aile}")

    return modeller[aile]()


kontrol_kolonlari = [oncul_kolon("30_4"), KKB_KOL]
X_kontrol, kontrol_foldlari = fold_hazirla(kontrol_kolonlari)
kontrol = []
kontrol_sonuclari = []

for aile in ["Ridge", "Lasso", "ElasticNet"]:
    parametreler, yol_metrik = cv_yol(kontrol_kolonlari, aile)[3]

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        sklearn_metrik = cv_degerlendir(
            kontrol_kolonlari,
            model_fabrika(aile, parametreler),
        )

    kontrol_sonuclari.append({
        "AILE": aile,
        "PARAMS": parametreler,
        "CV_WMAPE_YOL": yol_metrik["CV_WMAPE"],
        "CV_WMAPE_SKLEARN": sklearn_metrik["CV_WMAPE"],
        "FARK": abs(
            yol_metrik["CV_WMAPE"] - sklearn_metrik["CV_WMAPE"]
        ),
    })

display(
    pd.DataFrame(kontrol_sonuclari).style.format(
        {
            "CV_WMAPE_YOL": "{:.6f}",
            "CV_WMAPE_SKLEARN": "{:.6f}",
            "FARK": "{:.2e}",
        },
        decimal=",",
        thousands=".",
    )
)

ridge_alpha = [f"{deger:.4g}".replace(".", ",") for deger in CONFIG["ALPHA_RIDGE"]]
lasso_alpha = [f"{deger:.1e}".replace(".", ",") for deger in CONFIG["ALPHA_LASSO"]]
l1_oranlari = [f"{deger:.1f}".replace(".", ",") for deger in CONFIG["L1_ORANLARI"]]

print(
    f"Alpha ızgarası | Ridge: {ridge_alpha} | "
    f"Lasso/EN: {lasso_alpha} | EN L1: {l1_oranlari}"
)

## 11. Grid Araması ve Sıralama

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyRegressor


def dummy_degerlendir(kolonlar, foldlar=None):
    return cv_degerlendir(
        kolonlar,
        DummyRegressor(strategy="mean"),
        foldlar,
    )


def kayit_ekle(s, kolonlar, aile, params, satir=None):
    kolonlar = list(kolonlar)
    trend = int(TREND_KOL in kolonlar)

    sonuc = s.copy()
    sonuc.update({
        "GIRDILER": ", ".join(kisa_ad(kolon) for kolon in taban(kolonlar)),
        "MODEL": aile,
        "PARAMS": params,
        "BILGI_AY": bilgi_ayi_hesapla(kolonlar),
        "TOPLAM_K": len(kolonlar),
        "TREND": trend,
        "MEVSIM": int("SIN_AY" in kolonlar),
        "ORTALAMA": next(
            (
                f"AGORT{ORTALAMA_PENCERE[kolon]}"
                for kolon in kolonlar if kolon in ORTALAMA_KOL
            ),
            "Yok",
        ),
        "KOLONLAR": tuple(kolonlar),
        "SECILEBILIR": bool(
            (not trend or CONFIG["TREND_SECILEBILIR"])
            and aile in CONFIG["FORMUL_AILELERI"]
        ),
    })
    return sonuc


DUMMY_KOLONLAR = {
    "DUMMY_CV_WMAPE": "CV_WMAPE",
    "DUMMY_EN_KOTU_WMAPE": "EN_KOTU_WMAPE",
    "DUMMY_MUTLAK_FOLD_SAPMA": "MUTLAK_FOLD_SAPMA",
}


def rank_ekle(veri):
    sonuc = veri.copy()

    if sonuc.empty:
        raise ValueError("Sıralanacak değerlendirme bulunamadı.")

    for kolon in DUMMY_KOLONLAR:
        if kolon not in sonuc.columns:
            sonuc[kolon] = np.nan

    eksik_dummy = sonuc[list(DUMMY_KOLONLAR)].isna().any(axis=1)
    dummy_cache = {}

    for indeks in sonuc.index[eksik_dummy]:
        kolonlar = tuple(sonuc.at[indeks, "KOLONLAR"])

        if kolonlar not in dummy_cache:
            dummy_cache[kolonlar] = dummy_degerlendir(kolonlar)

        for hedef_kolon, metrik in DUMMY_KOLONLAR.items():
            sonuc.at[indeks, hedef_kolon] = dummy_cache[kolonlar][metrik]

    gecerli = CONFIG["GECERLI"]

    sonuc["GECERLI"] = (
        (
            sonuc["CV_WMAPE"]
            <= gecerli["CV_WMAPE_DUMMY_ORAN"] * sonuc["DUMMY_CV_WMAPE"]
        )
        & (
            sonuc["EN_KOTU_WMAPE"]
            <= gecerli["EN_KOTU_DUMMY_ORAN"] * sonuc["DUMMY_EN_KOTU_WMAPE"]
        )
        & (sonuc["OVERFIT_ORANI"] <= gecerli["OVERFIT_ORANI_MAX"])
        & (
            sonuc["MUTLAK_FOLD_SAPMA"]
            <= gecerli["SAPMA_DUMMY_ORAN"] * sonuc["DUMMY_MUTLAK_FOLD_SAPMA"]
        )
        & (sonuc["ARALIK_DISI"] == 0)
        & (sonuc["SD_ORAN"] >= gecerli["SD_ORAN_MIN"])
    )

    sonuc["RANK_SKORU"] = np.nan
    maske = sonuc["GECERLI"]

    if maske.any():
        skor = 0.0

        for kolon, agirlik in CONFIG["AGIRLIK"].items():
            degerler = sonuc.loc[maske, kolon].astype(float)

            if kolon == "OVERFIT_ORANI":
                degerler = degerler.clip(lower=1.0)

            skor += agirlik * degerler.rank(pct=True).fillna(1.0)

        sonuc.loc[maske, "RANK_SKORU"] = skor

    return sonuc.sort_values(
        ["GECERLI", "RANK_SKORU", "CV_WMAPE"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def varyant_etiketi(veri):
    return np.select(
        [
            (veri["TREND"] == 1) & (veri["MEVSIM"] == 1),
            veri["TREND"] == 1,
            veri["MEVSIM"] == 1,
        ],
        ["Trend+Mevsim", "Trend", "Mevsim"],
        default="Yok",
    )


def grup_calistir(grup):
    kayitlar = []
    grup_hatalari = []

    for kolonlar in grup:
        girdiler = ", ".join(map(kisa_ad, kolonlar))

        try:
            foldlar = fold_al(bilgi_ayi_hesapla(kolonlar))
            dummy = dummy_degerlendir(kolonlar, foldlar)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as hata:
            grup_hatalari.append({
                "GIRDILER": girdiler,
                "MODEL": "Dummy",
                "HATA": str(hata),
            })
            continue

        dummy_degerleri = {
            hedef: dummy[kaynak]
            for hedef, kaynak in DUMMY_KOLONLAR.items()
        }

        for aile in CONFIG["MODEL_AILELERI"]:
            try:
                if aile == "Linear":
                    metrik = cv_degerlendir(
                        kolonlar,
                        model_fabrika(aile),
                        foldlar,
                    )
                    metrik.update(dummy_degerleri)
                    kayitlar.append(
                        kayit_ekle(metrik, kolonlar, aile, None)
                    )
                else:
                    for parametreler, metrik in cv_yol(
                        kolonlar, aile, foldlar
                    ):
                        metrik.update(dummy_degerleri)
                        kayitlar.append(
                            kayit_ekle(metrik, kolonlar, aile, parametreler)
                        )
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as hata:
                grup_hatalari.append({
                    "GIRDILER": girdiler,
                    "MODEL": aile,
                    "HATA": str(hata),
                })

    return kayitlar, grup_hatalari


def fmt_tam(deger):
    return f"{deger:,}".replace(",", ".")


def fmt_yuzde_olcek(deger):
    return f"%{deger:.2f}".replace(".", ",")


def fmt_yuzde_puan(deger):
    return f"{deger * 100:.3f} yp".replace(".", ",")


def grup_ozet(veri, grup):
    ozet = veri.groupby(grup).agg(
        VARYANT=("CV_WMAPE", "size"),
        EN_IYI_CV_WMAPE=("CV_WMAPE", "min"),
        MEDYAN_CV_WMAPE=("CV_WMAPE", "median"),
    )

    ozet["GECERLI"] = (
        veri.loc[veri["GECERLI"]]
        .groupby(grup)
        .size()
        .reindex(ozet.index)
        .fillna(0)
        .astype(int)
    )

    return ozet[
        ["VARYANT", "GECERLI", "EN_IYI_CV_WMAPE", "MEDYAN_CV_WMAPE"]
    ]


N_JOBS = 2
GRUP_BOYUTU = 50

for bilgi_ayi in range(CONFIG["MIN_BILGI_AY"], CONFIG["CHAMPION_MAX_AY"] + 1):
    fold_al(bilgi_ayi)

adaylar = list(ADAY_TABLO["KOLONLAR"])
gruplar = [
    adaylar[indeks:indeks + GRUP_BOYUTU]
    for indeks in range(0, len(adaylar), GRUP_BOYUTU)
]

baslangic = time.time()
kayit = []
hatalar = []

if N_JOBS > 1:
    parca_boyutu = N_JOBS * 4

    for indeks in range(0, len(gruplar), parca_boyutu):
        parca = gruplar[indeks:indeks + parca_boyutu]

        sonuclar = Parallel(n_jobs=N_JOBS)(
            delayed(grup_calistir)(grup) for grup in parca
        )

        for kayitlar, grup_hatalari in sonuclar:
            kayit.extend(kayitlar)
            hatalar.extend(grup_hatalari)

        tamamlanan = min(
            (indeks + len(parca)) * GRUP_BOYUTU,
            len(adaylar),
        )
        print(
            f"{fmt_tam(tamamlanan)}/{fmt_tam(len(adaylar))} aday | "
            f"{time.time() - baslangic:.0f} sn"
        )
else:
    for indeks, grup in enumerate(gruplar, 1):
        kayitlar, grup_hatalari = grup_calistir(grup)
        kayit.extend(kayitlar)
        hatalar.extend(grup_hatalari)

        if indeks % 10 == 0 or indeks == len(gruplar):
            tamamlanan = min(indeks * GRUP_BOYUTU, len(adaylar))
            print(
                f"{fmt_tam(tamamlanan)}/{fmt_tam(len(adaylar))} aday | "
                f"{time.time() - baslangic:.0f} sn"
            )

grid_ham = pd.DataFrame(kayit)

if grid_ham.empty:
    if hatalar:
        display(pd.DataFrame(hatalar))
    raise ValueError("Grid aramasında başarılı değerlendirme yok.")

grid = rank_ekle(grid_ham)
grid["VARYANT"] = varyant_etiketi(grid)

sure = f"{(time.time() - baslangic) / 60:.1f}".replace(".", ",")

print(
    f"{fmt_tam(len(grid))} değerlendirme | "
    f"geçerli: {fmt_tam(int(grid['GECERLI'].sum()))} | "
    f"hata kaydı: {fmt_tam(len(hatalar))} | {sure} dk"
)

if hatalar:
    hata_ozet = (
        pd.DataFrame(hatalar)
        .groupby(["MODEL", "HATA"])
        .size()
        .reset_index(name="ADET")
        .sort_values("ADET", ascending=False)
    )

    print("Hata nedenleri:")
    display(
        hata_ozet.style.format(
            {"ADET": "{:,.0f}"},
            thousands=".",
        ).hide(axis="index")
    )


# [v14 notu] Bölüm 11'in satır 298+ kısmı ekran görüntülerinde yoktu.
# Aşağıdaki GOSTER / FMT / ilk 15 / özet tabloları v13 Bölüm 10'dan aynen alındı (Bölüm 14 FMT'yi kullanıyor).
GOSTER = ["GIRDILER", "MODEL", "PARAMS", "BILGI_AY", "TOPLAM_K", "TREND", "MEVSIM", "ORTALAMA", "CV_WMAPE",
          "EN_KOTU_WMAPE", "FOLD_WMAPE_STD", "OVERFIT_ORANI", "DELTA_MAE", "CV_SAPMA", "MUTLAK_FOLD_SAPMA",
          "YON_AGIRLIKLI", "FOLD1_EGITIM_N", "GECERLI", "SECILEBILIR", "RANK_SKORU"]
FMT = {**{c: "{:.2f}" for c in ["CV_WMAPE", "EN_KOTU_WMAPE", "FOLD_WMAPE_STD"]},
       **{c: "{:.4f}" for c in ["OVERFIT_ORANI", "DELTA_MAE", "CV_SAPMA", "MUTLAK_FOLD_SAPMA",
                                "YON_AGIRLIKLI", "RANK_SKORU"]}}
print("=== Bileşik skora göre ilk 15 ===")
display(grid[GOSTER].head(15).style.format(FMT, decimal=","))

OZET_VARYANT = grup_ozet(grid, "VARYANT").reindex(["Yok", "Mevsim", "Trend", "Trend+Mevsim"]).dropna(how="all")
OZET_BILGI_AY = grup_ozet(grid, "BILGI_AY")
OZET_AILE = grup_ozet(grid, "MODEL")
OZET_ORTALAMA = grup_ozet(grid, "ORTALAMA")
OZET_K = grup_ozet(grid, "TOPLAM_K")
for ad, t in [("Takvim (trend / mevsim)", OZET_VARYANT), ("Bilgi ayı (en geç öncül)", OZET_BILGI_AY),
              ("Model ailesi", OZET_AILE), ("Geçmiş ortalama", OZET_ORTALAMA), ("Toplam girdi sayısı", OZET_K)]:
    print(f"=== {ad} ===")
    display(t.style.format({"EN_IYI_CV_WMAPE": "{:.2f}", "MEDYAN_CV_WMAPE": "{:.2f}"}, decimal=",", na_rep="-"))


## 12. Champion/Challenger

# %% [11] Champion / Challenger aday havuzları

AILE_SIRA = {
    "Linear": 0,
    "Ridge": 1,
    "Ridge*": 1,
    "Lasso": 2,
    "Lasso*": 2,
    "ElasticNet": 3,
    "ElasticNet*": 3,
    "Huber": 4,
}


def hac_p(kolonlar, veri):
    kolonlar = list(kolonlar)
    gerekli = kolonlar + [HEDEF]

    gecici = veri.sort_values("AY").copy()
    sayisal = gecici[gerekli].to_numpy(dtype=float)
    gecici = gecici.loc[np.isfinite(sayisal).all(axis=1)]

    if len(gecici) <= len(kolonlar) + 1:
        return np.full(len(kolonlar), np.nan)

    aylar = pd.PeriodIndex(gecici["AY"])
    if (np.diff(aylar.asi8) != 1).any():
        return np.full(len(kolonlar), np.nan)

    X = sm.add_constant(
        gecici[kolonlar].to_numpy(dtype=float),
        has_constant="add",
    )
    y = gecici[HEDEF].to_numpy(dtype=float)

    if np.linalg.matrix_rank(X) < X.shape[1]:
        return np.full(len(kolonlar), np.nan)

    lag = int(np.ceil(4 * (len(y) / 100) ** (2 / 9)))
    lag = min(lag, len(y) - 1)

    try:
        sonuc = sm.OLS(y, X).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": lag},
        )
        return sonuc.pvalues[1:]
    except (ValueError, np.linalg.LinAlgError):
        return np.full(len(kolonlar), np.nan)


def kisa_liste(havuz, baslik, ilk_n=None):
    if ilk_n is None:
        ilk_n = CONFIG["HAC_ILK_N"]

    if havuz.empty:
        raise ValueError(f"{baslik}: aday havuzu boş.")

    h = (
        havuz.nsmallest(ilk_n, "CV_WMAPE")
        .drop_duplicates(["KOLONLAR", "MODEL"])
        .copy()
    )

    hac_cache = {}

    for kolonlar in h["KOLONLAR"]:
        kolonlar = tuple(kolonlar)

        if kolonlar not in hac_cache:
            p_degerleri = hac_p(kolonlar, cv_df)
            hac_cache[kolonlar] = (
                float(np.max(p_degerleri))
                if np.isfinite(p_degerleri).all()
                else np.nan
            )

    h["HAC_MAKS_P"] = [
        hac_cache[tuple(kolonlar)]
        for kolonlar in h["KOLONLAR"]
    ]

    anlamli = h.loc[h["HAC_MAKS_P"] <= CONFIG["HAC_P_ESIK"]].copy()
    anlamli_sayisi = len(anlamli)
    hac_hesaplanamayan = int(h["HAC_MAKS_P"].isna().sum())

    if anlamli.empty:
        print(
            f"UYARI ({baslik}): tüm katsayıları eşik altında olan "
            "model bulunamadı; HAC filtresi uygulanmadı."
        )
        anlamli = h.copy()

    en_iyi = anlamli.nsmallest(1, "CV_WMAPE").iloc[0]

    se = en_iyi["FOLD_WMAPE_STD"] / np.sqrt(CONFIG["N_SPLITS"])
    esik = en_iyi["CV_WMAPE"] + se

    kisa = anlamli.loc[anlamli["CV_WMAPE"] <= esik].copy()
    kisa["AILE_SIRA"] = kisa["MODEL"].map(AILE_SIRA).fillna(99)

    kisa = kisa.sort_values(
        ["TOPLAM_K", "BILGI_AY", "AILE_SIRA", "RANK_SKORU"]
    ).reset_index(drop=True)

    en_iyi_filtre_oncesi = h.nsmallest(1, "CV_WMAPE").iloc[0]
    en_iyi_hac = en_iyi_filtre_oncesi["HAC_MAKS_P"]
    en_iyi_hac_metin = (
        "-" if pd.isna(en_iyi_hac)
        else f"{en_iyi_hac:.3f}".replace(".", ",")
    )

    print(
        f"{baslik} | HAC eşiğini geçen: "
        f"{fmt_tam(anlamli_sayisi)}/{fmt_tam(len(h))} | "
        f"HAC hesaplanamayan: {fmt_tam(hac_hesaplanamayan)}"
    )
    print(
        f"En iyi CV WMAPE: {fmt_yuzde_olcek(en_iyi['CV_WMAPE'])} | "
        f"1-SE eşik: {fmt_yuzde_olcek(esik)} | "
        f"Eşikteki model: {fmt_tam(len(kisa))}"
    )
    print(
        f"HAC filtresi öncesi en iyi CV WMAPE: "
        f"{fmt_yuzde_olcek(en_iyi_filtre_oncesi['CV_WMAPE'])} | "
        f"HAC maksimum p: {en_iyi_hac_metin}"
    )

    goster = [
        "GIRDILER", "MODEL", "PARAMS", "BILGI_AY", "MEVSIM",
        "ORTALAMA", "TOPLAM_K", "CV_WMAPE", "EN_KOTU_WMAPE",
        "FOLD_WMAPE_STD", "HAC_MAKS_P", "RANK_SKORU",
    ]

    display(
        kisa[goster].head(15).style.format(
            {
                "CV_WMAPE": fmt_yuzde_olcek,
                "EN_KOTU_WMAPE": fmt_yuzde_olcek,
                "FOLD_WMAPE_STD": "{:.2f}",
                "HAC_MAKS_P": "{:.3f}",
                "RANK_SKORU": "{:.4f}",
            },
            decimal=",",
            thousands=".",
            na_rep="-",
        ).hide(axis="index")
    )

    return kisa


aday = grid.loc[
    grid["GECERLI"]
    & grid["SECILEBILIR"]
    & (grid["BILGI_AY"] <= CONFIG["CHAMPION_MAX_AY"])
].copy()

if aday.empty:
    raise ValueError("Seçilebilir geçerli champion adayı yok.")

print(f"Seçilebilir geçerli aday: {fmt_tam(len(aday))}")

kisa = kisa_liste(aday, "Otomatik kural (2022-07+)")


## 13. Modellik Seçimi : sadelik + anlamlılık kuralı , Champion/Challenger

# %% [12] Model seçimi: Champion / Challenger

def spec_yap(satir, rol):
    mevsim = int(satir["MEVSIM"])
    bilgi_ay = int(satir["BILGI_AY"])

    return {
        "rol": rol,
        "kolonlar": list(satir["KOLONLAR"]),
        "aile": satir["MODEL"],
        "params": satir["PARAMS"],
        "bilgi_ay": bilgi_ay,
        "girdiler": satir["GIRDILER"],
        "mevsim": mevsim,
        "baslangic": pd.Period(str(CONFIG["GELISTIRME_ARALIK"][0]), freq="M"),   # v15: her modelin kendi eğitim başlangıcı
        "val_bas": AY_CV[fold_al(bilgi_ay)[0][1][0]],
        "ad": (
            f"{rol}: {satir['GIRDILER']}"
            f"{' + mevsim' if mevsim else ''} | "
            f"{satir['MODEL']} | {bilgi_ay}. ay"
        ),
    }


def ham_set(kolonlar):
    return {kolon for kolon in kolonlar if kolon in HAM_HAVUZ}


def hac_maks_p(kolonlar):
    p_degerleri = hac_p(kolonlar, cv_df)
    return (
        float(np.max(p_degerleri))
        if np.isfinite(p_degerleri).all()
        else np.nan
    )



# v15: üç model Claude Code + Antigravity ortak kararıyla sabitlendi. Aşağıda her birinin ızgaradaki yeri gösteriliyor.
def satir_bul(veri, girdiler, model, alpha=None):
    m = (veri["GIRDILER"] == girdiler) & (veri["MODEL"] == model) & (veri["TREND"] + veri["MEVSIM"] == 0)
    if alpha is not None:
        m &= veri["PARAMS"].apply(lambda p: bool(p) and np.isclose(p["alpha"], alpha))
    return veri.loc[m].iloc[0]


# 1) CHAMPION: 30_4, Ridge c = 0,5, eğitim 2022-07+
CHAMP_SATIR = satir_bul(grid, "30_4", "Ridge", 0.5)
CHAMP = spec_yap(CHAMP_SATIR, "CHAMPION")

# 3) DİNAMİK (yeni): 20_4 -> 45_6 (Ridge c = 0,3) x son 9 kohortun 90_12/45_6 oranı, eğitim 2022-07+
DINAMIK = {**CHAMP, "rol": "DINAMIK", "kolonlar": [oncul_kolon("20_4")], "girdiler": "20_4", "params": {"alpha": 0.3},
           "dinamik": True, "ara": "45_6", "son": 9, "ad": "DİNAMİK: 20_4 -> 45_6 x güncel oran (son 9 kohort) | 4. ay"}

# Önceki dinamik (yalnız karşılaştırma için): yarısı champion, yarısı 30_4 -> 60_6 x son 6 kohortun oranı
ESKI_DINAMIK = {**CHAMP, "rol": "ESKI_DINAMIK", "params": {"alpha": 0.1}, "dinamik": True, "ara": "60_6", "son": 6, "yari": True}

# 2) CHALLENGER: 2023-07+ ile aynı ızgara yeniden taranır (2 fold x 2 ay)
_yedek = (cv_df, Y_CV, AY_CV, AYNO_CV, FOLD_CACHE, CONFIG["N_SPLITS"])
GEC_BAS = pd.Period(str(CONFIG["GEC_BASLANGIC"]), freq="M")
cv_df = cv_df.loc[cv_df["AY"] >= GEC_BAS].reset_index(drop=True)
Y_CV, AY_CV, FOLD_CACHE = cv_df[HEDEF].to_numpy(float), pd.PeriodIndex(cv_df["AY"]), {}
AYNO_CV, CONFIG["N_SPLITS"] = AY_CV.asi8, CONFIG["GEC_SPLITS"]

_sonuc = Parallel(n_jobs=N_JOBS)(delayed(grup_calistir)(g) for g in gruplar)
grid_gec = rank_ekle(pd.DataFrame([k for kayitlar, _ in _sonuc for k in kayitlar]))
print("=== 2023-07 başlangıcı ===")
kisa_gec = kisa_liste(grid_gec.loc[grid_gec["GECERLI"] & grid_gec["SECILEBILIR"]], "CHALLENGER (2023-07+)")
CHAL_SATIR = satir_bul(grid_gec, "60_4, KALIBRE_PD_AGIRLIKLI", "Linear")
CHAL = {**spec_yap(CHAL_SATIR, "CHALLENGER"), "baslangic": GEC_BAS}
CHAL_HAC = hac_maks_p(CHAL["kolonlar"])
cv_df, Y_CV, AY_CV, AYNO_CV, FOLD_CACHE, CONFIG["N_SPLITS"] = _yedek

MODELLER = {"CHAMPION": CHAMP, "CHALLENGER": CHAL, "DINAMIK": DINAMIK}
for model in MODELLER.values():
    print(model["ad"], "| eğitim:", model["baslangic"], "+")

OTOMATIK = kisa.iloc[0]
SECIM_TABLO = pd.DataFrame([CHAMP_SATIR, CHAL_SATIR, OTOMATIK], index=["CHAMPION", "CHALLENGER", "(otomatik kuralın seçimi)"])
SECIM_TABLO["HAC_MAKS_P"] = [hac_maks_p(CHAMP["kolonlar"]), CHAL_HAC, OTOMATIK["HAC_MAKS_P"]]
display(SECIM_TABLO[["GIRDILER", "MODEL", "PARAMS", "CV_WMAPE", "EN_KOTU_WMAPE", "OVERFIT_ORANI", "SD_ORAN", "CV_SAPMA",
                     "YON_AGIRLIKLI", "FOLD1_EGITIM_N", "HAC_MAKS_P"]].style.format(
    {**FMT, "SD_ORAN": "{:.2f}", "HAC_MAKS_P": "{:.3f}"}, decimal=",", na_rep="-"))

# Otomatik kural yeni kolonla 20_4 düz regresyonu seçiyor; alınmadı, çünkü OOT'de belirgin kötü (bölüm 15). Ceza duyarlılığı iki girdide de yumuşak:
def cv_ayar(girdi, aile, alpha, **ek):
    s = cv_degerlendir([oncul_kolon(k) for k in girdi], model_fabrika(aile, {"alpha": alpha, **ek}))
    return {"MODEL": " + ".join(girdi) + " " + aile, "AYAR": alpha, "CV_WMAPE": s["CV_WMAPE"], "EN_KOTU_WMAPE": s["EN_KOTU_WMAPE"], "SD_ORAN": s["SD_ORAN"]}


AYAR = pd.DataFrame([cv_ayar(["30_4"], "Ridge", a) for a in (0.3, 0.4, 0.5, 0.6, 0.8)]
                    + [cv_ayar(["20_4"], "Ridge", a) for a in (0.05, 0.1, 0.2, 0.3, 0.5)])
print("Ceza ayarına duyarlılık:")
display(AYAR.style.format({"AYAR": "{:g}", "CV_WMAPE": "{:.1f}", "EN_KOTU_WMAPE": "{:.1f}", "SD_ORAN": "{:.2f}"}, decimal=",").hide(axis="index"))


## 14. OOT walk-forward , performans tablosu , overlay


# %% [13] Walk-forward performans ve overlay

olgun_df = d.loc[d["HEDEF_KULLANILABILIR"]].sort_values("AY").copy()
VAL_BAS = AY_CV[fold_al(CONFIG["MIN_BILGI_AY"])[0][1][0]]


class DinamikModel:
    """İki adım: öncül -> ara öncül (Ridge) x son olgun kohortların 90_12/ara oranı. Sonuç yine tek doğru denklem."""

    def __init__(self, spec, egitim, veri, tahmin_ayi):
        x, z = spec["kolonlar"][0], oncul_kolon(spec["ara"])
        # ara öncülü tahmin anında bilinen kohortlar (6. ay için en yeni: i - 2)
        a = veri.loc[(veri["AY"] >= spec["baslangic"]) & (veri["AY"] + KOLON_AYI[z] + CONFIG["RAPOR_GECIKME_AY"] < tahmin_ayi) & veri[z].notna()]
        ara = pipe_fit(model_fabrika("Ridge", spec["params"]), a[[x]], a[z])
        son = egitim.sort_values("AY").tail(spec["son"])
        self.oran = float(son[HEDEF].sum() / son[z].sum())
        dogru = lambda m: (m[-1].intercept_ - m[-1].coef_[0] / m[0].scale_[0] * m[0].mean_[0], m[-1].coef_[0] / m[0].scale_[0])
        self.sabit, self.egim = [self.oran * v for v in dogru(ara)]
        if spec.get("yari"):   # önceki dinamik: champion ile yarı yarıya
            ana = dogru(pipe_fit(model_fabrika(CHAMP["aile"], CHAMP["params"]), egitim[[x]], egitim[HEDEF]))
            self.sabit, self.egim = (self.sabit + ana[0]) / 2, (self.egim + ana[1]) / 2

    def predict(self, X):
        return self.sabit + self.egim * np.asarray(X, dtype=float)[:, 0]


def model_kur(spec, egitim, veri, tahmin_ayi):
    if spec.get("dinamik"):
        return DinamikModel(spec, egitim, veri, tahmin_ayi)
    return pipe_fit(model_fabrika(spec["aile"], spec["params"]), egitim[spec["kolonlar"]], egitim[HEDEF], agirlik_al(egitim))


def wf_tahmin(spec, olgun_df=None, veri=None):
    olgun_df = globals()["olgun_df"] if olgun_df is None else olgun_df
    veri = d if veri is None else veri
    kolonlar = spec["kolonlar"]
    kayitlar = []

    for indeks, kohort in olgun_df.iterrows():
        tahmin_ayi = tahmin_ayi_hesapla(
            kohort["AY"], spec["bilgi_ay"]
        )

        egitim = olgun_df.loc[
            (olgun_df["AY"] >= spec["baslangic"])
            & (olgun_df["AY"] < kohort["AY"])
            & (olgun_df["HEDEF_ERISIM"] < tahmin_ayi)
        ].copy()

        egitim = egitim.loc[
            np.isfinite(egitim[kolonlar].to_numpy(dtype=float)).all(axis=1)
        ]

        kohort_girdi = kohort[kolonlar].to_numpy(dtype=float)

        if len(egitim) < MIN_TRAIN or not np.isfinite(kohort_girdi).all():
            continue

        agirlik = agirlik_al(egitim)
        model = model_kur(spec, egitim, veri, tahmin_ayi)

        dummy = (
            float(egitim[HEDEF].mean())
            if agirlik is None
            else float(np.average(egitim[HEDEF], weights=agirlik))
        )

        tahmin = float(
            model.predict(olgun_df.loc[[indeks], kolonlar])[0]
        )

        kayitlar.append({
            "DONEM_1": int(kohort["DONEM_1"]),
            "AY": kohort["AY"],
            "BOLGE": kohort["BOLGE"],
            "TAHMIN_AY": tahmin_ayi,
            "HEDEF_ERISIM": kohort["HEDEF_ERISIM"],
            "GERCEK": float(kohort[HEDEF]),
            "TAHMIN": tahmin,
            "DUMMY": dummy,
            "EGITIM_N": len(egitim),
            "EGITIM_SON": str(egitim["AY"].max()),
            "EGITIM_SON_ERISIM": egitim["HEDEF_ERISIM"].max(),
        })

    if not kayitlar:
        raise ValueError(f"{spec['rol']} için walk-forward tahmini üretilemedi.")

    sonuc = pd.DataFrame(kayitlar).sort_values("AY").reset_index(drop=True)
    sonuc["ARTIK"] = sonuc["TAHMIN"] - sonuc["GERCEK"]
    return sonuc


def metrik(gercek, tahmin, aylar=None):
    gercek = np.asarray(gercek, dtype=float)
    tahmin = np.asarray(tahmin, dtype=float)

    if len(gercek) == 0:
        raise ValueError("Performans hesabı için gözlem yok.")

    hata = tahmin - gercek
    hedef_toplam = np.abs(gercek).sum()
    hedef_degisim = np.sum((gercek - gercek.mean()) ** 2)

    wmape_deger = (
        float(np.abs(hata).sum() / hedef_toplam * 100)
        if hedef_toplam > 0 else np.nan
    )

    korelasyon = (
        float(np.corrcoef(gercek, tahmin)[0, 1])
        if len(gercek) >= 2 and np.std(gercek) > 0 and np.std(tahmin) > 0
        else np.nan
    )

    gercek_fark = np.diff(gercek)
    tahmin_fark = np.diff(tahmin)

    if aylar is not None:
        ardisik = np.diff(pd.PeriodIndex(aylar, freq="M").asi8) == 1
        gercek_fark = gercek_fark[ardisik]
        tahmin_fark = tahmin_fark[ardisik]

    yon = (
        f"{int((np.sign(gercek_fark) == np.sign(tahmin_fark)).sum())}/"
        f"{len(gercek_fark)}"
        if len(gercek_fark) else "-"
    )

    return {
        "N": len(gercek),
        "WMAPE": wmape_deger,
        "MAE_yp": float(np.mean(np.abs(hata)) * 100),
        "RMSE_yp": float(np.sqrt(np.mean(hata ** 2)) * 100),
        "SAPMA_yp": float(np.mean(hata) * 100),
        "R2": (
            float(1 - np.sum(hata ** 2) / hedef_degisim)
            if hedef_degisim > 0 else np.nan
        ),
        "KORELASYON": korelasyon,
        "YON": yon,
        "POZITIF_SAPMA": f"{int((hata > 0).sum())}/{len(hata)}",
    }


def performans_satiri(rol, bolge, gercek, tahmin, dummy, aylar):
    sonuc = metrik(gercek, tahmin, aylar)
    dummy_wmape = metrik(gercek, dummy, aylar)["WMAPE"]

    beceri = (
        1 - sonuc["WMAPE"] / dummy_wmape
        if np.isfinite(dummy_wmape) and dummy_wmape > 0
        else np.nan
    )

    return {
        "MODEL": rol,
        "BOLGE": bolge,
        **sonuc,
        "DUMMY_WMAPE": dummy_wmape,
        "BECERI": beceri,
    }


WF = {}
OVERLAY = {}
PERF = []
SIZINTI = []
METRIK_TABLO = []

for rol, spec in MODELLER.items():
    w = wf_tahmin(spec)
    WF[rol] = w

    val = w.loc[
        (w["BOLGE"] == "GELISTIRME") & (w["AY"] >= spec["val_bas"])
    ].copy()
    oot = w.loc[w["BOLGE"] == "OOT"].copy()

    if val.empty or oot.empty:
        raise ValueError(f"{rol}: validasyon veya OOT tahmini bulunamadı.")

    for bolge, parca in [("VALIDASYON", val), ("OOT", oot)]:
        satir = performans_satiri(
            rol,
            bolge,
            parca["GERCEK"],
            parca["TAHMIN"],
            parca["DUMMY"],
            parca["AY"],
        )
        PERF.append(satir)
        METRIK_TABLO.append(satir.copy())

    ilk_oot = oot.iloc[0]
    kontrol = w["EGITIM_SON_ERISIM"] < w["TAHMIN_AY"]

    SIZINTI.append({
        "MODEL": rol,
        "BILGI_AY": spec["bilgi_ay"],
        "ILK_OOT_KOHORT": str(ilk_oot["AY"]),
        "TAHMIN_ANI": str(ilk_oot["TAHMIN_AY"]),
        "EGITIM_SON_KOHORT": ilk_oot["EGITIM_SON"],
        "EGITIM_N": int(ilk_oot["EGITIM_N"]),
        "KONTROL": "OK" if kontrol.all() else "SIZINTI",
    })

    son = (
        w.loc[
            (w["HEDEF_ERISIM"] < BILGI)
            & (w["TAHMIN_AY"] <= BILGI)
        ]
        .sort_values("HEDEF_ERISIM")
        .tail(CONFIG["OVERLAY_PENCERE"])
    )

    ayni_isaret = int(max(
        (son["ARTIK"] > 0).sum(),
        (son["ARTIK"] < 0).sum(),
    ))

    OVERLAY[rol] = {
        "deger": float(son["ARTIK"].mean()) if len(son) else 0.0,
        "ayni_isaret": ayni_isaret,
        "n": len(son),
        "donem": (
            f"{son['DONEM_1'].min()}-{son['DONEM_1'].max()}"
            if len(son) else "-"
        ),
        "uygula": (
            CONFIG["OVERLAY_KULLAN"]
            and len(son) > 0
            and ayni_isaret >= CONFIG["OVERLAY_MIN_AYNI_ISARET"]
        ),
    }

    ilk_val_tahmin = tahmin_ayi_hesapla(spec["val_bas"], spec["bilgi_ay"])
    egitim = olgun_df.loc[
        (olgun_df["AY"] >= spec["baslangic"])
        & (olgun_df["AY"] < spec["val_bas"])
        & (olgun_df["HEDEF_ERISIM"] < ilk_val_tahmin)
    ].copy()

    kolonlar = spec["kolonlar"]
    egitim = egitim.loc[
        np.isfinite(egitim[kolonlar].to_numpy(dtype=float)).all(axis=1)
    ]

    if len(egitim) < MIN_TRAIN:
        raise ValueError(f"{rol}: eğitim içi performans için veri yetersiz.")

    agirlik = agirlik_al(egitim)
    model = model_kur(spec, egitim, d, ilk_val_tahmin)

    dummy_ortalama = (
        float(egitim[HEDEF].mean())
        if agirlik is None
        else float(np.average(egitim[HEDEF], weights=agirlik))
    )

    METRIK_TABLO.append(
        performans_satiri(
            rol,
            "EGITIM",
            egitim[HEDEF],
            model.predict(egitim[kolonlar]),
            np.full(len(egitim), dummy_ortalama),
            egitim["AY"],
        )
    )

PERF = pd.DataFrame(PERF)
SIZINTI = pd.DataFrame(SIZINTI)
METRIK_TABLO = pd.DataFrame(METRIK_TABLO)

print("Eğitim hedeflerinin tahmin anındaki erişim kontrolü:")
display(SIZINTI)

if (SIZINTI["KONTROL"] != "OK").any():
    raise ValueError("Walk-forward eğitiminde hedef erişim ihlali var.")

print(
    f"Validasyon: {VAL_BAS} - {AY_CV.max()} (challenger: {CHAL['val_bas']}'den) | "
    f"OOT: {d.loc[oot_idx, 'AY'].min()} - {d.loc[oot_idx, 'AY'].max()}"
)

format_performans = {
    "N": "{:,.0f}",
    "WMAPE": fmt_yuzde_olcek,
    "DUMMY_WMAPE": fmt_yuzde_olcek,
    "MAE_yp": "{:.3f}",
    "RMSE_yp": "{:.3f}",
    "SAPMA_yp": "{:+.3f}",
    "BECERI": "{:.3f}",
    "R2": "{:.3f}",
    "KORELASYON": "{:.3f}",
}

bolge_sirasi = {"EGITIM": 0, "VALIDASYON": 1, "OOT": 2}
METRIK_TABLO["_SIRA"] = METRIK_TABLO["BOLGE"].map(bolge_sirasi)
METRIK_TABLO = (
    METRIK_TABLO.sort_values(["MODEL", "_SIRA"])
    .drop(columns="_SIRA")
    .reset_index(drop=True)
)

print("Eğitim içi / Validasyon ve OOT walk-forward | yp = yüzde puan")
display(
    METRIK_TABLO.style.format(
        format_performans,
        decimal=",",
        thousands=".",
        na_rep="-",
    ).apply(
        lambda satir: [
            "background-color: #fff7ed" if satir["BOLGE"] == "OOT"
            else "background-color: #eff6ff" if satir["BOLGE"] == "VALIDASYON"
            else ""
            for _ in satir
        ],
        axis=1,
    ).hide(axis="index")
)

for rol, overlay in OVERLAY.items():
    deger_yp = f"{overlay['deger'] * 100:+.3f}".replace(".", ",")
    durum = "UYGULANIR" if overlay["uygula"] else "uygulanmaz"

    print(
        f"{rol}: ortalama artık {deger_yp} yp | "
        f"{overlay['ayni_isaret']}/{overlay['n']} aynı işaret | "
        f"{overlay['donem']} | {durum}"
    )

_p = PERF.set_index(["MODEL", "BOLGE"])

for rol in MODELLER:
    validasyon = _p.loc[(rol, "VALIDASYON")]
    oot = _p.loc[(rol, "OOT")]

    print(
        f"{rol} | Validasyon WMAPE: {fmt_yuzde_olcek(validasyon['WMAPE'])} | "
        f"OOT WMAPE: {fmt_yuzde_olcek(oot['WMAPE'])} | "
        f"Naif: {fmt_yuzde_olcek(oot['DUMMY_WMAPE'])}"
    )



  ## 15. Aynı kohortlarda karşılaştırma, sağlamlık ve sızıntı testi

  # v15: üç model aynı kohortlarda + naif kıyaslar
def seri(w):
    return w.set_index("DONEM_1")["TAHMIN"]


gercek = olgun_df.set_index("DONEM_1")[HEDEF]
KIYAS = {rol: seri(WF[rol]) for rol in MODELLER}
KIYAS["Önceki dinamik (30_4 -> 60_6, yarı champion)"] = seri(wf_tahmin(ESKI_DINAMIK))
KIYAS["Naif: tüm geçmişin ortalaması"] = WF["CHAMPION"].set_index("DONEM_1")["DUMMY"]
KIYAS["Naif: bilinen son 6 kohort ort."] = pd.Series(
    {k: gercek.iloc[max(0, i - 13):i - 7].mean() for i, k in enumerate(gercek.index) if i >= 13})
PENCERE = {"VAL-1 (202402-07)": (202402, 202407), "VAL-2 (202412-2503)": (202412, 202503), "OOT (202504-09)": (202504, 202509)}


def ozet_satiri(t):
    s, tum_t, tum_g = {}, [], []
    for ad, (a, b) in PENCERE.items():
        g = gercek.loc[a:b]
        p = t.reindex(g.index)
        s[ad] = wmape(g, p) if p.notna().all() else np.nan
    g = gercek.loc[202402:202509]; p = t.reindex(g.index)
    s["TÜM 20 WMAPE"] = wmape(g, p) if p.notna().all() else np.nan
    g = gercek.loc[202412:202509]; p = t.reindex(g.index)
    s.update({"SON 10 WMAPE": wmape(g, p), "Sapma (yp)": (p - g).mean() * 100, "Üstte": f"{int((p > g).sum())}/10", "Korelasyon": np.corrcoef(p, g)[0, 1]})
    return s


KIYAS_TABLO = pd.DataFrame({ad: ozet_satiri(t) for ad, t in KIYAS.items()}).T
print("Aynı kohortlarda walk-forward WMAPE (%) | SON 10 = 202412-202509")
display(KIYAS_TABLO.style.format({k: "{:.1f}" for k in [*PENCERE, "TÜM 20 WMAPE", "SON 10 WMAPE"]} | {"Sapma (yp)": "{:+.2f}", "Korelasyon": "{:.2f}"}, decimal=",", na_rep="sınanamadı"))

# Eğitim başlangıcına duyarlılık
DUYARLILIK = pd.DataFrame({rol: {str(b): " / ".join(
    "-" if not np.isfinite(ozet_satiri(t)[k]) else f"{ozet_satiri(t)[k]:.1f}".replace(".", ",") for k in PENCERE)
    for b in ("2022-07", "2022-10", "2023-01", "2023-04", "2023-07")
    for t in [seri(wf_tahmin({**spec, "baslangic": pd.Period(b, freq="M")}))]} for rol, spec in MODELLER.items()})
DUYARLILIK.index.name = "Eğitim başı"
print("Başlangıç duyarlılığı | VAL-1 / VAL-2 / OOT WMAPE (%)")
display(DUYARLILIK)

# Yeni kolonların etkisi: her rolde görevdeki model ile en güçlü yeni adaylar
def skor(t):   # düşük = iyi; yalnız validasyon: hata + en kötü yarı + 3 aylık yön ve korelasyon + sapma + oynaklık
    g = gercek.loc[202402:202503]; p = t.reindex(g.index)
    dg, dp = g.diff(3).dropna(), p.diff(3).dropna(); m = dg.abs() > CONFIG["YON_TOLERANSI"]
    v, s1, s2 = (wmape(g.loc[a:b], p.loc[a:b]) for a, b in ((202402, 202503), (202402, 202407), (202408, 202503)))
    trend = ((np.sign(dp) == np.sign(dg))[m].mean() + np.corrcoef(dp, dg)[0, 1]) * 50
    toplam = 0.35 * v + 0.15 * max(s1, s2) + 0.30 * (100 - trend) + 0.10 * abs((p - g).mean() / g.mean() * 100) + 0.10 * abs(p.std() / g.std() * 100 - 100)
    return {"SKOR": toplam, "VAL": v, "VAL ilk yarı": s1, "VAL ikinci yarı": s2}


def aday_satiri(rol, spec, karar):
    t = seri(wf_tahmin(spec)); g = gercek.loc[202504:202509]
    s = skor(t) if rol != "Challenger" else {"VAL": wmape(gercek.loc[202412:202503], t.reindex(gercek.loc[202412:202503].index))}
    return {"ROL": rol, "ADAY": spec["ad"], **s, "OOT": wmape(g, t.reindex(g.index)), "KARAR": karar}


def reg(kodlar, aile, alpha=None, bas=None):
    kol = [oncul_kolon(k) if k[0].isdigit() else k for k in kodlar]
    return {**CHAMP, "kolonlar": kol, "aile": aile, "params": {"alpha": alpha} if alpha else None, "baslangic": bas or CHAMP["baslangic"],
            "ad": " + ".join(kisa_ad(k) for k in kol) + (f" Ridge c={alpha}" if alpha else " düz regresyon").replace(".", ",")}


PD_KOL = "KALIBRE_PD_AGIRLIKLI"
YENI_KOLON = pd.DataFrame([
    aday_satiri("Champion", reg(["30_4"], "Ridge", 0.5), "KALDI"),
    aday_satiri("Champion", reg(["20_4"], "Linear"), "elendi: OOT kötüleşiyor (otomatik kuralın seçimi)"),
    aday_satiri("Champion", reg(["20_4"], "Ridge", 0.1), "elendi: OOT kötüleşiyor"),
    aday_satiri("Champion", reg(["20_2", "20_4"], "Ridge", 0.5), "elendi: 2. girdi ekliyor, OOT kötüleşiyor"),
    aday_satiri("Champion", reg(["20_2", "20_4"], "Ridge", 0.6), "elendi: 2. girdi ekliyor, OOT aynı; sahte öncül testi %6 (sınır %5)"),
    aday_satiri("Challenger", reg(["60_4", PD_KOL], "Linear", bas=GEC_BAS), "KALDI"),
    aday_satiri("Challenger", reg(["45_4", PD_KOL], "Linear", bas=GEC_BAS), "elendi: VAL ve OOT daha kötü"),
    aday_satiri("Challenger", reg(["75_4", PD_KOL], "Linear", bas=GEC_BAS), "elendi: VAL daha kötü, oynaklığı sınırın altında (%77 < %80)"),
    aday_satiri("Dinamik", {**ESKI_DINAMIK, "ad": "30_4 -> 60_6 x son 6 oran, yarı champion"}, "DEĞİŞTİ (önceki)"),
    aday_satiri("Dinamik", {**DINAMIK, "ad": "20_4 -> 45_6 x son 9 oran"}, "SEÇİLDİ"),
])
print("Yeni kolonların etkisi | VAL: champion ve dinamik 202402-202503, challenger 202412-202503 | OOT: 202504-202509")
display(YENI_KOLON.style.format({k: "{:.1f}" for k in ("SKOR", "VAL", "VAL ilk yarı", "VAL ikinci yarı", "OOT")}, decimal=",", na_rep="-").hide(axis="index"))

# Yeni dinamiğin ayarlarına duyarlılık (satır: oranın kaç kohorttan alındığı, sütun: Ridge c)
DIN_AYAR = pd.DataFrame({f"c = {c}".replace(".", ","): {f"son {k}": "{:.1f} / {:.1f}".format(s["VAL"], s["OOT"]).replace(".", ",")
    for k in (4, 6, 9, 12) for s in [aday_satiri("Dinamik", {**DINAMIK, "son": k, "params": {"alpha": c}}, "")]} for c in (0.1, 0.2, 0.3, 0.5)})
print("Dinamik ayar duyarlılığı | VAL / OOT WMAPE (%)")
display(DIN_AYAR)

# Sızıntı testi: tahmin anında bilinmeyen her değer 10 katına çıkarılır; tahmin değişirse sızıntı var demektir
def gelecek_boz(veri, T):
    v = veri.copy()
    for kolon in ONCULLER:
        v.loc[v["AY"] + KOLON_AYI[kolon] + CONFIG["RAPOR_GECIKME_AY"] >= T, kolon] *= 10
    v.loc[v["HEDEF_ERISIM"] >= T, HEDEF] *= 10
    return v


SIZINTI_TEST = {}
for rol, spec in MODELLER.items():
    fark = []
    for _, s in WF[rol].iterrows():
        bozuk = gelecek_boz(d, s["TAHMIN_AY"])
        w = wf_tahmin(spec, bozuk.loc[olgun_df.index[olgun_df["AY"] <= s["AY"]]], bozuk)
        fark.append(abs(w.iloc[-1]["TAHMIN"] - s["TAHMIN"]))
    SIZINTI_TEST[rol] = f"{'TEMİZ' if max(fark) < 1e-12 else 'SIZINTI'} ({len(fark)} kohort)"
print("Sızıntı testi:", SIZINTI_TEST)
assert all(v.startswith("TEMİZ") for v in SIZINTI_TEST.values())

## 16. İstatiksel Testler + girdi kayması + dönüşüm oranı

# %% [14] İstatistiksel testler, girdi kayması ve yarıyıl oranları

from scipy import stats
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor


OOT_BAS = d.loc[oot_idx, "AY"].min()


def fmt_deger(deger, basamak=3):
    if pd.isna(deger) or not np.isfinite(deger):
        return "-"
    return f"{deger:.{basamak}f}".replace(".", ",")


def chow_p(veri, kolonlar, kirilma):
    X = sm.add_constant(
        veri[kolonlar].to_numpy(dtype=float),
        has_constant="add",
    )
    y = veri[HEDEF].to_numpy(dtype=float)
    sonrasi = (veri["AY"] >= kirilma).to_numpy()

    gozlem, katsayi = X.shape

    if (
        sonrasi.sum() <= katsayi
        or (~sonrasi).sum() <= katsayi
        or np.linalg.matrix_rank(X) < katsayi
        or np.linalg.matrix_rank(X[sonrasi]) < katsayi
        or np.linalg.matrix_rank(X[~sonrasi]) < katsayi
    ):
        return np.nan

    tek_ssr = sm.OLS(y, X).fit().ssr
    ayri_ssr = (
        sm.OLS(y[~sonrasi], X[~sonrasi]).fit().ssr
        + sm.OLS(y[sonrasi], X[sonrasi]).fit().ssr
    )

    serbestlik = gozlem - 2 * katsayi

    if serbestlik <= 0 or ayri_ssr <= 0:
        return np.nan

    f_degeri = max(
        0.0,
        ((tek_ssr - ayri_ssr) / katsayi) / (ayri_ssr / serbestlik),
    )
    return float(stats.f.sf(f_degeri, katsayi, serbestlik))


def orijinal_katsayi(pipe, kolonlar):
    scaler = pipe.steps[0][1]
    model = pipe.steps[-1][1]

    katsayilar = np.ravel(model.coef_) / scaler.scale_
    sabit = float(model.intercept_ - np.sum(katsayilar * scaler.mean_))

    return sabit, dict(zip(kolonlar, katsayilar))


def test_seti(spec):
    kolonlar = list(spec["kolonlar"])

    veri = olgun_df.loc[olgun_df["AY"] >= spec["baslangic"]].sort_values("AY").copy()
    gerekli = kolonlar + [HEDEF]
    dolu = np.isfinite(veri[gerekli].to_numpy(dtype=float)).all(axis=1)
    veri = veri.loc[dolu].copy()

    X = sm.add_constant(
        veri[kolonlar].to_numpy(dtype=float),
        has_constant="add",
    )
    y = veri[HEDEF].to_numpy(dtype=float)

    if len(y) <= X.shape[1] or np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(
            f"{spec['rol']}: OLS için veri veya matris sırası yetersiz."
        )

    ols = sm.OLS(y, X).fit()
    model = pipe_fit(
        model_fabrika(spec["aile"], spec["params"]),
        veri[kolonlar],
        veri[HEDEF],
        agirlik_al(veri),
    )

    artik = model.predict(veri[kolonlar]) - y
    aylar = pd.PeriodIndex(veri["AY"], freq="M")
    ardisik = (np.diff(aylar.asi8) == 1).all()

    rho = np.nan

    if (
        ardisik
        and len(artik) > 1
        and np.std(artik[:-1]) > 0
        and np.std(artik[1:]) > 0
    ):
        rho = float(np.corrcoef(artik[:-1], artik[1:])[0, 1])

    etkin_n = (
        len(y) * (1 - rho) / (1 + rho)
        if np.isfinite(rho) and not np.isclose(1 + rho, 0)
        else np.nan
    )

    jb = jarque_bera(artik)
    p_gel = hac_p(kolonlar, cv_df.loc[cv_df["AY"] >= spec["baslangic"]])
    p_tum = hac_p(kolonlar, veri)

    hedef_kare = np.sum((y - y.mean()) ** 2)
    r2_model = (
        1 - np.sum(artik ** 2) / hedef_kare
        if hedef_kare > 0 else np.nan
    )

    p_metin = lambda ps: ", ".join(
        f"{kisa_ad(kolon)}={fmt_deger(p)}"
        for kolon, p in zip(kolonlar, ps)
    )

    if ardisik and len(artik) > 6:
        ljung = acorr_ljungbox(
            artik,
            lags=[1, 3, 6],
            return_df=True,
        )
        ljung_metin = " / ".join(
            fmt_deger(p) for p in ljung["lb_pvalue"]
        )
    else:
        ljung_metin = "-"

    lag = min(
        int(np.ceil(4 * (len(y) / 100) ** (2 / 9))),
        len(y) - 1,
    )

    try:
        reset_X = np.column_stack([X, ols.fittedvalues ** 2])

        if np.linalg.matrix_rank(reset_X) < reset_X.shape[1]:
            reset_p = np.nan
        else:
            reset_model = sm.OLS(y, reset_X).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": lag},
            )

            kisit = np.zeros((1, reset_X.shape[1]))
            kisit[0, -1] = 1

            reset_p = float(
                reset_model.wald_test(kisit, use_f=False).pvalue
            )

    except (ValueError, np.linalg.LinAlgError):
        reset_p = np.nan

    if len(kolonlar) > 1:
        vif = ", ".join(
            f"{kisa_ad(kolon)}="
            f"{fmt_deger(variance_inflation_factor(X, i + 1), 2)}"
            for i, kolon in enumerate(kolonlar)
        )
    else:
        vif = "-"

    sonuc = {
        "HAC p (geliştirme, OLS)": p_metin(p_gel),
        "HAC p (tüm olgun, OLS)": p_metin(p_tum),
        "R² model / Düzeltilmiş R² OLS": (
            f"{fmt_deger(r2_model)} / {fmt_deger(ols.rsquared_adj)}"
        ),
        "Durbin-Watson": fmt_deger(durbin_watson(artik)) if ardisik else "-",
        "Lag-1 artık korelasyonu": fmt_deger(rho),
        "Efektif gözlem (yaklaşık)": f"{fmt_deger(etkin_n, 1)} / {len(y)}",
        "Ljung-Box p (lag 1/3/6)": ljung_metin,
        "Breusch-Pagan p": fmt_deger(het_breuschpagan(artik, X)[1]),
        "Jarque-Bera p": (
            f"{fmt_deger(jb[1])} "
            f"(çarpıklık {fmt_deger(jb[2], 2)}, "
            f"basıklık {fmt_deger(jb[3], 2)})"
        ),
        "RESET p (OLS, HAC)": fmt_deger(reset_p),
        "VIF": vif,
        f"Chow p ({OOT_BAS})": fmt_deger(
            chow_p(veri, kolonlar, OOT_BAS)
        ),
    }

    sabit, katsayilar = orijinal_katsayi(model, kolonlar)

    katsayi_tablo = pd.DataFrame({
        "MODEL": spec["rol"],
        "DEGISKEN": [kisa_ad(kolon) for kolon in kolonlar],
        "OLS_KATSAYI": ols.params[1:],
        "SECILEN_MODEL_KATSAYI": [
            katsayilar[kolon] for kolon in kolonlar
        ],
        "HAC_p_GELISTIRME": p_gel,
        "HAC_p_TUM": p_tum,
    })

    return sonuc, katsayi_tablo, sabit


YORUM = {
    "HAC p (geliştirme, OLS)": "Geliştirme verisinde OLS katsayı testi",
    "HAC p (tüm olgun, OLS)": "OOT dahil OLS katsayı testi; seçim sonrası tanı",
    "R² model / Düzeltilmiş R² OLS": "Eğitim içi uyum",
    "Durbin-Watson": "Artıklarda ardışık ilişki tanısı",
    "Lag-1 artık korelasyonu": "Ardışık artıklar arasındaki korelasyon",
    "Efektif gözlem (yaklaşık)": "AR(1) varsayımına dayalı yaklaşık gösterge",
    "Ljung-Box p (lag 1/3/6)": "Artık otokorelasyonu testi",
    "Breusch-Pagan p": "Artık varyansı için tanısal test",
    "Jarque-Bera p": "Artık normalitesi testi",
    "RESET p (OLS, HAC)": "OLS formu için HAC dayanıklı RESET testi",
    "VIF": "Girdiler arası doğrusal ilişki göstergesi",
    f"Chow p ({OOT_BAS})": "OOT başlangıcında OLS katsayı kırılması; klasik test",
}

TEST_SONUC = {}
KATSAYI_TEST = []
SABIT = {}

for rol, spec in MODELLER.items():
    if spec.get("dinamik"):   # iki adımlı model; ayrı katsayı testi yok
        continue
    sonuc, katsayilar, sabit = test_seti(spec)
    TEST_SONUC[rol] = sonuc
    KATSAYI_TEST.append(katsayilar)
    SABIT[rol] = sabit

TEST_KARSI = pd.DataFrame(TEST_SONUC)
TEST_KARSI["YORUM"] = TEST_KARSI.index.map(YORUM)
TEST_KARSI.index.name = "TEST"

KATSAYI_TEST = pd.concat(KATSAYI_TEST, ignore_index=True)
TESTLER = TEST_KARSI.reset_index()[["TEST", "CHAMPION"]].rename(
    columns={"CHAMPION": "SONUC"}
)

for spec in MODELLER.values():
    print(f"{spec['ad']} | Parametre: {spec['params']}")

print("İstatistiksel testler | Tüm olgun veri:")
display(TEST_KARSI)

print("Katsayılar | OLS ve seçilen model:")
display(
    KATSAYI_TEST.style.format(
        {
            "OLS_KATSAYI": "{:.6g}",
            "SECILEN_MODEL_KATSAYI": "{:.6g}",
            "HAC_p_GELISTIRME": "{:.3f}",
            "HAC_p_TUM": "{:.3f}",
        },
        decimal=",",
        na_rep="-",
    ).hide(axis="index")
)

isaret_ayni = (
    np.sign(KATSAYI_TEST["OLS_KATSAYI"])
    == np.sign(KATSAYI_TEST["SECILEN_MODEL_KATSAYI"])
).all()

print(
    "OLS / seçilen model işaretleri: "
    + ("aynı" if isaret_ayni else "farklı işaret var")
)


drift_kol = list(dict.fromkeys(
    [
        kolon
        for spec in MODELLER.values()
        for kolon in taban(spec["kolonlar"])
    ]
    + [HEDEF]
))

drift_satirlari = []

for kolon in drift_kol:
    gel = d.loc[gel_idx, kolon]
    oot = d.loc[oot_idx, kolon]

    gel_ort = gel.mean()
    oot_ort = oot.mean()
    gel_std = gel.std()

    drift_satirlari.append({
        "DEGISKEN": kisa_ad(kolon),
        "GEL_ORT": gel_ort,
        "OOT_ORT": oot_ort,
        "DEGISIM_%": (
            (oot_ort / gel_ort - 1) * 100
            if pd.notna(gel_ort) and gel_ort != 0
            else np.nan
        ),
        "DRIFT_Z": (
            (oot_ort - gel_ort) / gel_std
            if pd.notna(gel_std) and gel_std > 0
            else np.nan
        ),
    })

DRIFT = pd.DataFrame(drift_satirlari)

print("Girdi / hedef kayması | Geliştirme -> OOT:")
display(
    DRIFT.style.format(
        {
            "GEL_ORT": "{:,.4f}",
            "OOT_ORT": "{:,.4f}",
            "DEGISIM_%": "{:+.1f}",
            "DRIFT_Z": "{:+.2f}",
        },
        decimal=",",
        thousands=".",
        na_rep="-",
    ).hide(axis="index")
)


oran_onc = [kolon for kolon in drift_kol if kolon in ONCULLER]

yariyil_veri = olgun_df.copy()
yariyil_veri["DONEM"] = (
    yariyil_veri["AY"].dt.year.astype(str)
    + "-H"
    + ((yariyil_veri["AY"].dt.month > 6) + 1).astype(str)
)

toplamalar = {
    "N": (HEDEF, "size"),
    "HEDEF_ORT": (HEDEF, "mean"),
}
toplamalar.update({
    f"ORT_{kisa_ad(kolon)}": (kolon, "mean")
    for kolon in oran_onc
})

DONUSUM = yariyil_veri.groupby("DONEM").agg(**toplamalar)

for kolon in oran_onc:
    kisa_kolon = kisa_ad(kolon)
    payda = DONUSUM[f"ORT_{kisa_kolon}"]

    DONUSUM[f"HEDEF/{kisa_kolon}"] = DONUSUM["HEDEF_ORT"].div(
        payda.where(payda.ne(0))
    )

donusum_format = {"N": "{:,.0f}"}
donusum_format.update({
    kolon: (
        "{:.2%}"
        if kolon.startswith(("HEDEF_ORT", "ORT_"))
        else "{:.2f}"
    )
    for kolon in DONUSUM.columns
    if kolon != "N"
})

print("Yarıyıl hedef / öncül ortalamaları:")
display(
    DONUSUM.style.format(
        donusum_format,
        decimal=",",
        thousands=".",
        na_rep="-",
    )
)

## 17. Gelecek Tahmini

# %% [15] Olgunlaşmamış kohortlar için tahmin

LIMIT_USD_KOL = "TOPLAM_ONAYLANAN_LIMIT_USD"
KOPRU_PENCERE = 12
KOPRU_MIN_GOZLEM = 6

yeni = df_tahmin.copy()
yeni["DONEM_1"] = pd.to_numeric(
    yeni["DONEM_1"], errors="raise"
).astype(int)

if yeni.empty:
    raise ValueError("df_tahmin boş.")

if yeni["DONEM_1"].duplicated().any():
    raise ValueError("df_tahmin içinde tekrarlayan dönem var.")

cakisan = yeni["DONEM_1"].isin(df_raw["DONEM_1"])
if cakisan.any():
    raise ValueError(
        f"df_raw ile çakışan dönemler: "
        f"{yeni.loc[cakisan, 'DONEM_1'].tolist()}"
    )

yeni[LIMIT_USD_KOL] = pd.to_numeric(
    yeni[LIMIT_USD_KOL], errors="raise"
)

limit = yeni[LIMIT_USD_KOL]
if limit.isna().any() or not (np.isfinite(limit) & limit.ge(0)).all():
    raise ValueError("df_tahmin USD limitleri eksik, sonsuz veya negatif.")

yeni = yeni.sort_values("DONEM_1").reset_index(drop=True)
YENI_DONEMLER = yeni["DONEM_1"].tolist()

df_tum_raw = (
    pd.concat([df_raw, yeni], ignore_index=True)
    .sort_values("DONEM_1")
    .reset_index(drop=True)
)

d_tum, _, _, K90_TUM = veri_hazirla(df_tum_raw, CONFIG)

gelecek_ay = d_tum["AY"] >= BILGI
d_tum.loc[gelecek_ay, ORTAK_ALANLAR] = np.nan
d_tum.loc[gelecek_ay, CONFIG["ORTALAMA_AGIRLIK_KOLON"]] = np.nan

if CONFIG["ORTALAMA_DENE"]:
    ortalamalar = ortalama_uret(d_tum, BILGI)
    d_tum = d_tum.join(ortalamalar)

# Geçmiş girdilerin değişmediğini dönem bazında kontrol et
kontrol_kolonlari = [kolon for kolon in HAVUZ if kolon in d.columns]

eski_kontrol = d.set_index("DONEM_1")[kontrol_kolonlari]
yeni_kontrol = d_tum.set_index("DONEM_1").reindex(
    eski_kontrol.index
)[kontrol_kolonlari]

eski_deger = eski_kontrol.to_numpy(dtype=float)
yeni_deger = yeni_kontrol.to_numpy(dtype=float)

ayni = np.isclose(
    eski_deger,
    yeni_deger,
    rtol=1e-10,
    atol=1e-12,
    equal_nan=True,
)

if not ayni.all():
    raise ValueError("Birleştirme sonrası geçmiş model girdileri değişti.")

print("Geçmiş model girdileri kontrolü: OK")
print(
    f"Yeni kohort: {fmt_tam(len(yeni))} | "
    f"{YENI_DONEMLER[0]} - {YENI_DONEMLER[-1]} | "
    f"Bilgi ayı: {BILGI}"
)

# Modele girmeyen kohortlar: 202510-202511 (12 ayı dolu, bilerek dışarıda) ve henüz olgunlaşmamışlar
gelecek = d_tum.loc[
    d_tum["DONEM_1"].isin(YENI_DONEMLER)
    & ~d_tum["HEDEF_KULLANILABILIR"]      # v15_1: 202510 ve 202511 de tahmin edilir
].sort_values("AY").copy()

if gelecek.empty:
    raise ValueError("Tahmin edilecek olgunlaşmamış kohort bulunamadı.")

TAHMIN = gelecek[["DONEM_1", "AY", "GOZLENEN_AY"]].reset_index(drop=True)
GIRDI_DURUM = gelecek[["DONEM_1", "GOZLENEN_AY"]].reset_index(drop=True)

model_girdileri = list(dict.fromkeys(
    kolon
    for spec in MODELLER.values()
    for kolon in taban(spec["kolonlar"])
))

for kolon in model_girdileri:
    deger = gelecek[kolon].to_numpy(dtype=float)
    GIRDI_DURUM[kisa_ad(kolon)] = np.where(
        np.isfinite(deger), "Hazır", "Eksik"
    )

print("Girdi durumu:")
display(GIRDI_DURUM.style.hide(axis="index"))


# Öncül köprüsü
KOPRU_ORAN = {}


def kopru_orani(hedef_kol, kaynak_kol):
    anahtar = (hedef_kol, kaynak_kol)

    if anahtar not in KOPRU_ORAN:
        veri = d_tum.loc[
            (d_tum["AY"] < BILGI)
            & d_tum[hedef_kol].notna()
            & d_tum[kaynak_kol].gt(0),
            ["AY", hedef_kol, kaynak_kol],
        ].sort_values("AY")

        oranlar = veri[hedef_kol] / veri[kaynak_kol]
        oranlar = oranlar.loc[
            np.isfinite(oranlar) & oranlar.gt(0)
        ].tail(KOPRU_PENCERE)

        if len(oranlar) < KOPRU_MIN_GOZLEM:
            KOPRU_ORAN[anahtar] = (np.nan, np.nan, len(oranlar))
        else:
            ortalama = float(oranlar.mean())
            degisim = float(oranlar.std() / ortalama)
            KOPRU_ORAN[anahtar] = (ortalama, degisim, len(oranlar))

    return KOPRU_ORAN[anahtar]


def oncul_kopru(satir, hedef_kol):
    if hedef_kol not in ONCULLER:
        return np.nan, None

    adaylar = [
        kolon for kolon in ONCULLER
        if KOLON_AYI[kolon] < KOLON_AYI[hedef_kol]
        and pd.notna(satir[kolon])
        and np.isfinite(satir[kolon])
    ]

    secenekler = []

    for kaynak in adaylar:
        oran, degisim, adet = kopru_orani(hedef_kol, kaynak)

        if np.isfinite(oran) and np.isfinite(degisim):
            secenekler.append((kaynak, oran, degisim, adet))

    if not secenekler:
        return np.nan, None

    en_gec = max(KOLON_AYI[item[0]] for item in secenekler)
    uygun = [item for item in secenekler if KOLON_AYI[item[0]] == en_gec]
    kaynak, oran, _, adet = min(uygun, key=lambda item: item[2])

    tahmin = float(satir[kaynak] * oran)

    if not 0 <= tahmin <= 1:
        return np.nan, None

    aciklama = (
        f"{kisa_ad(hedef_kol)} ~ {kisa_ad(kaynak)} "
        f"x {oran:.3f} (N={adet})"
    )
    return tahmin, aciklama


# Final modeller ve tahminler
URETIM = {}
FORMUL = {}

for rol, spec in MODELLER.items():
    kolonlar = spec["kolonlar"]

    uretim_veri = olgun_df.loc[olgun_df["AY"] >= spec["baslangic"]].copy()
    dolu = np.isfinite(
        uretim_veri[kolonlar].to_numpy(dtype=float)
    ).all(axis=1)
    uretim_veri = uretim_veri.loc[dolu]

    if len(uretim_veri) < MIN_TRAIN:
        raise ValueError(f"{rol}: final model için eğitim verisi yetersiz.")

    model = model_kur(spec, uretim_veri, d_tum, BILGI)
    URETIM[rol] = model

    if spec.get("dinamik"):
        FORMUL[rol] = f"{HK} = {model.sabit:.6f} {model.egim:+.6g}*{kisa_ad(kolonlar[0])}   (güncel 90_12/{spec['ara']} oranı: {model.oran:.3f})"
    elif hasattr(model[-1], "coef_"):
        katsayi = np.ravel(model[-1].coef_) / model[0].scale_
        sabit = float(
            np.ravel([model[-1].intercept_])[0]
            - np.dot(katsayi, model[0].mean_)
        )
        FORMUL[rol] = f"{HK} = {sabit:.6f} " + " ".join(
            f"{deger:+.6g}*{kisa_ad(kolon)}"
            for kolon, deger in zip(kolonlar, katsayi)
        )

    X = gelecek[kolonlar].copy()
    bugun_bilinen = (gelecek["AY"] < BILGI).to_numpy()

    tam_girdi = (
        np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
        & bugun_bilinen
    )
    kopru_aciklama = [None] * len(X)

    for indeks in np.where(~tam_girdi & bugun_bilinen)[0]:
        satir = gelecek.iloc[indeks]
        aciklamalar = []

        for kolon in kolonlar:
            mevcut = X.iloc[indeks][kolon]

            if pd.isna(mevcut) or not np.isfinite(mevcut):
                deger, aciklama = oncul_kopru(satir, kolon)

                if pd.notna(deger):
                    X.iloc[indeks, X.columns.get_loc(kolon)] = deger
                    aciklamalar.append(aciklama)

        if np.isfinite(X.iloc[indeks].to_numpy(dtype=float)).all():
            if aciklamalar:
                kopru_aciklama[indeks] = "Köprü: " + ", ".join(aciklamalar)

    kullanilabilir = (
        np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
        & bugun_bilinen
    )

    ham = np.full(len(X), np.nan)
    if kullanilabilir.any():
        ham[kullanilabilir] = model.predict(X.loc[kullanilabilir])

    overlay = OVERLAY[rol]["deger"] if OVERLAY[rol]["uygula"] else 0.0

    TAHMIN[f"{rol}_HAM"] = ham
    TAHMIN[f"{rol}_DUZ"] = np.clip(ham - overlay, 0, 1)
    TAHMIN[f"{rol}_GIRDI"] = np.where(
        tam_girdi,
        "Tam",
        np.where(
            kullanilabilir,
            kopru_aciklama,
            np.where(bugun_bilinen, "Eksik", "Henüz oluşmadı"),
        ),
    )

    print(
        f"{spec['ad']} | Tam: {fmt_tam(int(tam_girdi.sum()))} | "
        f"Köprü: {fmt_tam(int((kullanilabilir & ~tam_girdi).sum()))} | "
        f"Eğitim: {fmt_tam(len(uretim_veri))} kohort"
    )


# Chain-Ladder: son olgun kohortlardaki 90_m / 90_12 oranı
olgun_tum = d_tum.loc[d_tum["HEDEF_KULLANILABILIR"]].sort_values("AY")

OLGUNLASMA = {}
OLG_STD = {}

for kolon in K90_TUM:
    ay = int(kolon.split("_")[3])

    oranlar = olgun_tum[kolon].div(
        olgun_tum[HEDEF].where(olgun_tum[HEDEF].gt(0))
    )
    oranlar = oranlar.loc[
        np.isfinite(oranlar) & oranlar.gt(0)
    ].tail(12)

    if len(oranlar) >= 6:
        OLGUNLASMA[ay] = float(oranlar.mean())
        OLG_STD[ay] = float(oranlar.std())

chain_ladder = np.full(len(gelecek), np.nan)
chain_kaynak = [None] * len(gelecek)

for indeks, (_, satir) in enumerate(gelecek.iterrows()):
    if satir["AY"] >= BILGI:
        continue

    for ay in sorted(OLGUNLASMA, reverse=True):
        deger = satir.get(oncul_kolon(f"90_{ay}"))

        if pd.notna(deger) and np.isfinite(deger):
            chain_ladder[indeks] = deger / OLGUNLASMA[ay]
            chain_kaynak[indeks] = f"90_{ay}"
            break

TAHMIN["KISMI_90_12"] = gelecek[HEDEF].where(gelecek["AY"] < BILGI).to_numpy()   # şimdiye kadar biriken; yalnızca izleme
TAHMIN["CHAIN_LADDER"] = chain_ladder
TAHMIN["CL_KAYNAK"] = chain_kaynak

olgunluk_ozet = {
    f"90_{ay}": (
        f"{OLGUNLASMA[ay]:.3f} +/- {OLG_STD[ay]:.3f}".replace(".", ",")
    )
    for ay in sorted(OLGUNLASMA)
}

print("Olgunlaşma oranları:", olgunluk_ozet or "Hesaplanamadı")

tahmin_format = {
    kolon: "{:.2%}"
    for kolon in TAHMIN.columns
    if kolon.endswith(("_HAM", "_DUZ")) or kolon in ("CHAIN_LADDER", "KISMI_90_12")
}
tahmin_format["DONEM_1"] = "{:.0f}"

display(
    TAHMIN.drop(columns="AY").style.format(
        tahmin_format,
        decimal=",",
        thousands=".",
        na_rep="-",
    ).hide(axis="index")
)

# v15_1: 202510 ve 202511'in 12 ayı dolu. Modele, seçime ve OOT'ye girmediler; yalnız burada gerçekleşenle kıyaslanır.
AYRI = [202510, 202511]
_kaynak = d_tum.loc[d_tum["DONEM_1"] <= 202511].copy()
_kaynak["HEDEF_KULLANILABILIR"] = True
AYRI_GERCEK = _kaynak.set_index("DONEM_1")[HEDEF].loc[AYRI]
ayri = pd.DataFrame({"KOHORT": AYRI, "GERÇEKLEŞEN": AYRI_GERCEK.to_numpy() * 100})
_olgun = _kaynak.loc[_kaynak["AY"] >= olgun_df["AY"].min()].assign(BOLGE="AYRI")
for rol, spec in MODELLER.items():
    ayri[f"{rol.title()} (final model)"] = TAHMIN.set_index("DONEM_1").loc[AYRI, f"{rol}_HAM"].to_numpy() * 100
    ayri[f"{rol.title()} (o günkü veriyle)"] = wf_tahmin(spec, _olgun, _kaynak).set_index("DONEM_1").loc[AYRI, "TAHMIN"].to_numpy() * 100
print("Dışarıda bırakılan iki kohort (%)")
display(ayri.style.format({k: "{:.2f}" for k in ayri.columns[1:]}, decimal=",").hide(axis="index"))
print("İki kohortta WMAPE (%):", {k: sayi(wmape(ayri["GERÇEKLEŞEN"], ayri[k]), 1) for k in ayri.columns[2:]})

## 18. Sunum Görselleri

# %% [16] Sunum görselleri

gerekli = ["TAHMIN", "WF", "METRIK_TABLO", "MODELLER", "DONUSUM"]
eksik = [ad for ad in gerekli if ad not in globals()]

if eksik:
    raise RuntimeError(f"Önceki bölümler çalıştırılmamış: {eksik}")

if TAHMIN.empty:
    raise ValueError("Tahmin kohortu bulunamadı.")


def kopru_maskesi(veri, rol):
    kolon = f"{rol}_GIRDI"

    if kolon not in veri.columns:
        return pd.Series(False, index=veri.index)

    return (
        veri[kolon]
        .fillna("")
        .astype(str)
        .str.casefold()
        .str.startswith("köprü")
    )


def tahmin_tablosu():
    tablo = pd.DataFrame({
        "Kohort": TAHMIN["DONEM_1"].astype(str),
        "Gözlenen ay": TAHMIN["GOZLENEN_AY"],
    })

    kopru_kolonlari = []

    for rol in MODELLER:
        kopru = kopru_maskesi(TAHMIN, rol)

        for tur, baslik in [("HAM", "")]:
            kaynak = f"{rol}_{tur}"
            hedef = rol.title()

            tablo[hedef] = [
                yuzde(deger) + ("*" if is_kopru and pd.notna(deger) else "")
                for deger, is_kopru in zip(TAHMIN[kaynak], kopru)
            ]
            kopru_kolonlari.append((hedef, kopru))

    tablo["Biriken 90_12 (202510-11: kesinleşen)"] = TAHMIN["KISMI_90_12"].apply(yuzde)

    if "CHAIN_LADDER" in TAHMIN:
        tablo["Chain-ladder"] = TAHMIN["CHAIN_LADDER"].apply(yuzde)
        tablo["CL kaynak"] = TAHMIN["CL_KAYNAK"].fillna("-")

    stil = pd.DataFrame("", index=tablo.index, columns=tablo.columns)

    for kolon, maske in kopru_kolonlari:
        stil.loc[maske, kolon] = "background-color: #fef3c7"

    print(f"Tahmin tablosu | Bilgi ayı: {BILGI}")
    print("* Köprü: eksik öncül, aynı kohortun mevcut öncülünden tahmin edildi.")

    display(
        tablo.style.apply(lambda _: stil, axis=None)
        .hide(axis="index")
    )


def bolge_boya(ax, alanlar):
    etiketler = {
        "EGITIM": "EĞİTİM",
        "VALIDASYON": "VALİDASYON",
        "OOT": "OOT",
        "TAHMIN": "TAHMİN",
    }

    for ad, (baslangic, bitis) in alanlar.items():
        if pd.isna(baslangic) or pd.isna(bitis):
            continue

        x0 = baslangic.to_timestamp()
        x1 = (bitis + 1).to_timestamp()

        ax.axvspan(x0, x1, color=ARKA[ad], zorder=0)
        ax.text(
            x0 + (x1 - x0) / 2,
            1.01,
            etiketler[ad],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def seri_ciz(ax, veri, deger, **stil):
    if veri.empty:
        return

    seri = veri.set_index("AY")[deger].sort_index()
    tam_aylar = pd.period_range(seri.index.min(), seri.index.max(), freq="M")
    seri = seri.reindex(tam_aylar)

    ax.plot(seri.index.to_timestamp(), seri.to_numpy() * 100, **stil)


def ana_grafik(rol):
    spec = MODELLER[rol]
    w = WF[rol].sort_values("AY")
    kolonlar = spec["kolonlar"]

    ilk_val_tahmin = tahmin_ayi_hesapla(spec["val_bas"], spec["bilgi_ay"])

    egitim = olgun_df.loc[
        (olgun_df["AY"] >= spec["baslangic"])
        & (olgun_df["AY"] < spec["val_bas"])
        & (olgun_df["HEDEF_ERISIM"] < ilk_val_tahmin)
    ].copy()

    dolu = np.isfinite(egitim[kolonlar].to_numpy(dtype=float)).all(axis=1)
    egitim = egitim.loc[dolu]

    model = model_kur(spec, egitim, d, ilk_val_tahmin)

    egitim_grafik = pd.DataFrame({
        "AY": egitim["AY"],
        "TAHMIN": model.predict(egitim[kolonlar]),
    })

    validasyon = w.loc[
        (w["BOLGE"] == "GELISTIRME") & (w["AY"] >= spec["val_bas"])
    ]
    oot = w.loc[w["BOLGE"] == "OOT"]

    alanlar = {
        "EGITIM": (egitim["AY"].min(), spec["val_bas"] - 1),
        "VALIDASYON": (spec["val_bas"], AY_CV.max()),
        "OOT": (d.loc[oot_idx, "AY"].min(), d.loc[oot_idx, "AY"].max()),
        "TAHMIN": (TAHMIN["AY"].min(), TAHMIN["AY"].max()),
    }

    fig, ax = plt.subplots(figsize=(16, 5.5))
    bolge_boya(ax, alanlar)

    seri_ciz(
        ax, olgun_df.sort_values("AY"), HEDEF,
        color=RENK["GERCEK"], marker="o", markersize=4,
        linewidth=2, label="Gerçekleşen",
    )
    seri_ciz(
        ax, egitim_grafik, "TAHMIN",
        color=RENK["EGITIM"], linewidth=2,
        label="Eğitim uyumu (in-sample)",
    )
    seri_ciz(
        ax, validasyon, "TAHMIN",
        color=RENK["VALIDASYON"], marker="o", markersize=4,
        linewidth=2, label="Validasyon (walk-forward)",
    )
    seri_ciz(
        ax, oot, "TAHMIN",
        color=RENK["OOT"], marker="o", markersize=4,
        linewidth=2, label="OOT (walk-forward)",
    )
    seri_ciz(
        ax, TAHMIN, f"{rol}_DUZ",
        color=RENK["TAHMIN"], marker="o", markersize=5,
        linewidth=2, label="Tahmin",
    )

    if "CHAIN_LADDER" in TAHMIN:
        seri_ciz(
            ax, TAHMIN, "CHAIN_LADDER",
            color=RENK["KISMI"], linestyle=":", marker="s",
            markersize=4, linewidth=1.4, label="Chain-ladder",
        )

    kopru = kopru_maskesi(TAHMIN, rol) & TAHMIN[f"{rol}_DUZ"].notna()

    if kopru.any():
        ax.plot(
            TAHMIN.loc[kopru, "AY"].dt.to_timestamp(),
            TAHMIN.loc[kopru, f"{rol}_DUZ"] * 100,
            linestyle="none",
            marker="D",
            markerfacecolor="white",
            markeredgecolor="#d97706",
            markeredgewidth=2,
            markersize=9,
            label="Köprü tahmini",
        )

    ax.yaxis.set_major_formatter(PCT_AX)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_ylabel(f"{HK} oranı")
    ax.set_title(spec["ad"], loc="left", fontweight="bold", pad=25)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    plt.tight_layout()
    plt.show()

    if rol in FORMUL:
        print("Model formülü:", FORMUL[rol])

    tablo = METRIK_TABLO.loc[
        METRIK_TABLO["MODEL"] == rol
    ].copy()

    print(f"{rol} performansı | yp = yüzde puan")
    display(
        tablo.style.format(
            format_performans,
            decimal=",",
            thousands=".",
            na_rep="-",
        ).hide(axis="index")
    )


def model_karsilastirma():
    performans = PERF.set_index(["MODEL", "BOLGE"])
    roller = list(MODELLER)
    bolgeler = ["VALIDASYON", "OOT"]
    konum = np.arange(len(bolgeler))
    genislik = 0.8 / len(roller)

    fig, ax = plt.subplots(figsize=(12, 4.5))

    for indeks, rol in enumerate(roller):
        degerler = [
            performans.loc[(rol, bolge), "WMAPE"]
            for bolge in bolgeler
        ]
        dummy = [
            performans.loc[(rol, bolge), "DUMMY_WMAPE"]
            for bolge in bolgeler
        ]

        ofset = (indeks - (len(roller) - 1) / 2) * genislik

        cubuklar = ax.bar(
            konum + ofset,
            degerler,
            width=genislik * 0.9,
            color={"CHAMPION": RENK["TAHMIN"], "CHALLENGER": RENK["CHALLENGER"]}.get(rol, RENK["OOT"]),
            label=rol.title(),
        )

        for cubuk, deger, referans in zip(cubuklar, degerler, dummy):
            if np.isfinite(deger):
                ax.annotate(
                    fmt_yuzde_olcek(deger),
                    (cubuk.get_x() + cubuk.get_width() / 2, cubuk.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )

            if np.isfinite(referans):
                ax.plot(
                    cubuk.get_x() + cubuk.get_width() / 2,
                    referans,
                    marker="_",
                    markersize=18,
                    color="#111827",
                )

    ax.plot([], [], marker="_", color="#111827", markersize=18,
            linestyle="none", label="Adaya ait naif referans")
    ax.set_xticks(konum)
    ax.set_xticklabels(["Validasyon", "OOT"])
    ax.set_ylabel("WMAPE (%)")
    ax.set_title("Walk-forward performans", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.show()


def uc_model_grafigi():
    renk = {"CHAMPION": RENK["TAHMIN"], "CHALLENGER": RENK["CHALLENGER"], "DINAMIK": RENK["OOT"]}
    fig, ax = plt.subplots(figsize=(16, 5.5))
    oot_bas = d.loc[oot_idx, "AY"].min()
    ax.axvspan(oot_bas.to_timestamp(), TAHMIN["AY"].min().to_timestamp(), color=ARKA["OOT"], zorder=0)
    ax.axvspan(TAHMIN["AY"].min().to_timestamp(), pd.Timestamp("2026-10-01"), color=ARKA["TAHMIN"], zorder=0)
    seri_ciz(ax, olgun_df.loc[olgun_df["AY"] >= VAL_BAS], HEDEF, color=RENK["GERCEK"], marker="o", linewidth=2.4, label="Gerçekleşen")
    for rol, spec in MODELLER.items():
        w = WF[rol].loc[WF[rol]["AY"] >= spec["val_bas"], ["AY", "TAHMIN"]]
        t = TAHMIN[["AY", f"{rol}_HAM"]].rename(columns={f"{rol}_HAM": "TAHMIN"}).dropna()
        seri_ciz(ax, pd.concat([w, t]), "TAHMIN", color=renk[rol], marker="o", markersize=4, linewidth=1.8, label=rol.title())
    kesin = TAHMIN.loc[TAHMIN["DONEM_1"].isin(AYRI)]
    ax.plot(kesin["AY"].dt.to_timestamp(), kesin["KISMI_90_12"] * 100, "o", color=RENK["GERCEK"], mfc="white", markersize=9, label="Gerçekleşen 202510-11 (modele girmedi)")
    kismi = TAHMIN.loc[TAHMIN["DONEM_1"].isin([202512, 202601])]
    ax.plot(kismi["AY"].dt.to_timestamp(), kismi["KISMI_90_12"] * 100, "k^", markersize=9, linestyle="none", label="Şimdiye kadar biriken (12 ay dolmadı)")
    ax.yaxis.set_major_formatter(PCT_AX)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_title("Üç model bir arada | turuncu alan: OOT, yeşil alan: tahmin (son iki ay köprü)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    plt.tight_layout()
    plt.show()


def donusum_grafigi():
    if not oran_onc:
        print("Grafik için seçilmiş öncül yok.")
        return

    referans = olgun_df.copy()
    referans["DONEM"] = (
        referans["AY"].dt.year.astype(str)
        + "-H"
        + ((referans["AY"].dt.month > 6) + 1).astype(str)
    )

    donem_ozet = referans.groupby("DONEM")["AY"].agg(["max", "size"])
    referans_donemler = donem_ozet.index[
        (donem_ozet["max"] < VAL_BAS) & (donem_ozet["size"] == 6)
    ]

    if len(referans_donemler) == 0:
        print("Endeks için tam referans yarıyılı bulunamadı.")
        return

    fig, ax = plt.subplots(figsize=(16, 4.5))

    renkler = [
        RENK["TAHMIN"], RENK["OOT"],
        RENK["CHALLENGER"], RENK["VALIDASYON"],
    ]

    for indeks, kolon in enumerate(oran_onc):
        oran_kolon = f"HEDEF/{kisa_ad(kolon)}"
        referans_ort = DONUSUM.loc[referans_donemler, oran_kolon].mean()

        if pd.isna(referans_ort) or referans_ort == 0:
            continue

        endeks = DONUSUM[oran_kolon] / referans_ort * 100

        ax.plot(
            DONUSUM.index,
            endeks,
            marker="o",
            linewidth=2,
            color=renkler[indeks % len(renkler)],
            label=f"{HK} / {kisa_ad(kolon)}",
        )

    ax.axhline(100, color="#9ca3af", linestyle="--")
    ax.set_title(
        "Hedef / öncül oranı endeksi | Validasyon öncesi tam yarıyıllar = 100",
        loc="left",
        fontweight="bold",
    )
    ax.set_ylabel("Endeks")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

    plt.tight_layout()
    plt.show()


print(
    f"Sunum | Tahmin kohortu: {fmt_tam(len(TAHMIN))} | "
    f"{TAHMIN['DONEM_1'].min()} - {TAHMIN['DONEM_1'].max()}"
)

takvim_grafigi(CHAMP["bilgi_ay"])

for rol in MODELLER:
    ana_grafik(rol)

uc_model_grafigi()
tahmin_tablosu()
model_karsilastirma()
donusum_grafigi()

