## 2. Model ve Tahmin Verisini Ayır


import numpy as np
import pandas as pd

ILK_KOHORT = 202101
SON_MODEL_KOHORT = 202511    # v16: hedefi 12 ayı dolmuş son kohort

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

    # Dönemler
    "GELISTIRME_ARALIK": (202101, 202505),
    "OOT_ARALIK": (202506, 202511),
    # Validasyon pencereleri: faiz artışı / yüksek faiz / faiz inişi. Model seçimi yalnız bunlara bakar.
    "PENCERELER": {"V1": (202210, 202312), "V2": (202401, 202409), "V3": (202410, 202505)},

    # Olgunlaşma
    "BILGI_AYI": "2026-12",
    "HEDEF_OLGUNLASMA_AY": 12,
    "RAPOR_GECIKME_AY": 0,
    "MIN_TRAIN": 9,

    # Karar skoru (düşük iyi, bütün parçalar yüzde): trendin payı 0,30
    "AGIRLIK": {"WMAPE": 0.35, "EN_KOTU": 0.15, "TREND_KAYBI": 0.30, "MUTLAK_SAPMA": 0.10, "OYNAKLIK_FARKI": 0.10},
    "EN_KOTU_MAX": 15.0,          # en kötü validasyon penceresinin WMAPE sınırı
    "PARCA_KOTU_MAX": 20.0,       # modelin her parçası tek başına da en kötü pencerede bu sınırı aşmamalı
    "YON_TOLERANSI": 0.0005,      # 0,05 puandan küçük 3 aylık değişim "yatay" sayılır

    # Makro girdi
    "FAIZ_PENCERE": (9, 12),      # politika faizinin son 9 ve 12 aylık değişiminin ortalaması

    "LIMIT_KOLON": LIMIT_USD,
    "LIMIT_PAYDA_KOLON": "BASVURU_ADEDI",
    "ORTALAMA_AGIRLIK_KOLON": LIMIT_USD,
    "TUFE_KOLON": None,
    "SAMPLE_WEIGHT_KOLON": None,
    "TREND_ORIJIN": "2021-01",
    "EK_BASVURU_ALANLARI": [],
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
]
YENI_KODLAR = ["45_2", "20_3", "45_3", "20_4", "45_4", "75_4", "45_5", "45_6"]      # Aralık 2026'da eklendi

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
    ("Eğitim", "2021-01'den itibaren, her tahminde genişler; yalnız o gün hedefi bilinen kohortlar"),
    ("Validasyon", "2022-10 – 2025-05 (32 kohort, 1 aylık adım, 3 pencere)"),
    ("OOT", "2025-06 – 2025-11 (6 kohort, skora girmez; yalnız veto için bakılır)"),
    ("Bilgi ayı", CONFIG["BILGI_AYI"]),
    ("Karar skoru", "0,35 WMAPE + 0,15 en kötü pencere + 0,30 trend kaybı + 0,10 |sapma| + 0,10 oynaklık farkı"),
], columns=["Başlık", "Değer"])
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
    d["HEDEF_KULLANILABILIR"] = ( (d["HEDEF_ERISIM"] < bilgi) & gecerli_hedef)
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


tum = pd.concat([df_raw, df_tahmin], ignore_index=True)     # v16: olgunlaşmamış kohortlar da aynı tabloda
d, HEDEF, ONCULLER, K90 = veri_hazirla(tum, CONFIG)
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


## 6. Makro Veri: Politika Faizi

Kaynak: TCMB, 1 hafta vadeli repo faizi (ay sonu değeri). Karar aynı gün açıklandığı için tahmin anında bilinir. Kohortun `b`. ayı sonunda bakılan değer: **faizin son 9 ve 12 ayda kaç puan değiştiği (iki değişimin ortalaması)**.



FAIZ_KARAR = {
    "2020-01": 11.25, "2020-02": 10.75, "2020-03": 9.75, "2020-04": 8.75, "2020-05": 8.25, "2020-09": 10.25,
    "2020-11": 15, "2020-12": 17, "2021-03": 19, "2021-09": 18, "2021-10": 16, "2021-11": 15, "2021-12": 14,
    "2022-08": 13, "2022-09": 12, "2022-10": 10.5, "2022-11": 9, "2023-02": 8.5, "2023-06": 15, "2023-07": 17.5,
    "2023-08": 25, "2023-09": 30, "2023-10": 35, "2023-11": 40, "2023-12": 42.5, "2024-01": 45, "2024-03": 50,
    "2024-12": 47.5, "2025-01": 45, "2025-03": 42.5, "2025-04": 46, "2025-07": 43, "2025-09": 40.5,
    "2025-10": 39.5, "2025-12": 38, "2026-01": 37, "2026-10": 36,
}
FAIZ = pd.Series({pd.Period(ay, "M"): float(oran) for ay, oran in FAIZ_KARAR.items()})
FAIZ = FAIZ.reindex(pd.period_range("2020-01", BILGI - 1, freq="M")).ffill()


def faiz_degisimi(aylar, bilgi_ay, faiz=None):
    """Her kohort için: (kohort + bilgi_ay) sonundaki faizin 9 ve 12 ay öncesine göre ortalama değişimi (puan)."""
    faiz = FAIZ if faiz is None else faiz
    dizi = faiz.to_numpy()
    son = pd.PeriodIndex(aylar, freq="M").asi8 + bilgi_ay - faiz.index[0].ordinal
    faiz_w = lambda w: dizi[np.clip(son - w, 0, len(dizi) - 1)]
    degisim = faiz_w(0) - np.mean([faiz_w(w) for w in CONFIG["FAIZ_PENCERE"]], axis=0)
    return np.where(son < len(dizi), degisim, np.nan)          # henüz yaşanmamış ay: bilinmiyor


# Neden faiz? 30_4'ün 90_12'ye dönüşme oranı faizle birlikte yükselip iniyor.
olgun = d["HEDEF_KULLANILABILIR"]
oran = d.loc[olgun, HEDEF] / d.loc[olgun, oncul_kolon("30_4")]
fark = faiz_degisimi(d.loc[olgun, "AY"], 4)
x_ay = d.loc[olgun, "AY"].dt.to_timestamp()

fig, eksen = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
eksen[0].plot(x_ay, oran, color=RENK["GERCEK"], lw=2)
eksen[0].set_title("Dönüşüm oranı: 90_12 / 30_4", loc="left", fontweight="bold")
eksen[1].bar(x_ay, fark, width=25, color=np.where(fark >= 0, "#ea580c", "#2563eb"))
eksen[1].set_title("Politika faizinin son 9-12 aylık değişimi (puan, kohortun 4. ayında bilinen)", loc="left", fontweight="bold")
for e in eksen:
    e.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
print("Korelasyon (dönüşüm oranı, faiz değişimi):", sayi(np.corrcoef(oran, fark)[0, 1]))



## 7. Model Yapıları ve Walk-Forward Motoru

İki yapı taşı var:

* **Ridge:** `90_12 = sabit + katsayı × öncül`. Ceza `c`, katsayıyı küçültür (tek girdide 1/(1+c) katı); aşırı uyumu azaltır.
* **Faizli dönüşüm:** `90_12 = öncül × exp(a + g × faiz değişimi)`. Faiz artınca gecikenlerin daha büyük kısmı 90+ olur.

Bir model bu parçaların basit ortalamasıdır. Tahmin anı `T = kohort + bilgi ayı + 1`; eğitimde yalnız hedefi `T` ayından önce tamamlanmış kohortlar vardır.



ON = lambda kod: oncul_kolon(kod) if kod in ONCU_KODLARI else kod
KOLON_AYI = {oncul_kolon(kod): oncul_ay(kod) for kod in ONCU_KODLARI}
MIN_TRAIN = CONFIG["MIN_TRAIN"]


def bilgi_ayi(parcalar):
    return max(KOLON_AYI.get(ON(g), 0) for _, girdiler, _ in parcalar for g in girdiler)


def ridge_katsayi(X, y, c):
    """Ölçeklenmiş ridge; ceza = c x gözlem sayısı. Ham ölçekte sabit ve katsayıları döndürür."""
    ort, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std > 0, std, 1)
    Z = (X - ort) / std
    k = np.linalg.solve(Z.T @ Z + (c * len(y) + 1e-10) * np.eye(Z.shape[1]), Z.T @ (y - y.mean())) / std
    return y.mean() - ort @ k, k


def hazirla(parcalar, veri, b, faiz=None):
    """Her parça için (X, çarpan, c). Dönüşüm modellerinde çarpan = öncül, X = faiz değişimi."""
    hazir = []
    for tur, girdiler, c in parcalar:
        if tur == "ridge":
            hazir.append((veri[[ON(g) for g in girdiler]].to_numpy(float), None, c))
        else:
            fark = faiz_degisimi(veri["AY"], b, faiz) if tur == "faizli" else np.zeros(len(veri))
            hazir.append((fark[:, None], veri[ON(girdiler[0])].to_numpy(float), c))
    return hazir


def parca_katsayi(X, carpan, c, y, egitim):
    hedef = y[egitim] if carpan is None else np.log(y[egitim] / carpan[egitim])
    return ridge_katsayi(X[egitim], hedef, c)


def tahmin_et(hazir, y, egitim, satir):
    """Parçaları 'egitim' satırlarıyla kurar, 'satir' satırlarını tahmin eder, parçaların ortalamasını alır."""
    sonuc = []
    for X, carpan, c in hazir:
        sabit, k = parca_katsayi(X, carpan, c, y, egitim)
        dogrusal = sabit + X[satir] @ k
        sonuc.append(dogrusal if carpan is None else carpan[satir] * np.exp(dogrusal))
    return np.mean(sonuc, axis=0)


def egitim_satirlari(veri, kohort_ay, b, bas=202101):
    """T = kohort + b + 1 anında hedefi bilinen (12 ayı T'den önce dolmuş) kohortlar."""
    T = kohort_ay + b + CONFIG["RAPOR_GECIKME_AY"] + 1
    return np.flatnonzero(veri["HEDEF_KULLANILABILIR"] & (veri["HEDEF_ERISIM"] < T) & (veri["DONEM_1"] >= bas))


VAL_BAS = min(a for a, _ in CONFIG["PENCERELER"].values())
KOHORTLAR = d.loc[olgun & (d["DONEM_1"] >= VAL_BAS), "DONEM_1"].tolist()     # 38 kohort: 32 validasyon + 6 OOT


def walk_forward(parcalar, bas=202101, b=None, faiz=None, veri=None, kohortlar=None, egitim_sec=egitim_satirlari):
    veri = d if veri is None else veri
    b, sonuc = b or bilgi_ayi(parcalar), {}
    hazir, y = hazirla(parcalar, veri, b, faiz), veri[HEDEF].to_numpy(float)
    satir_no = {donem: i for i, donem in enumerate(veri["DONEM_1"])}
    for donem in (KOHORTLAR if kohortlar is None else kohortlar):
        i = satir_no[donem]
        egitim = egitim_sec(veri, veri["AY"].iloc[i], b, bas)
        if len(egitim) >= MIN_TRAIN:
            sonuc[donem] = float(tahmin_et(hazir, y, egitim, [i])[0])
    return pd.Series(sonuc, dtype=float)


## 8. Eğitim, Validasyon ve OOT Takvimi


def takvim_grafigi():
    def cubuk(satir, a, b, renk, yazi=None, **ek):
        a, b = pd.Period(str(a), "M"), pd.Period(str(b), "M") + 1
        ax.barh(satir, (b.to_timestamp() - a.to_timestamp()).days, left=a.to_timestamp(), height=0.7, color=renk, edgecolor="white", **ek)
        if yazi:
            ax.text(a.to_timestamp() + (b.to_timestamp() - a.to_timestamp()) / 2, satir, yazi, ha="center", va="center", fontsize=9, fontweight="bold")

    fig, ax = plt.subplots(figsize=(16, 4))
    satirlar = [*CONFIG["PENCERELER"].items(), ("OOT", CONFIG["OOT_ARALIK"])]
    for k, (ad, (a, b)) in enumerate(satirlar, 1):
        ilk = pd.Period(str(a), "M")
        cubuk(-k, 202101, (ilk - 8).strftime("%Y%m"), "#bfdbfe", "Eğitim (genişler)")
        cubuk(-k, (ilk - 7).strftime("%Y%m"), (ilk - 1).strftime("%Y%m"), "#e5e7eb", "7 ay boşluk", hatch="///")
        cubuk(-k, a, b, RENK["OOT"] if ad == "OOT" else "#60a5fa", ad)
    ax.set_yticks([-k for k in range(1, len(satirlar) + 1)])
    ax.set_yticklabels([f"{ad}: {a}-{b}" for ad, (a, b) in satirlar])
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_title("Her pencerenin ilk kohortu için eğitim sınırı (4. ay bilgisi). Sonraki kohortta sınır 1 ay ilerler.", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.show()


takvim_grafigi()


## 9. Performans Metrikleri ve Karar Skoru

* **WMAPE:** toplam mutlak hata / toplam gerçekleşen.
* **En kötü pencere:** V1, V2, V3 içindeki en yüksek WMAPE; model tek döneme uymuş mu, bunu gösterir.
* **Trend kaybı:** 3 aylık değişimlerde `1 − ½ (yön isabeti + korelasyon)`. Trend yakalanıyorsa sıfıra yaklaşır.
* **|Sapma|:** ortalama fazla/eksik tahmin (gerçekleşenin yüzdesi).
* **Oynaklık farkı:** tahminin oynaklığı gerçeğinkinden ne kadar uzak; düz çizgi çizen modeli cezalandırır.

Hepsi yüzde; `SKOR` ağırlıklı toplamdır, düşük olan iyidir. OOT skora girmez.


GERCEK = d.set_index("DONEM_1")[HEDEF]
wmape = lambda y, p: float(np.abs(p - y).sum() / y.sum() * 100)


def trend_olc(y, p, k=3):
    dy, dp = y[k:] - y[:-k], p[k:] - p[:-k]
    buyuk = np.abs(dy) > CONFIG["YON_TOLERANSI"]
    return float((np.sign(dy) == np.sign(dp))[buyuk].mean() * 100), float(np.corrcoef(dy, dp)[0, 1] * 100)


def olc(tahmin):
    sonuc = {}
    for ad, (a, b) in {**CONFIG["PENCERELER"], "OOT": CONFIG["OOT_ARALIK"]}.items():
        don = [k for k in KOHORTLAR if a <= k <= b]
        sonuc[ad] = wmape(GERCEK[don].to_numpy(), tahmin.reindex(don).to_numpy())
    val = [k for k in KOHORTLAR if k <= CONFIG["GELISTIRME_ARALIK"][1]]
    y, p = GERCEK[val].to_numpy(), tahmin.reindex(val).to_numpy()
    yon, kor = trend_olc(y, p)
    sonuc.update(WMAPE=wmape(y, p), EN_KOTU=max(sonuc[a] for a in CONFIG["PENCERELER"]), YON3=yon, KOR3=kor,
                 TREND_KAYBI=100 - (yon + kor) / 2, SAPMA=(p - y).mean() / y.mean() * 100,
                 OYNAKLIK=p.std() / y.std() * 100)
    sonuc.update(MUTLAK_SAPMA=abs(sonuc["SAPMA"]), OYNAKLIK_FARKI=abs(sonuc["OYNAKLIK"] - 100))
    sonuc["SKOR"] = sum(w * sonuc[k] for k, w in CONFIG["AGIRLIK"].items())
    return sonuc



## 10. Aday Taraması

**R(...)** ridge seviye modeli, **F(...)** faizli dönüşüm, **O(...)** faizsiz dönüşüm; **½R + ½F** ikisinin ortalaması. Bütün adaylar aynı 32 validasyon kohortunda (2022-10 – 2025-05) yarışır; OOT bu tabloda yoktur.

`YENI`: adaydaki yeni öncül sayısı. `PARCA_KOTU`: parçaların tek başına en kötü pencere hatası; iki kötü parçanın hatası birbirini götürüyorsa burada görünür.




from joblib import Parallel, delayed

EK = {"KKB": KKB_KOL, "MM": "MM_SKOR", "PD": "KALIBRE_PD_AGIRLIKLI", "LIMIT": "ORTALAMA_LIMIT"}
R_GIRDI = [(k,) for k in ONCU_KODLARI] + [(k, e) for k in ONCU_KODLARI for e in EK] + list(combinations(ONCU_KODLARI, 2))
val_kohort = [k for k in KOHORTLAR if k <= CONFIG["GELISTIRME_ARALIK"][1]]


def parca_yap(tur, girdiler, c):
    return ({"R": "ridge", "F": "faizli", "O": "oran"}[tur], [EK.get(g, g) for g in girdiler], c)


# Tekil parçalar: kendi bilgi ayında ve (ortalamalar için) daha geç bilgi aylarında
isler = []
for tur, girdiler in [("R", g) for g in R_GIRDI] + [(t, (k,)) for t in "FO" for k in ONCU_KODLARI]:
    kendi_ay = bilgi_ayi([parca_yap(tur, girdiler, 0.3)])
    for c in (0.1, 0.3, 0.6):
        for b in range(kendi_ay, 7):
            if c == 0.3 or (b == kendi_ay and tur != "O"):
                isler.append((tur, girdiler, c, b))
sonuclar = Parallel(n_jobs=4)(delayed(walk_forward)([parca_yap(*i[:3])], b=i[3]) for i in isler)
TEKIL = dict(zip(isler, sonuclar))
KOTU = {i: olc(p)["EN_KOTU"] for i, p in TEKIL.items()}

adaylar = []
for (tur, g, c, b), p in TEKIL.items():
    if bilgi_ayi([parca_yap(tur, g, c)]) == b:
        adaylar.append((f"{tur}({'+'.join(g)}) c={c}", b, set(g), [parca_yap(tur, g, c)], p, KOTU[tur, g, c, b]))
    if tur != "R" or c != 0.3:
        continue
    for (tur2, g2, c2, b2), q in TEKIL.items():
        parcalar = [parca_yap(tur, g, c), parca_yap(tur2, g2, c2)]
        if tur2 != "R" and c2 == 0.3 and b2 == b and bilgi_ayi(parcalar) == b:
            adaylar.append((f"½R({'+'.join(g)}) + ½{tur2}({g2[0]})", b, set(g) | set(g2), parcalar, (p + q) / 2, max(KOTU[tur, g, c, b], KOTU[tur2, g2, c2, b])))

ADAY = pd.DataFrame([
    {"ADAY": ad, "BILGI_AY": b, "GIRDI_N": len(g), "PARCA_N": len(parcalar), "KKB": "KKB" in g, "YENI": len(g & set(YENI_KODLAR)), "PARCA_KOTU": kotu, **olc(p)}
    for ad, b, g, parcalar, p, kotu in adaylar
])
PARCALAR = {ad: parcalar for ad, _, _, parcalar, _, _ in adaylar}
ADAY_TAHMIN = {ad: p for ad, _, _, _, p, _ in adaylar}
ADAY["FAIZLI"] = ADAY["ADAY"].str.contains("F(", regex=False)
ADAY = ADAY.sort_values("SKOR").reset_index(drop=True)
ADAY["SIRA"] = ADAY.index + 1
print(f"Aday sayısı: {len(ADAY)} (yeni öncüllü: {(ADAY['YENI'] > 0).sum()})")

SUTUN = ["SIRA", "ADAY", "BILGI_AY", "YENI", "SKOR", "WMAPE", "V1", "V2", "V3", "EN_KOTU", "PARCA_KOTU", "YON3", "KOR3", "SAPMA", "OYNAKLIK"]
goster = lambda t: display(t[SUTUN].style.format({k: "{:.1f}" for k in SUTUN[5:]} | {"SKOR": "{:.2f}"}, decimal=",").hide(axis="index"))
print("Genel ilk 10"); goster(ADAY.head(10))
print("2. ve 3. ay bilgisiyle ilk 8"); goster(ADAY[ADAY["BILGI_AY"] <= 3].head(8))
print("Faizsiz (makrosuz) ilk 8"); goster(ADAY[~ADAY["FAIZLI"]].head(8))





## 11. Model Seçimi

**Kural:** Şu iki sınırı geçen adaylardan, en iyi SKOR'un **1 puan** içinde kalanların **en sadesi** seçilir (önce girdi sayısı, sonra parça sayısı, sonra SKOR):

1. Modelin en kötü penceresi en fazla %15.
2. **Parça sağlığı:** modelin her parçası tek başına da en kötü penceresinde en fazla %20. Yoksa zıt yönde yanılan iki kötü parça birbirini götürüp kâğıt üstünde birinci çıkabiliyor. Bu sınır, tam bu durumdaki `½R(45_3) + ½F(20_4)` görüldükten sonra kondu; %18-22 arası her sınır aynı üç modeli seçiyor.

**Değişim kuralı:** Yeni öncüller eklenmeden önce seçilmiş modeller **görevde** sayılır. Yeni kazanan, OOT'de görevdekinden 1 puandan fazla kötüyse **veto** edilir ve görevdeki kalır. Veto OOT'yi "kullanılmış" yapar; gerçek sınav 2025-12 ve sonrasıdır.

Üç rol, üç farklı bakış:

* **Ana:** bütün adaylar.
* **Erken:** en geç 3. ay bilgisi. Önceki sürümde 2. aydı; yeni öncüllerle sınır 3. aya alındı. Karşılığında tahmin 1 ay geç gelir.
* **Makrosuz:** faiz kullanmayanlar; faiz ilişkisi bozulursa sigorta. KKB'li adaylar bu rolde dışarıda: v21'in 2025'teki fazla tahmini KKB'li denklemden gelmişti.




def sade_sec(havuz, tolerans=1.0, parca_siniri=CONFIG["PARCA_KOTU_MAX"]):
    havuz = havuz[(havuz["EN_KOTU"] <= CONFIG["EN_KOTU_MAX"]) & (havuz["PARCA_KOTU"] <= parca_siniri)]
    yakin = havuz[havuz["SKOR"] <= havuz["SKOR"].min() + tolerans]
    return yakin.sort_values(["GIRDI_N", "PARCA_N", "SKOR"]).iloc[0]["ADAY"]


HAVUZ = {"Ana": ADAY, "Erken": ADAY[ADAY["BILGI_AY"] <= 3], "Makrosuz": ADAY[~ADAY["FAIZLI"] & ~ADAY["KKB"]]}
GOREVDEKI = {"Ana": "½R(30_2) + ½F(30_4)", "Erken": "½R(20_2) + ½F(20_2)", "Makrosuz": "R(30_2+60_6) c=0.6"}
KART = ADAY.set_index("ADAY")

SECIM, karar = {}, []
for rol, havuz in HAVUZ.items():
    kazanan, eski = sade_sec(havuz), GOREVDEKI[rol]
    veto = KART.loc[kazanan, "OOT"] > KART.loc[eski, "OOT"] + 1
    SECIM[rol] = eski if veto else kazanan
    sonuc = "aynı model" if kazanan == eski else "VETO: görevdeki kalır" if veto else "YENİ MODEL"
    for ad, aday in [("sınırsız kazanan", sade_sec(havuz, parca_siniri=np.inf)), ("görevdeki", eski), ("kazanan", kazanan)]:
        karar.append({"ROL": rol, "KİM": ad, "ADAY": aday, **KART.loc[aday, ["BILGI_AY", "SKOR", "WMAPE", "EN_KOTU", "PARCA_KOTU", "KOR3", "OOT"]], "SONUÇ": sonuc if ad == "kazanan" else ""})
display(pd.DataFrame(karar).style.format({k: "{:.1f}" for k in ["WMAPE", "EN_KOTU", "PARCA_KOTU", "KOR3", "OOT"]} | {"SKOR": "{:.2f}"}, decimal=",").hide(axis="index"))

MODELLER = {rol: PARCALAR[ad] for rol, ad in SECIM.items()}
ON_BAKIS = PARCALAR[GOREVDEKI["Erken"]]       # 2. ay modeli: yalnız Erken'in henüz göremediği en yeni kohort için
MRENK = {"Ana": "#ea580c", "Erken": "#2563eb", "Makrosuz": "#16a34a"}

secilen = ADAY.set_index("ADAY").loc[list(SECIM.values())].reset_index()
secilen.insert(0, "ROL", list(SECIM))
display(secilen[["ROL"] + SUTUN].style.format({k: "{:.1f}" for k in SUTUN[5:]} | {"SKOR": "{:.2f}"}, decimal=",").hide(axis="index"))



## 12. Formüller (bugün bilinen bütün olgun kohortlarla


OLGUN = d[d["HEDEF_KULLANILABILIR"]]
Y, OLGUN_NO = d[HEDEF].to_numpy(float), np.flatnonzero(d["HEDEF_KULLANILABILIR"])


def final_katsayi(parcalar):
    return [parca_katsayi(*h, Y, OLGUN_NO) for h in hazirla(parcalar, d, bilgi_ayi(parcalar))]


def formul(parcalar):
    yazi = []
    for (tur, girdiler, c), (sabit, k) in zip(parcalar, final_katsayi(parcalar)):
        if tur == "ridge":
            yazi.append(f"({sabit * 100:+.3f} " + " ".join(f"{v:+.3f}·{kisa_ad(ON(g))}" for g, v in zip(girdiler, k)) + ")")
        else:
            yazi.append(f"{girdiler[0]} × {np.exp(sabit):.3f}" + (f" × exp({k[0]:+.4f}·ΔFaiz)" if tur == "faizli" else ""))
    return "90_12 = " + (yazi[0] if len(yazi) == 1 else " + ".join(f"½·[{y}]" for y in yazi))


for rol, parcalar in MODELLER.items():
    print(f"{rol:9s} | {bilgi_ayi(parcalar)}. ay | {formul(parcalar)}")
print("\nOranlar yüzde olarak girilir (1,90 gibi). ΔFaiz: politika faizinin son 9 ve 12 aylık değişiminin ortalaması (puan).")

a_ana, g_ana = final_katsayi(MODELLER["Ana"])[1]
senaryo = pd.DataFrame({"ΔFaiz (puan)": [-10, -5, 0, 10, 20, 35]})
senaryo["30_4 → 90_12 dönüşümü"] = [np.exp(a_ana + g_ana[0] * v) for v in senaryo["ΔFaiz (puan)"]]
display(senaryo.style.format({"30_4 → 90_12 dönüşümü": "{:.2f}"}, decimal=",").hide(axis="index"))

