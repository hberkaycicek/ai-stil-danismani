L12M90 – Model V26 · Kodlar
# Çalıştırmadan önce: df_raw.xlsx, defterle aynı klasörde olmalı.
# Hücre hücre çalıştırmak için: "Kod 1"den "Kod 41"e kadar her "Kod" başlığının altındaki bölümü sırayla ayrı bir hücreye yapıştırın.
# Tek seferde çalıştırmak için: belgenin tamamını seçip tek hücreye yapıştırın. Başlıklar # ile başladığı için kod sayılmaz.
# Gerekli paketler: pandas, openpyxl, numpy, scipy, scikit-learn, statsmodels, matplotlib, threadpoolctl
# 0. Parametreler ve Lokal Veri Yükleme
# Kod 1 / 41
PARAMETRE = {
   "VERI_DOSYASI": "df_raw.xlsx",
   "BASLANGIC": 202301,             # model geliştirme bu kohorttan başlar, öncesi hiç kullanılmaz
   "BILGI_AYI": "2026-12",          # içinde bulunulan ay; bu ay ve sonrası bilinmiyor sayılır
   "KAT_AY": 2,                     # cross validation katı: 1 veya 2 ay
   "OOT_AY": 4,                     # OOT: 3 veya 4 ay
   "SURUMLER": {"2 aylık": 2, "4 aylık": 4},      # sürüm adı: kullanılabilecek en geç öncül ayı
   "MIN_GIRDI": 2,                  # model, faiz dışında en az bu kadar farklı girdi kullanır
   "FAIZ_PENCERE": (9, 12),         # politika faizinin son 9 ve 12 aylık değişiminin ortalaması (v16'daki tanım)
}
# Kod 2 / 41
# Dataiku dışında çalışırken df, df_raw.xlsx'ten okunur.
import pandas as pd
if "df" not in globals():
   df = pd.read_excel(PARAMETRE["VERI_DOSYASI"])
print(PARAMETRE["VERI_DOSYASI"], df.shape)
# 1. TUTARSAL L12M90 Modeli Tahmini
# Kod 3 / 41
df = df.drop(columns=df.filter(regex="_ADETSEL$").columns)
# Kod 4 / 41
df.columns
# Kod 5 / 41
df.head()
# 2. Model ve Tahmin Verisini Ayır
# Kod 6 / 41
import numpy as np
import pandas as pd
 
ILK_KOHORT = PARAMETRE["BASLANGIC"]
SON_MODEL_KOHORT = int((pd.Period(PARAMETRE["BILGI_AYI"], "M") - 13).strftime("%Y%m"))      # hedefi 12 ayı dolmuş son kohort
 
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
kaynak = kaynak.loc[kaynak["DONEM_1"] >= ILK_KOHORT].copy()          # 2023-01 öncesi burada düşer
 
if kaynak["DONEM_1"].duplicated().any():
   raise ValueError("Aynı döneme ait birden fazla satır var.")
 
kaynak = kaynak.sort_values("DONEM_1").reset_index(drop=True)
df_raw = kaynak.loc[kaynak["DONEM_1"] <= SON_MODEL_KOHORT].reset_index(drop=True)
df_tahmin = kaynak.loc[kaynak["DONEM_1"] > SON_MODEL_KOHORT].reset_index(drop=True)
 
if df_raw.empty:
   raise ValueError("Model için uygun dönem bulunamadı.")
 
print(f"Model verisi: {len(df_raw)} dönem ({df_raw['DONEM_1'].min()}-{df_raw['DONEM_1'].max()})")
print(f"Tahmin verisi: {len(df_tahmin)} dönem ({df_tahmin['DONEM_1'].min()}-{df_tahmin['DONEM_1'].max()})")
# 3. Kütüphaneler ve Veri Kontrolü
# Kod 7 / 41
import warnings
from collections import Counter
from itertools import combinations, combinations_with_replacement
 
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import statsmodels.api as sm
from IPython.display import display
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.tsa.stattools import adfuller, kpss
from threadpoolctl import threadpool_limits
 
threadpool_limits(1)                                    # matrisler küçük; tek işlemci parçacığı daha hızlı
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
 
RENK = {"GERCEK": "#14213D", "MAVI": "#2F6DB5", "YESIL": "#22805F", "GUNCEL": "#C8102E", "GRI": "#A3ACBA",
       "YAZI": "#4A5568", "IZGARA": "#C6CCD7", "OOT": "#F6E3D3", "TAHMIN": "#E8F3EE", "EGITIM": "#B9CBEA", "BOSLUK": "#E6D5BA"}
RENK.update(zip(PARAMETRE["SURUMLER"], (RENK["MAVI"], RENK["YESIL"])))          # sürüm renkleri
tr = lambda v, basamak=1, isaret=False: (f"{v:{'+' if isaret else ''}.{basamak}f}").replace("-", "−").replace(".", ",")
yuzde = lambda v, d=2: "-" if pd.isna(v) else f"%{v * 100:.{d}f}".replace(".", ",")
PCT_AX = FuncFormatter(lambda x, _: f"%{x:.1f}".replace(".", ","))
# 4. Konfigürasyon
# Kod 8 / 41
CONFIG = {
   "HEDEF_TUR": "TUTARSAL",
   "HEDEF_SON": "90_12",
   "HEDEF_OLGUNLASMA_AY": 12,
   "RAPOR_GECIKME_AY": 0,
   "MIN_TRAIN": 6,                  # tahmin için en az bu kadar sonucu belli kohort gerekir
 
   # Aday havuzu
   "YUVA": 3,                       # öncül ortalamasına en çok 3 öncül girer; bir öncül tekrar edebilir (ağırlığı artar)
   "RIDGE_CEZA": (0.1, 0.3, 0.6, 1.0),      # katsayıları küçültür, aşırı uyumu azaltır
 
   # Karar skoru (düşük iyi, bütün parçalar yüzde). Trendin payı en yüksek: 0,35
   "AGIRLIK": {"WMAPE": 0.30, "EN_KOTU": 0.15, "TREND_KAYBI": 0.35, "MUTLAK_SAPMA": 0.10, "OYNAKLIK_FARKI": 0.10},
   "EN_KOTU_MAX": 15.0,             # validasyonun kötü yarısında bile hata en fazla %15 (istek: fark en çok %10-15)
   "YAKINLIK": 0.5,                 # en iyi skora bu kadar yakın olanlardan en sadesi seçilir
   "KABUL_SINIRI": 15.0,            # kohort başına kabul edilen en büyük fark (%)
   "YON_TOLERANSI": 0.0005,         # 0,05 puandan küçük değişim "yatay" sayılır
 
   "LIMIT_KOLON": LIMIT_USD,
   "LIMIT_PAYDA_KOLON": "BASVURU_ADEDI",
   **{k: PARAMETRE[k] for k in ("BILGI_AYI", "KAT_AY", "OOT_AY", "SURUMLER", "MIN_GIRDI", "FAIZ_PENCERE")},
}
SON_AY = max(CONFIG["SURUMLER"].values())
 
# Başvuru anında bilinen metrikler (0. ay). Politika faizi ayrıca Bölüm 6'da eklenir.
EK = {"KKB": "KKB_SKOR_O0120", "MM": "MM_SKOR", "PD": "KALIBRE_PD_AGIRLIKLI", "LIMIT": "ORTALAMA_LIMIT"}
 
TUM_ONCULLER = ["20_2", "30_2", "45_2", "20_3", "30_3", "45_3", "60_3", "20_4", "30_4", "45_4", "60_4", "75_4",
               "30_5", "45_5", "60_5", "30_6", "45_6", "60_6"]
oncul_ay = lambda kod: int(kod.split("_")[1])
ONCU_KODLARI = [k for k in TUM_ONCULLER if oncul_ay(k) <= SON_AY]          # 5. ve 6. ay öncülleri dışarıda
oncul_kolon = lambda kod: f"KK_TAKIP_{kod}_{CONFIG['HEDEF_TUR']}"
ON = lambda kod: oncul_kolon(kod) if kod in TUM_ONCULLER else EK[kod]
GIRDI_AYI = {**{k: oncul_ay(k) for k in ONCU_KODLARI}, **{k: 0 for k in EK}}
 
if not np.isclose(sum(CONFIG["AGIRLIK"].values()), 1):
   raise ValueError("Skor ağırlıkları toplamı 1 olmalı.")
if CONFIG["KAT_AY"] not in (1, 2) or CONFIG["OOT_AY"] not in (3, 4):
   raise ValueError("KAT_AY 1-2, OOT_AY 3-4 olmalı.")
print("Öncüller:", ONCU_KODLARI, "| Başvuru metrikleri:", list(EK), "| Makro: politika faizi değişimi")
# 5. Veri Hazırlama, Olgunlaşma ve Bölme
# Kod 9 / 41
def veri_hazirla(ham, config):
   hedef, onculler = oncul_kolon(config["HEDEF_SON"]), [oncul_kolon(k) for k in ONCU_KODLARI]
   ham_ek = [k for k in EK.values() if k != "ORTALAMA_LIMIT"]
   gerekli = list(dict.fromkeys(["DONEM_1", hedef, *onculler, *ham_ek, config["LIMIT_KOLON"], config["LIMIT_PAYDA_KOLON"]]))
 
   eksik = sorted(set(gerekli) - set(ham.columns))
   if eksik:
       raise ValueError(f"Eksik kolon: {eksik}")
   if any("_90_" in k for k in [*onculler, *EK.values()]):
       raise ValueError("90+ alanı girdi olamaz.")
 
   d = ham[gerekli].copy()
   d["AY"] = pd.to_datetime(d["DONEM_1"].astype(str), format="%Y%m").dt.to_period("M")
   d = d.sort_values("AY").reset_index(drop=True)
   tam = pd.period_range(d["AY"].min(), d["AY"].max(), freq="M")
   if d["AY"].duplicated().any() or len(tam) != len(d):
       raise ValueError("Tekrarlanan veya eksik kohort var.")
 
   sayisal = [k for k in gerekli if k != "DONEM_1"]
   d[sayisal] = d[sayisal].apply(pd.to_numeric, errors="raise").astype(float)
   payda = d[config["LIMIT_PAYDA_KOLON"]].where(d[config["LIMIT_PAYDA_KOLON"]] > 0)
   d["ORTALAMA_LIMIT"] = d[config["LIMIT_KOLON"]] / payda
 
   bilgi, gecikme = pd.Period(config["BILGI_AYI"], "M"), config["RAPOR_GECIKME_AY"]
   d["BIRIKEN"] = d[hedef]                                              # yalnız Bölüm 19'da kontrol için
   d["HEDEF_ERISIM"] = d["AY"] + config["HEDEF_OLGUNLASMA_AY"] + gecikme
   d["OLGUN"] = (d["HEDEF_ERISIM"] < bilgi) & d[hedef].between(0, 1)
   d["GOZLENEN_AY"] = d["AY"].apply(lambda ay: (bilgi - ay).n) - 1 - gecikme
   d.loc[~d["OLGUN"], hedef] = np.nan                                   # 12 ayı dolmamış hedef silinir
   for kod_, kolon in zip(ONCU_KODLARI, onculler):
       d.loc[(d["AY"] + oncul_ay(kod_) + gecikme) >= bilgi, kolon] = np.nan      # ayı dolmamış öncül silinir
 
   if ((d[onculler] <= 0) | (d[onculler] > 1)).any().any():
       raise ValueError("0-1 dışında oran girdisi var.")
   if d.loc[d["OLGUN"], onculler + list(EK.values())].isna().any().any():
       raise ValueError("Olgun kohortlarda boş girdi var.")
   return d, hedef
 
 
tum = pd.concat([df_raw, df_tahmin], ignore_index=True)
d, HEDEF = veri_hazirla(tum, CONFIG)
BILGI = pd.Period(CONFIG["BILGI_AYI"], "M")
DONEM = d["DONEM_1"].to_numpy()
Y = d[HEDEF].to_numpy(float)
OLGUN_NO = np.flatnonzero(d["OLGUN"])                 # satır numaraları; kohortlar ardışık ay olduğu için sıra = ay
GEL, OOT = OLGUN_NO[:-CONFIG["OOT_AY"]], OLGUN_NO[-CONFIG["OOT_AY"]:]
 
 
def bilinen(kohort_no, b, veri=None):
   """T = kohort + b + 1 anında 12 ayı dolmuş, yani hedefi gerçekten bilinen kohortlar."""
   veri = d if veri is None else veri
   T = veri["AY"].iloc[kohort_no] + b + CONFIG["RAPOR_GECIKME_AY"] + 1
   return np.flatnonzero(veri["OLGUN"] & (veri["HEDEF_ERISIM"] < T))
 
 
VAL = np.array([k for k in GEL if len(bilinen(k, min(CONFIG["SURUMLER"].values()))) >= CONFIG["MIN_TRAIN"]])
aralik = lambda s: f"{DONEM[s[0]]}-{DONEM[s[-1]]}"
d["BOLGE"] = "TAHMİN"
for ad, s in [("İLK EĞİTİM", np.setdiff1d(GEL, VAL)), ("VALİDASYON", VAL), ("OOT", OOT)]:
   d.loc[s, "BOLGE"] = ad
display(d.groupby("BOLGE", sort=False).agg(N=("AY", "size"), BAŞ=("AY", "min"), SON=("AY", "max"), HEDEF_ORT=(HEDEF, "mean")).style.format({"HEDEF_ORT": yuzde}, na_rep="-"))
# 6. Politika Faizi Değişimi
# Kod 10 / 41
FAIZ_KARAR = {
   "2020-01": 11.25, "2020-02": 10.75, "2020-03": 9.75, "2020-04": 8.75, "2020-05": 8.25, "2020-09": 10.25,
   "2020-11": 15, "2020-12": 17, "2021-03": 19, "2021-09": 18, "2021-10": 16, "2021-11": 15, "2021-12": 14,
   "2022-08": 13, "2022-09": 12, "2022-10": 10.5, "2022-11": 9, "2023-02": 8.5, "2023-06": 15, "2023-07": 17.5,
   "2023-08": 25, "2023-09": 30, "2023-10": 35, "2023-11": 40, "2023-12": 42.5, "2024-01": 45, "2024-03": 50,
   "2024-12": 47.5, "2025-01": 45, "2025-03": 42.5, "2025-04": 46, "2025-07": 43, "2025-09": 40.5,
   "2025-10": 39.5, "2025-12": 38, "2026-01": 37, "2026-10": 36,
}
FAIZ = pd.Series({pd.Period(ay, "M"): float(oran) for ay, oran in FAIZ_KARAR.items()})
FAIZ = FAIZ.reindex(pd.period_range("2020-01", BILGI - 1, freq="M")).ffill()                 # bilgi ayı ve sonrası bilinmiyor
 
 
def faiz_degisimi(aylar, b, faiz=None):
   """Her kohort için (kohort + b) ayı sonundaki faizin, 9 ve 12 ay öncesinin ortalamasına göre değişimi (puan)."""
   faiz = FAIZ if faiz is None else faiz
   dizi, son = faiz.to_numpy(), pd.PeriodIndex(aylar, freq="M").asi8 + b - faiz.index[0].ordinal
   faiz_w = lambda w: dizi[np.clip(son - w, 0, len(dizi) - 1)]
   degisim = faiz_w(0) - np.mean([faiz_w(w) for w in CONFIG["FAIZ_PENCERE"]], axis=0)
   return np.where(son < len(dizi), degisim, np.nan)                                       # henüz yaşanmamış ay
 
 
fig, eksen = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
x = d["AY"].iloc[OLGUN_NO].dt.to_timestamp()
for k, renk in (("20_2", RENK["MAVI"]), ("20_4", RENK["YESIL"]), ("45_3", "#6E4BA8")):
   oran = Y[OLGUN_NO] / d[ON(k)].to_numpy(float)[OLGUN_NO]
   eksen[0].plot(x, oran / np.median(oran), color=renk, lw=2, marker="o", ms=3, label=f"90_12 ÷ {k}")
eksen[0].axhline(1, color=RENK["GRI"], lw=1)
eksen[0].legend(frameon=False, ncol=3)
eksen[0].set_title("Dönüşüm oranı (kendi ortancasına göre)", loc="left", fontweight="bold")
fark = faiz_degisimi(d["AY"], SON_AY)[OLGUN_NO]
eksen[1].bar(x, fark, width=25, color=np.where(fark >= 0, "#B4581A", RENK["MAVI"]))
eksen[1].set_title(f"ΔFaiz: politika faizinin son 9-12 aylık değişimi (puan, kohortun {SON_AY}. ayında bilinen)", loc="left", fontweight="bold")
for ax in eksen:
   ax.grid(axis="y", alpha=0.3)
   ax.spines[["top", "right"]].set_visible(False)
eksen[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
eksen[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.tight_layout()
plt.show()
print("Korelasyon (dönüşüm oranı, ΔFaiz):", {k: tr(np.corrcoef(Y[OLGUN_NO] / d[ON(k)].to_numpy(float)[OLGUN_NO], faiz_degisimi(d["AY"], oncul_ay(k))[OLGUN_NO])[0, 1], 2) for k in ("20_2", "20_4", "45_3")})
# 7. Model Yapıları ve Doğrulama Motoru
# Kod 11 / 41
from contextlib import contextmanager
 
# model = (yapı, girdiler, ceza). Girdiler ve ceza yerine listeler verilirse bütün adaylar tek seferde hesaplanır (hızlı arama için).
coklu = lambda model: isinstance(model[1][0], list)
onculler = lambda g: [k for k in g if k in ONCU_KODLARI]
metrikler = lambda g: [k for k in g if k in EK]
bilgi_ayi = lambda model: max(GIRDI_AYI[g] for g in (model[1][0] if coklu(model) else model[1]))
FAIZ_KOL = lambda b: f"FAIZ_{b}"
 
 
def faiz_ekle(veri, faiz=None):
   """Her bilgi ayı için ΔFaiz kolonu."""
   for b in range(2, SON_AY + 1):
       veri[FAIZ_KOL(b)] = faiz_degisimi(veri["AY"], b, faiz)
   return veri
 
 
@contextmanager
def faiz_penceresi(pencere):
   """Duyarlılık denemesi için pencereyi geçici olarak değiştirir."""
   eski, CONFIG["FAIZ_PENCERE"] = CONFIG["FAIZ_PENCERE"], pencere
   faiz_ekle(d)
   try:
       yield
   finally:
       CONFIG["FAIZ_PENCERE"] = eski
       faiz_ekle(d)
 
 
faiz_ekle(d)
 
 
def ridge(A, egitim, c):
   """A: (kohort x girdi) ya da (aday x kohort x girdi). Dönen çözüm, hedefle çarpılınca katsayıyı verir."""
   B = A[..., egitim, :]
   ort, std = B.mean(axis=-2, keepdims=True), B.std(axis=-2, keepdims=True)
   std = np.where(std > 0, std, 1)
   Z = (B - ort) / std
   Zt = np.swapaxes(Z, -1, -2)
   M = Zt @ Z + np.asarray(c)[..., None, None] * len(egitim) * np.eye(A.shape[-1])
   return ort, std, np.linalg.solve(M, np.broadcast_to(Zt, M.shape[:-1] + Zt.shape[-1:]))
 
 
def ridge_agirlik(A, egitim, satir, c):
   """Ridge tahmini, eğitim hedeflerinin ağırlıklı toplamıdır; ağırlıklar yalnız girdilere bağlıdır. Dönen: (satır x eğitim)."""
   ort, std, cozum = ridge(A, egitim, c)
   return 1 / len(egitim) + (A[..., satir, :] - ort) / std @ cozum
 
 
def girdi_hazirla(model, veri):
   """taban: öncül ortalaması (aday x kohort); us: üsse giren sütunlar (ΔFaiz + metrik); ham: ridge girdileri (aday x kohort x girdi)."""
   grup = model[1] if coklu(model) else [model[1]]
   sutun = {k: veri[ON(k)].to_numpy(float) for k in {k for g in grup for k in g}}
   fark = veri[FAIZ_KOL(bilgi_ayi(model))].to_numpy(float)
   kod = [k for k in ONCU_KODLARI if k in sutun]
   agirlik = np.array([[g.count(k) for k in kod] for g in grup], float)                       # her satır bir aday
   taban = np.exp(agirlik / agirlik.sum(axis=1, keepdims=True) @ np.log([sutun[k] for k in kod]))
   us = np.column_stack([fark, *[sutun[k] for k in metrikler(grup[0])]])
   ham = None if model[0] in ("F", "D") else np.stack([np.column_stack([sutun[k] for k in dict.fromkeys(g)] + ([fark] if model[0] == "R" else [])) for g in grup])
   return taban, us, ham
 
 
def tahmin_et(model, hazir, y, egitim, satir):
   (yapi, _, c), (taban, us, ham) = model, hazir
   if yapi == "D":                                                               # V25'in faizsiz yapısı, yalnız kıyas için
       return taban[:, satir] * np.exp(np.quantile(np.log(y[egitim] / taban[:, egitim]), c, axis=1, keepdims=True))
   dogrusal = 0 if ham is None else ridge_agirlik(ham, egitim, satir, c) @ y[egitim]
   if yapi == "R":
       return dogrusal
   cezalar, yer = np.unique(c, return_inverse=True) if np.ndim(c) else (c, ...)          # aynı cezanın ağırlığı bir kez hesaplanır
   f = taban[:, satir] * np.exp((ridge_agirlik(us, egitim, satir, cezalar)[yer] @ np.log(y[egitim] / taban[:, egitim])[..., None])[..., 0])
   return f if yapi == "F" else (f + dogrusal) / 2
 
 
def katlar(satirlar, kat_ay):
   return [satirlar[i:i + kat_ay] for i in range(0, len(satirlar), kat_ay)]
 
 
def sinav_yap(model, satirlar, kat_ay, veri, egitim_bul):
   veri = d if veri is None else veri
   hazir, y = girdi_hazirla(model, veri), veri[HEDEF].to_numpy(float)
   p = np.full(hazir[0].shape, np.nan)
   for kat in katlar(satirlar, kat_ay or CONFIG["KAT_AY"]):
       egitim = egitim_bul(kat, veri)
       if len(egitim) >= CONFIG["MIN_TRAIN"]:
           p[:, kat] = tahmin_et(model, hazir, y, egitim, kat)
   return p if coklu(model) else p[0]
 
 
def ileri(model, satirlar, kat_ay=None, veri=None, egitim_sec=bilinen):
   """Walk-forward: kattaki bütün kohortlar, katın ilk kohortunun tahmin gününde bilinenle tahmin edilir."""
   return sinav_yap(model, satirlar, kat_ay, veri, lambda kat, veri: egitim_sec(kat[0], bilgi_ayi(model), veri))
 
 
def blok_cv(model, satirlar, kat_ay=None, veri=None, ambargo=0):
   """Her blok sırayla dışarıda; kalan kohortlarla eğitilip o blok tahmin edilir. ambargo: bloğun iki yanından atılan ay."""
   return sinav_yap(model, satirlar, kat_ay, veri, lambda kat, veri: np.array([j for j in satirlar if j < kat[0] - ambargo or j > kat[-1] + ambargo]))
 
 
def katsayilar(model, egitim):
   """F yapısı: (a, {girdi: katsayı}). Aday listesi verilirse satır satır."""
   taban, us, _ = girdi_hazirla(("F", *model[1:]), d)
   ort, std, cozum = ridge(us, egitim, model[2])
   z = np.log(Y[egitim] / taban[:, egitim])
   k = (cozum @ z[..., None])[..., 0] / std
   return z.mean(axis=1) - k @ ort[0], dict(zip(["ΔFaiz", *metrikler(model[1][0] if coklu(model) else model[1])], k.T))
 
 
BEKLENEN_YON = {"ΔFaiz": 1, "KKB": -1, "PD": 1}                                      # MM ve limit için yön varsayılmaz
 
 
def isaret_dogru(model):
   """Katsayıların yönü iktisaden beklenen gibi mi? (geliştirme dönemi)"""
   grup = model[1] if coklu(model) else [model[1]]
   yon = lambda k: 1 if k in ONCU_KODLARI else BEKLENEN_YON.get(k, 0)                # 0: yön varsayılmaz
   uygun = np.ones(len(grup), bool)
   if model[0] in ("F", "H"):
       for k, v in katsayilar(model, GEL)[1].items():
           uygun &= (v * yon(k) > 0) | (yon(k) == 0)
   if model[0] in ("R", "H"):
       k = ridge(girdi_hazirla(model, d)[2], GEL, model[2])[2] @ Y[GEL]
       beklenen = np.array([[yon(g) for g in dict.fromkeys(grup_)] + ([1] if model[0] == "R" else []) for grup_ in grup])
       uygun &= ((k * beklenen > 0) | (beklenen == 0)).all(axis=1)
   return uygun if coklu(model) else bool(uygun[0])
 
 
VO = np.r_[VAL, OOT]
# 8. Eğitim, Validasyon ve OOT Takvimi
# Kod 12 / 41
def takvim_grafigi(b=2):
   fig, ax = plt.subplots(figsize=(16, 5))
   kat_listesi = katlar(VAL, CONFIG["KAT_AY"]) + katlar(OOT, CONFIG["KAT_AY"])
   for i, kat in enumerate(kat_listesi):
       egitim = bilinen(kat[0], b)
       oot = kat[0] in OOT
       ax.barh(i, len(egitim), left=egitim[0], color=RENK["EGITIM"], height=0.7)
       ax.barh(i, kat[0] - egitim[-1] - 1, left=egitim[-1] + 1, color=RENK["BOSLUK"], height=0.7)
       ax.barh(i, len(kat), left=kat[0], color="#6E4BA8" if oot else "#B4581A", height=0.7)
       ax.text(egitim[0] + len(egitim) / 2, i, f"{len(egitim)} kohort", ha="center", va="center", fontsize=9)
   ax.set_yticks(range(len(kat_listesi)), [("OOT " if k[0] in OOT else "Kat ") + aralik(k) for k in kat_listesi], fontsize=9)
   ax.set_xticks(range(0, len(OLGUN_NO), 3), [str(v) for v in DONEM[OLGUN_NO][::3]], fontsize=9)
   ax.invert_yaxis()
   ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=t) for c, t in
             [(RENK["EGITIM"], "Eğitim"), (RENK["BOSLUK"], "Sonucu o gün bilinmeyen kohortlar"), ("#B4581A", "Validasyon katı"), ("#6E4BA8", "OOT")]], loc="upper right", frameon=False)
   ax.set_title(f"{b}. ay modelinin sınavı: {CONFIG['KAT_AY']} aylık katlar, eğitim her katta genişler", loc="left", fontweight="bold")
   ax.spines[["top", "right"]].set_visible(False)
   plt.tight_layout()
   plt.show()
 
 
takvim_grafigi()
# 9. Performans Metrikleri ve Karar Skoru
# Kod 13 / 41
wmape = lambda y, p: np.abs(p - y).sum(axis=-1) / y.sum() * 100
 
 
def korelasyon(a, b):
   a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean()
   return (a * b).sum(axis=-1) / np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum()) * 100
 
 
def olc(p, satirlar, dilim=2):
   """Bir modelin ya da (satır satır) birçok modelin ölçülerini verir."""
   y, t = Y[satirlar], p[..., satirlar]
   hata = np.abs(t / y - 1) * 100
   s = {"WMAPE": wmape(y, t), "MAKS": hata.max(axis=-1), "IC10": (hata <= 10).mean(axis=-1) * 100,
        "IC15": (hata <= CONFIG["KABUL_SINIRI"]).mean(axis=-1) * 100, "SAPMA": (t - y).mean(axis=-1) / y.mean() * 100}
   if len(satirlar) < 8:                                              # 3-4 kohortta trend ölçülmez
       return s
   s["EN_KOTU"] = np.max([wmape(y[i], t[..., i]) for i in np.array_split(np.arange(len(y)), dilim)], axis=0)
   for k in (1, 3):
       dy, dt = y[k:] - y[:-k], t[..., k:] - t[..., :-k]
       buyuk = np.abs(dy) > CONFIG["YON_TOLERANSI"]
       s[f"YON{k}"] = (np.sign(dy) == np.sign(dt))[..., buyuk].mean(axis=-1) * 100
       s[f"KOR{k}"] = korelasyon(dt, dy)
   s["D1W"] = np.abs(np.diff(t) - np.diff(y)).sum(axis=-1) / np.abs(np.diff(y)).sum() * 100
   s["OYNAKLIK"] = t.std(axis=-1) / y.std() * 100
   s["TREND_KAYBI"] = 100 - np.mean([s["YON1"], s["KOR1"], s["YON3"], s["KOR3"]], axis=0)
   s["MUTLAK_SAPMA"], s["OYNAKLIK_FARKI"] = abs(s["SAPMA"]), abs(s["OYNAKLIK"] - 100)
   s["SKOR"] = sum(w * s[k] for k, w in CONFIG["AGIRLIK"].items())
   return s
 
 
def donus_noktasi(p, satirlar):
   """Gerçekleşenin aylık yönü değiştiği kohortlarda modelin yeni yönü bilme sayısı."""
   dy, dt = np.diff(Y[satirlar]), np.diff(p[satirlar])
   donus = np.flatnonzero((np.sign(dy[1:]) != np.sign(dy[:-1])) & (np.abs(dy[1:]) > CONFIG["YON_TOLERANSI"])) + 1
   return int((np.sign(dy[donus]) == np.sign(dt[donus])).sum()), len(donus)
# 10. Aday Taraması
# Kod 14 / 41
def aday_listesi(min_girdi=CONFIG["MIN_GIRDI"]):
   G = {}
   for n in range(1, CONFIG["YUVA"] + 1):
       for g in combinations_with_replacement(ONCU_KODLARI, n):
           G.setdefault(tuple(sorted((k, v / n) for k, v in Counter(g).items())), list(g))      # (20_2, 20_2) ile (20_2) aynı modeldir
   ikili = [list(g) for n in (1, 2) for g in combinations(ONCU_KODLARI + list(EK), n) if not set(g) <= set(EK)]
   liste = [("F", g + m, c) for c in CONFIG["RIDGE_CEZA"] for m in ([], *[[k] for k in EK]) for g in G.values()]
   liste += [("H", g, c) for c in CONFIG["RIDGE_CEZA"] for g in G.values()] + [("R", g, c) for c in CONFIG["RIDGE_CEZA"] for g in ikili]
   return [m for m in liste if len(set(m[1])) >= min_girdi]
 
 
carpim = lambda g, ara=" · ": ara.join(k + {1: "", 2: "²", 3: "³"}[v] for k, v in Counter(g).items())
ad_yaz = lambda m: f"{m[0]}({', '.join([carpim(onculler(m[1]), ' + ' if m[0] == 'R' else ' · '), *metrikler(m[1])])})" + (f" c={m[2]}".replace(".", ",") if m[0] != "D" else "")
OGRENILEN = {"F": lambda g: 2 + len(metrikler(g)), "R": lambda g: 2 + len(set(g)), "H": lambda g: 3 + len(set(g))}
 
 
def tablo_yap(modeller, p, q, yon):
   a, b = olc(p, VAL), olc(q, GEL, dilim=4)
   return pd.DataFrame({
       "ADAY": [ad_yaz(m) for m in modeller], "BILGI_AY": [bilgi_ayi(m) for m in modeller], "GIRDI_N": [len(set(m[1])) for m in modeller],
       "OGRENILEN": [OGRENILEN[m[0]](m[1]) for m in modeller], "YON": yon,
       "SKOR": (a["SKOR"] + b["SKOR"]) / 2, "SKOR_ILERI": a["SKOR"], "SKOR_BLOK": b["SKOR"],
       **{k: a[k] for k in ("WMAPE", "EN_KOTU", "MAKS", "IC15", "TREND_KAYBI", "YON1", "KOR1", "YON3", "KOR3", "D1W", "SAPMA", "OYNAKLIK")},
       "BLOK_WMAPE": b["WMAPE"], "BLOK_TREND": b["TREND_KAYBI"], "BLOK_SAPMA": b["SAPMA"]})
 
 
def grupla(modeller):
   """Aynı yapıdaki adaylar tek seferde hesaplanır. Grup: yapı, bilgi ayı, üsse giren metrik, ridge girdi sayısı."""
   ayri = {}
   for m in modeller:
       ayri.setdefault((m[0], bilgi_ayi(m), tuple(metrikler(m[1])) if m[0] != "R" else (), len(set(m[1])) if m[0] != "F" else 0), []).append(m)
   return [(liste, (k[0], [m[1] for m in liste], np.array([m[2] for m in liste]))) for k, liste in ayri.items()]
 
 
def tara(modeller):
   """Tablo ve ham tahminler (aynı sırada)."""
   isler = grupla(modeller)
   P, Q, yon = (np.concatenate(v) for v in zip(*[(ileri(g, VAL), blok_cv(g, GEL), isaret_dogru(g)) for _, g in isler]))
   return tablo_yap([m for liste, _ in isler for m in liste], P, Q, yon), P, Q
 
 
MODEL_LISTESI = aday_listesi()
GRUPLAR, MODEL = grupla(MODEL_LISTESI), {ad_yaz(m): m for m in MODEL_LISTESI}
HAM, P_ILERI, P_BLOK = tara(MODEL_LISTESI)
ADAY = HAM.sort_values("SKOR").reset_index(drop=True)
ELENEN = tara([m for m in aday_listesi(1) if len(set(m[1])) < CONFIG["MIN_GIRDI"]])[0].sort_values("SKOR").reset_index(drop=True) if CONFIG["MIN_GIRDI"] > 1 else ADAY.head(0)     # filtreye takılanlar, yalnız kıyas için
 
SUTUN = ["ADAY", "BILGI_AY", "OGRENILEN", "SKOR", "SKOR_ILERI", "SKOR_BLOK", "WMAPE", "EN_KOTU", "MAKS", "IC15", "KOR1", "KOR3", "D1W", "SAPMA", "BLOK_WMAPE", "BLOK_TREND"]
goster = lambda t, s=SUTUN: display(t[s].style.format({k: lambda v: tr(v) for k in s if t[k].dtype == float}).hide(axis="index"))
print(f"Aday sayısı: {len(ADAY)} (en az {CONFIG['MIN_GIRDI']} girdi filtresine takılan: {len(ELENEN)}) | validasyon {aralik(VAL)} ({len(VAL)} kohort), blok CV {aralik(GEL)} ({len(GEL)} kohort)")
for ad, b in CONFIG["SURUMLER"].items():
   print(f"\nEn geç {b}. ay bilgisiyle ilk 8")
   goster(ADAY[ADAY["BILGI_AY"] <= b].head(8))
# Kod 15 / 41
ML = {"ElasticNet": lambda: ElasticNet(0.05, l1_ratio=0.5), "Huber": lambda: HuberRegressor(alpha=1.0, max_iter=5000), "SVR": lambda: SVR(C=1, epsilon=0.05, gamma=0.1),
     "RandomForest": lambda: RandomForestRegressor(100, min_samples_leaf=2, random_state=0),
     "ExtraTrees": lambda: ExtraTreesRegressor(100, min_samples_leaf=2, random_state=0),
     "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.06, random_state=0)}
 
 
def ml_ileri(yap, b, girdiler):
   A, p = np.column_stack([d[[ON(g) for g in girdiler]].to_numpy(float) * 100, faiz_degisimi(d["AY"], b)]), np.full(len(d), np.nan)
   for kat in katlar(VAL, CONFIG["KAT_AY"]):
       e = bilinen(kat[0], b)
       p[kat] = make_pipeline(StandardScaler(), yap()).fit(A[e], Y[e] * 100).predict(A[kat]).ravel() / 100
   return p
 
 
ml = [{"SÜRÜM": ad, "MODEL": isim, **{k: olc(ml_ileri(yap, b, [k for k in ONCU_KODLARI if oncul_ay(k) <= b]), VAL)[k] for k in ("WMAPE", "EN_KOTU", "MAKS", "KOR1", "KOR3")}}
     for ad, b in CONFIG["SURUMLER"].items() for isim, yap in ML.items()]
display(pd.DataFrame(ml).style.format({k: lambda v: tr(v) for k in ("WMAPE", "EN_KOTU", "MAKS", "KOR1", "KOR3")}).hide(axis="index"))
# 11. Model Seçimi
# Kod 16 / 41
def kapidan_gecen(havuz):
   return havuz[havuz["YON"] & (havuz["EN_KOTU"] <= CONFIG["EN_KOTU_MAX"])]
 
 
def sade_sec(havuz):
   gecen = kapidan_gecen(havuz)
   if gecen.empty:
       raise ValueError("Kapıyı geçen aday yok; sınırları gözden geçirin.")
   yakin = gecen[gecen["SKOR"] <= gecen["SKOR"].min() + CONFIG["YAKINLIK"]]
   return yakin.sort_values(["OGRENILEN", "GIRDI_N", "SKOR"]).iloc[0]["ADAY"]
 
 
for ad, b in CONFIG["SURUMLER"].items():
   havuz = ADAY[ADAY["BILGI_AY"] <= b]
   gecen = kapidan_gecen(havuz)
   print(f"{ad}: {len(havuz)} aday → yönü doğru {int(havuz['YON'].sum())} → kapıyı geçen {len(gecen)} → en iyi skora yakın {(gecen['SKOR'] <= gecen['SKOR'].min() + CONFIG['YAKINLIK']).sum()} → seçilen {sade_sec(havuz)}")
 
SECIM = {ad: sade_sec(ADAY[ADAY["BILGI_AY"] <= b]) for ad, b in CONFIG["SURUMLER"].items()}
MODELLER = {ad: MODEL[a] for ad, a in SECIM.items()}
kart = ADAY.set_index("ADAY").loc[list(SECIM.values())].reset_index()
kart.insert(0, "SÜRÜM", list(SECIM))
goster(kart, ["SÜRÜM"] + SUTUN)
ERKEN, GEC = list(CONFIG["SURUMLER"])
# Yakın alternatifler ve tek öncüllü modeller
# Kod 17 / 41
satirlar = []
for ad, b in CONFIG["SURUMLER"].items():
   gecen = kapidan_gecen(ADAY[ADAY["BILGI_AY"] <= b])
   satirlar.append(kart[kart["SÜRÜM"] == ad].assign(DURUM="seçilen"))
   satirlar.append(gecen[~gecen["ADAY"].str.contains("|".join(EK))].head(1).assign(SÜRÜM=ad, DURUM="başvuru metriksiz en iyi"))
   satirlar.append(gecen[gecen["ADAY"].str[0] == "R"].head(1).assign(SÜRÜM=ad, DURUM="en iyi ridge (R)"))
   satirlar.append(ELENEN[ELENEN["BILGI_AY"] <= b].head(1).assign(SÜRÜM=ad, DURUM="tek öncül + faiz (elendi)"))
goster(pd.concat(satirlar), ["SÜRÜM", "DURUM", "ADAY", "OGRENILEN", "SKOR", "WMAPE", "EN_KOTU", "MAKS", "KOR1", "KOR3", "D1W", "SAPMA", "BLOK_WMAPE", "BLOK_TREND"])
# 12. Formüller
# Kod 18 / 41
def formul(model, egitim=None):
   a, k = katsayilar(model, OLGUN_NO if egitim is None else egitim)
   n, orta = len(onculler(model[1])), {g: d[ON(g)].to_numpy(float)[OLGUN_NO].mean() for g in metrikler(model[1])}
   carpan = np.exp(a[0] + sum(k[g][0] * v for g, v in orta.items()))
   ic = model[1][0] if n == 1 else f"({carpim(onculler(model[1]), ' × ')})^(1/{n})"
   ek = "".join(f" {tr(k[g][0], 5, True)}·({g} − {tr(v, 0 if v > 10 else 4)})" for g, v in orta.items())
   return f"90_12 = {ic} × {tr(carpan, 3)} × exp({tr(k['ΔFaiz'][0], 4, True)}·ΔFaiz{ek})"
 
 
for ad, m in MODELLER.items():
   if m[0] == "F":
       print(f"{ad} | {formul(m)}")
print("\nÖrnek: ΔFaiz +30 puan (2024 başı) ile −8 puan (bugün) arasında aynı gecikmenin 90+'ya dönüşümü")
for ad, m in MODELLER.items():
   if m[0] == "F":
       g = katsayilar(m, OLGUN_NO)[1]["ΔFaiz"][0]
       print(f"  {ad}: faiz etkisi {tr((np.exp(30 * g) - 1) * 100, 1, True)}% ve {tr((np.exp(-8 * g) - 1) * 100, 1, True)}%")
 
# Katsayılar her katta yeniden öğrenildi: kararlı mı?
kat_kat = pd.DataFrame([{"KAT": aralik(kat), **{f"{ad}: eğitim": len(bilinen(kat[0], bilgi_ayi(m))) for ad, m in MODELLER.items() if m[0] == "F"},
                        **{f"{ad}: {g} etkisi": v[0] * (1000 if g == "KKB" else 100) for ad, m in MODELLER.items() if m[0] == "F" for g, v in katsayilar(m, bilinen(kat[0], bilgi_ayi(m)))[1].items()}}
                       for kat in katlar(VAL, CONFIG["KAT_AY"]) + katlar(OOT, CONFIG["KAT_AY"])])
print("\nKat kat katsayılar: ΔFaiz 1 puan artınca (KKB 10 puan artınca) dönüşüm yüzde kaç değişiyor?")
display(kat_kat.style.format({k: lambda v: tr(v, 2, True) for k in kat_kat.columns if k.endswith("etkisi")}).hide(axis="index"))
# 13. Performans Tablosu ve Grafik
# Kod 19 / 41
WF = {ad: ileri(m, VAL) for ad, m in MODELLER.items()}
for ad, m in MODELLER.items():
   WF[ad][OOT] = ileri(m, OOT)[OOT]                 # OOT ilk kez burada açılır
 
DONEMLER = {"Validasyon": VAL, "OOT": OOT, "Val + OOT": VO}
 
 
def perf_satiri(ad, p):
   satirlar = []
   for donem, s in DONEMLER.items():
       o = olc(p, s)
       satirlar.append({"MODEL": ad, "DÖNEM": donem, "N": len(s), **{k: o.get(k, np.nan) for k in ("WMAPE", "MAKS", "IC10", "IC15", "SAPMA", "YON1", "KOR1", "YON3", "KOR3", "D1W")},
                        "YÜKSEK TAHMİN": f"{int((p[s] > Y[s]).sum())}/{len(s)}"})
   return satirlar
 
 
PF = {k: (lambda v: tr(v)) for k in ("WMAPE", "MAKS", "IC10", "IC15", "SAPMA", "YON1", "KOR1", "YON3", "KOR3", "D1W")}
PERF = pd.DataFrame([s for ad, p in WF.items() for s in perf_satiri(ad, p)])
display(PERF.style.format(PF, na_rep="-").hide(axis="index"))
 
zaman = lambda s: d["AY"].iloc[s].dt.to_timestamp()
 
 
def eksen_duzenle(ax, baslik):
   ax.yaxis.set_major_formatter(PCT_AX)
   ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
   ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
   ax.set_title(baslik, loc="left", fontweight="bold", fontsize=13)
   ax.grid(axis="y", alpha=0.3)
   ax.spines[["top", "right"]].set_visible(False)
 
 
fig, ax = plt.subplots(figsize=(16, 5.5))
ax.axvspan(zaman(OOT).iloc[0] - pd.Timedelta(days=15), zaman(OOT).iloc[-1] + pd.Timedelta(days=15), color=RENK["OOT"], lw=0)
ax.plot(zaman(OLGUN_NO), Y[OLGUN_NO] * 100, color=RENK["GERCEK"], lw=2.6, marker="o", ms=4, label="Gerçekleşen")
for ad, p in WF.items():
   ax.plot(zaman(VO), p[VO] * 100, color=RENK[ad], lw=2, marker="o", ms=3, label=f"{ad} (val. %{tr(olc(p, VAL)['WMAPE'])}, OOT %{tr(olc(p, OOT)['WMAPE'])})")
ax.set_ylim(0.8, None)
eksen_duzenle(ax, "Gerçekleşen ve ileri yürüyen tahminler (gölgeli alan: OOT)")
ax.legend(loc="upper left", frameon=False)
plt.tight_layout()
plt.show()
# 14. Güncel Model ile Kıyas
# Kod 20 / 41
GUNCEL_MODEL = {
   2023: [1.54, 1.86, 1.95, 1.71, 1.83, 1.87, 2.25, 2.23, 2.06, 2.08, 2.08, 2.03],
   2024: [1.9, 1.8, 1.8, 1.58, 2.13, 2.35, 2.48, 2.3, 2.01, 2.26, 2.24, 1.78],
   2025: [1.59, 1.54, 1.76, 1.91, 1.76, 1.78, 1.93, 2.09, 2.05, 2.13, 1.87, 1.81],
   2026: [1.83, 1.65, 1.69, 1.77, 1.92, 2.09, 2.84]}
guncel = {yil * 100 + ay: v / 100 for yil, dizi in GUNCEL_MODEL.items() for ay, v in enumerate(dizi, 1)}
G = np.array([guncel.get(k, np.nan) for k in DONEM])
 
 
def naif_tahmin(b, son=6):
   p = np.full(len(d), np.nan)
   for k in VO:
       p[k] = Y[bilinen(k, b)[-son:]].mean()
   return p
 
 
NAIF = naif_tahmin(CONFIG["SURUMLER"][GEC])
ESKI_MODEL = {ERKEN: ("D", ["20_2", "20_2", "30_2"], 0.45), GEC: ("D", ["20_4", "20_4", "45_4"], 0.50)}          # V25'in seçilmiş modelleri (faizsiz)
ESKI_WF = {ad: ileri(m, VAL) for ad, m in ESKI_MODEL.items()}
for ad, m in ESKI_MODEL.items():
   ESKI_WF[ad][OOT] = ileri(m, OOT)[OOT]
KIYAS = pd.DataFrame([s for ad, p in {**{f"V26 {a}": p for a, p in WF.items()}, **{f"V25 {a} (faizsiz)": p for a, p in ESKI_WF.items()}, "Güncel model": G, "Naif (son 6 kohort ort.)": NAIF}.items() for s in perf_satiri(ad, p)])
display(KIYAS.sort_values("DÖNEM", key=lambda k: k.map({x: i for i, x in enumerate(DONEMLER)}), kind="stable").style.format(PF, na_rep="-").hide(axis="index"))
 
donus = pd.DataFrame([{"MODEL": ad, "Validasyon": "{}/{}".format(*donus_noktasi(p, VAL)), "Validasyon + OOT": "{}/{}".format(*donus_noktasi(p, VO))} for ad, p in {**{f"V26 {a}": p for a, p in WF.items()}, **{f"V25 {a} (faizsiz)": p for a, p in ESKI_WF.items()}, "Güncel model": G, "Naif": NAIF}.items()])
print("Dönüş noktası: aylık yön değiştiğinde yeni yönü bilme")
display(donus.style.hide(axis="index"))
# Kod 21 / 41
HATA = pd.DataFrame({"KOHORT": DONEM[VO], "BÖLGE": np.where(np.isin(VO, OOT), "OOT", "Val."), "GERÇEKLEŞEN": Y[VO] * 100,
                    **{ad: p[VO] * 100 for ad, p in WF.items()}, "Güncel": G[VO] * 100,
                    **{f"{ad} fark %": (p[VO] / Y[VO] - 1) * 100 for ad, p in WF.items()}, "Güncel fark %": (G[VO] / Y[VO] - 1) * 100})
farklar = [k for k in HATA.columns if k.endswith("fark %")]
boya = lambda v: "color:#C8102E;font-weight:bold" if abs(v) > CONFIG["KABUL_SINIRI"] else ""
print(f"Kohort kohort fark (kırmızı: ±%{CONFIG['KABUL_SINIRI']:.0f} dışında)")
display(HATA.style.format({**{k: lambda v: tr(v, 2) for k in ["GERÇEKLEŞEN", *WF, "Güncel"]}, **{k: lambda v: tr(v, 0, True) for k in farklar}}).map(boya, subset=farklar).hide(axis="index"))
# 15. İstatistiksel Testler
# Kod 22 / 41
hac = lambda y, X, L: sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L})
UFUK = {ad: CONFIG["HEDEF_OLGUNLASMA_AY"] - bilgi_ayi(m) for ad, m in MODELLER.items()}        # tahmin ufku (ay)
 
 
def hln_dm(fark, h):
   """Diebold-Mariano, Harvey-Leybourne-Newbold küçük örneklem düzeltmesiyle (iki yönlü p)."""
   n = len(fark)
   t = hac(fark, np.ones(n), h - 1).tvalues[0] * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
   return 2 * stats.t.sf(abs(t), n - 1)
 
 
def pesaran_timmermann(y, p):
   """Aylık yön isabeti, yönler bağımsız olsaydı beklenenden yüksek mi? (tek yönlü p)"""
   dy, dp = np.diff(y), np.diff(p)
   buyuk = np.abs(dy) > CONFIG["YON_TOLERANSI"]
   a, b, n = dy[buyuk] > 0, dp[buyuk] > 0, buyuk.sum()
   py, pp = a.mean(), b.mean()
   beklenen = py * pp + (1 - py) * (1 - pp)
   v = beklenen * (1 - beklenen) / n - ((2 * py - 1) ** 2 * pp * (1 - pp) + (2 * pp - 1) ** 2 * py * (1 - py)) / n - 4 * py * pp * (1 - py) * (1 - pp) / n ** 2
   return stats.norm.sf(((a == b).mean() - beklenen) / np.sqrt(v)) if v > 0 else np.nan
 
 
def fisher_yon(y, p, k):
   a, b = y[k:] > y[:-k], p[k:] > p[:-k]
   return stats.fisher_exact([[(a & b).sum(), (a & ~b).sum()], [(~a & b).sum(), (~a & ~b).sum()]], alternative="greater")[1]
 
 
def blok_bootstrap(fark, blok=6, tekrar=5000):
   rng, n = np.random.default_rng(25), len(fark)
   bas = rng.integers(0, n - blok + 1, (tekrar, int(np.ceil(n / blok))))
   return np.quantile(fark[(bas[..., None] + np.arange(blok)).reshape(tekrar, -1)[:, :n]].mean(axis=1), [0.05, 0.95])
 
 
def mincer_zarnowitz(y, p):
   m = hac(y, sm.add_constant(p), 6)
   return m.params, float(m.f_test((np.eye(2), np.array([0, 1]))).pvalue)
 
 
def test_satirlari(ad, p):
   """(test, soru, değer, geçti mi) listesi. Geçti: None ise yalnız bilgi."""
   y, t, g, h = Y[VO] * 100, p[VO] * 100, G[VO] * 100, UFUK[ad]
   e, fark, naif = t - y, np.abs(g - y) - np.abs(t - y), np.abs(NAIF[VO] * 100 - y) - np.abs(t - y)
   alt, ust = blok_bootstrap(fark)
   dm, dm_n, mz = hln_dm(fark, h), hln_dm(naif, h), mincer_zarnowitz(y, t)
   kapsama = hac(y - t, sm.add_constant(g - t), h - 1).pvalues[1]
   u2 = np.sqrt(np.mean((t[1:] - y[1:]) ** 2) / np.mean((y[:-1] - y[1:]) ** 2))
   sapma = hac(e, np.ones(len(e)), 6).pvalues[0]
   lb = acorr_ljungbox(e, lags=[6])["lb_pvalue"].iloc[0]
   log_hata = np.log(t / y)
   with warnings.catch_warnings():
       warnings.simplefilter("ignore")                                   # KPSS tablo sınırında p'yi yuvarladığını söyler
       adf, kps = adfuller(log_hata, maxlag=1, autolag=None)[1], kpss(log_hata, regression="c", nlags=2)[1]
   P = lambda v: f"p = {tr(v, 3)}"
   pt, f1, f3 = pesaran_timmermann(y / 100, t / 100), fisher_yon(y, t, 1), fisher_yon(y, t, 3)
   wil, isaret = stats.wilcoxon(fark).pvalue, stats.binomtest(int((fark > 0).sum()), len(fark)).pvalue
   iyi = fark.mean() > 0
   return [
       ("Diebold-Mariano (HLN)", "Güncel modelden iyi mi?", f"{tr(fark.mean(), 3, True)} yp, {P(dm)}", bool(iyi and dm < 0.05)),
       ("Wilcoxon", "Güncel modelden iyi mi? (sıra)", P(wil), bool(iyi and wil < 0.05)),
       ("İşaret testi", "Kaç kohortta daha yakın?", f"{int((fark > 0).sum())}/{len(fark)}, {P(isaret)}", bool(iyi and isaret < 0.05)),
       ("Blok bootstrap", "Hata kazancının %90 aralığı", f"{tr(alt, 2, True)} … {tr(ust, 2, True)} yp", bool(alt > 0)),
       ("Kapsama testi", "Güncel modelde bizde olmayan bilgi var mı?", P(kapsama), bool(kapsama >= 0.05)),
       ("Diebold-Mariano (HLN)", "Son 6 kohort ortalamasından iyi mi?", f"{tr(naif.mean(), 3, True)} yp, {P(dm_n)}", bool(naif.mean() > 0 and dm_n < 0.05)),
       ("Pesaran-Timmermann", "Aylık yön isabeti şans mı?", P(pt), bool(pt < 0.05)),
       ("Fisher, 1 aylık", "Aynı soru, kesin test", P(f1), bool(f1 < 0.05)),
       ("Fisher, 3 aylık", "3 aylık yön isabeti şans mı?", P(f3), bool(f3 < 0.05)),
       ("Theil U2", "Geçen kohortu kopyalamaktan iyi mi? (< 1)", tr(u2, 2), bool(u2 < 1)),
       ("Ortalama sapma (HAC)", "Sürekli yüksek ya da düşük mü?", f"{tr(e.mean(), 2, True)} yp, {P(sapma)}", bool(sapma >= 0.05)),
       ("Mincer-Zarnowitz (HAC)", "Tahmin tarafsız mı?", f"eğim {tr(mz[0][1], 2)}, {P(mz[1])}", bool(mz[1] >= 0.05)),
       ("Ljung-Box (6)", "Hatalar birbirini izliyor mu?", P(lb), bool(lb >= 0.05)),
       ("ADF (1 gecikme)", "Hata durağan mı?", P(adf), bool(adf < 0.05)),
       ("KPSS", "Hata durağan mı? (tersten)", P(kps), bool(kps >= 0.05)),
       ("Shapiro-Wilk", "Hatalar normal dağılıyor mu?", P(stats.shapiro(e).pvalue), bool(stats.shapiro(e).pvalue >= 0.05)),
       ("Breusch-Pagan", "Hatanın büyüklüğü sabit mi?", P(het_breuschpagan(e, sm.add_constant(t))[1]), bool(het_breuschpagan(e, sm.add_constant(t))[1] >= 0.05)),
   ]
 
 
TEST_LISTE = {ad: test_satirlari(ad, p) for ad, p in WF.items()}
TEST = pd.DataFrame([(x[0], x[1], *[v for ad in MODELLER for v in (TEST_LISTE[ad][i][2], "geçti" if TEST_LISTE[ad][i][3] else "kaldı")]) for i, x in enumerate(TEST_LISTE[ERKEN])],
                   columns=["TEST", "SORU", *[k for ad in MODELLER for k in (ad, f"{ad} sonuç")]])
display(TEST.style.map(lambda v: "color:#C8102E;font-weight:bold" if v == "kaldı" else "color:#22805F" if v == "geçti" else "").hide(axis="index"))
# Faizin katkısı gerçek mi?
# Kod 23 / 41
from statsmodels.stats.outliers_influence import variance_inflation_factor
 
satirlar = []
for ad, m in MODELLER.items():
   taban, us, _ = girdi_hazirla(m, d)
   adlar = ["ΔFaiz", *metrikler(m[1])]
   for ornek, s in {"Geliştirme dönemi": GEL, "Bütün olgun kohortlar": OLGUN_NO}.items():
       X = sm.add_constant(us[s])
       t = hac(np.log(Y[s] / taban[0, s]), X, 6)
       for i, g in enumerate(adlar, 1):
           olcek = 10 if g == "KKB" else 1
           satirlar.append({"MODEL": ad, "ÖRNEK": ornek, "N": len(s), "GİRDİ": g, "ETKİ": f"{olcek if g in ('ΔFaiz', 'KKB') else 1} puan → {tr(t.params[i] * olcek * 100, 2, True)}%",
                            "HAC p": t.pvalues[i], "R²": t.rsquared, "VIF": variance_inflation_factor(X, i)})
FAIZ_TEST = pd.DataFrame(satirlar)
display(FAIZ_TEST.style.format({"HAC p": lambda v: tr(v, 4), "R²": lambda v: tr(v, 2), "VIF": lambda v: tr(v, 2)}).hide(axis="index"))
 
satirlar = []
for ad, p in WF.items():
   q, h = ESKI_WF[ad], UFUK[ad]
   fark = (np.abs(q[VO] - Y[VO]) - np.abs(p[VO] - Y[VO])) * 100
   cw = hac(((Y[VO] - q[VO]) ** 2 - (Y[VO] - p[VO]) ** 2 + (q[VO] - p[VO]) ** 2) * 1e4, np.ones(len(VO)), h - 1).tvalues[0]
   satirlar.append({"SÜRÜM": ad, "Hata kazancı (yp)": tr(fark.mean(), 3, True), "Daha yakın": f"{int((fark > 0).sum())}/{len(VO)}", "Diebold-Mariano p": tr(hln_dm(fark, h), 3), "Clark-West p": tr(stats.t.sf(cw, len(VO) - 1), 3)})
print("V25'e karşı V26 (validasyon + OOT)")
display(pd.DataFrame(satirlar).style.hide(axis="index"))
 
satirlar = []
for ad, m in MODELLER.items():
   for etiket, model in {"seçilen": m, **({"başvuru metriği çıkarılırsa": (m[0], onculler(m[1]), m[2])} if metrikler(m[1]) else {}), "faiz de çıkarılırsa (ortanca oran)": ("D", onculler(m[1]), 0.50)}.items():
       p = ileri(model, VAL)
       p[OOT] = ileri(model, OOT)[OOT]
       satirlar.append({"SÜRÜM": ad, "MODEL": etiket, "Validasyon": olc(p, VAL)["WMAPE"], "OOT": olc(p, OOT)["WMAPE"], "Blok CV": olc(blok_cv(model, GEL), GEL, 4)["WMAPE"], "SKOR": (olc(p, VAL)["SKOR"] + olc(blok_cv(model, GEL), GEL, 4)["SKOR"]) / 2})
print("Her girdinin katkısı: girdi çıkarılınca hata (WMAPE)")
display(pd.DataFrame(satirlar).style.format({k: lambda v: tr(v) for k in ("Validasyon", "OOT", "Blok CV", "SKOR")}).hide(axis="index"))
# 16. Veri Sızıntısı ve Aşırı Uyum Testleri
# Kod 24 / 41
def gelecek_boz(T, rng):
   veri = d.copy()
   gec = (veri["HEDEF_ERISIM"] >= T).to_numpy()
   veri.loc[gec, HEDEF] = rng.uniform(0.001, 0.2, gec.sum())
   for k in ONCU_KODLARI:
       gec = (veri["AY"] + oncul_ay(k) >= T).to_numpy()
       veri.loc[gec, ON(k)] = rng.uniform(0.001, 0.2, gec.sum())
   faiz = FAIZ.copy()
   faiz[faiz.index >= T] = rng.uniform(5, 90, (faiz.index >= T).sum())
   return faiz_ekle(veri, faiz)
 
 
def sizinti_testi(model, tekrar=10, **secenek):
   rng, fark = np.random.default_rng(25), 0
   for k in VO:
       temiz = ileri(model, [k], kat_ay=1, **secenek)[k]
       for _ in range(tekrar):
           fark = max(fark, abs(temiz - ileri(model, [k], kat_ay=1, veri=gelecek_boz(d["AY"].iloc[k] + bilgi_ayi(model) + 1, rng), **secenek)[k]))
   return fark
 
 
def sizintili_egitim(kohort_no, b, veri):
   """Bilerek yanlış: 12 ayı henüz dolmamış kohortları da eğitime alır."""
   return np.arange(kohort_no)
 
 
SIZINTI, KARISTIRMA = {}, {}
for ad, m in MODELLER.items():
   fark = SIZINTI[ad] = sizinti_testi(m)
   print(f"{ad}: en büyük tahmin farkı {fark:.0e} → {'TEMİZ' if fark == 0 else 'SIZINTI'}")
KONTROL = sizinti_testi(MODELLER[ERKEN], 3, egitim_sec=sizintili_egitim)
print(f"Kontrol (bilerek sızıntılı): {KONTROL:.1e} → test sızıntıyı {'yakalıyor' if KONTROL > 0 else 'YAKALAYAMIYOR'}\n")
 
rng = np.random.default_rng(25)
for ad, m in MODELLER.items():
   sonuc = []
   for _ in range(200):
       veri = d.copy()
       veri.loc[OLGUN_NO, HEDEF] = rng.permutation(Y[OLGUN_NO])
       y = veri[HEDEF].to_numpy(float)
       sonuc.append(wmape(y[VAL], ileri(m, VAL, veri=veri)[VAL]))
   gercek_w = olc(WF[ad], VAL)["WMAPE"]
   KARISTIRMA[ad] = (sum(s <= gercek_w for s in sonuc) + 1) / (len(sonuc) + 1)
   print(f"{ad}: hedef karıştırılınca WMAPE ortalama %{tr(np.mean(sonuc))} (gerçekte %{tr(gercek_w)}); gerçekten iyi çıkan {sum(s <= gercek_w for s in sonuc)}/200")
# Kod 25 / 41
def en_iyi_skor(veri=None):
   """Aramanın tamamını yapar; her sürüm için ulaşılan en iyi SKOR."""
   skor = {}
   for _, grup in GRUPLAR:
       ay = bilgi_ayi(grup)
       s = ((olc(ileri(grup, VAL, veri=veri), VAL)["SKOR"] + olc(blok_cv(grup, GEL, veri=veri), GEL, 4)["SKOR"]) / 2).min()
       skor[ay] = min(s, skor.get(ay, np.inf))
   return {b: min(v for ay, v in skor.items() if ay <= b) for b in CONFIG["SURUMLER"].values()}
 
 
def sahte_girdi(rng):
   """Bütün girdiler aynı miktarda zamanda kaydırılır: aralarındaki ilişki korunur, hedefle bağları kopar."""
   veri, kay = d.copy(), int(rng.integers(5, len(OLGUN_NO) - 5))
   for k in [*map(ON, ONCU_KODLARI), *EK.values(), *[FAIZ_KOL(b) for b in range(2, SON_AY + 1)]]:
       gurultu = np.exp(rng.normal(0, 0.03, len(OLGUN_NO))) if k.startswith("KK_TAKIP") else 1
       veri.loc[OLGUN_NO, k] = np.roll(d[k].to_numpy(float)[OLGUN_NO], kay) * gurultu
   return veri
 
 
SAHTE_P, SAHTE_N = {}, 100
rng = np.random.default_rng(25)
gercek_s, sahte = en_iyi_skor(), [en_iyi_skor(sahte_girdi(rng)) for _ in range(SAHTE_N)]
for ad, b in CONFIG["SURUMLER"].items():
   s = np.array([v[b] for v in sahte])
   SAHTE_P[ad] = ((s <= gercek_s[b]).sum() + 1) / (len(s) + 1)
   print(f"{ad}: gerçek veride en iyi SKOR {tr(gercek_s[b])} | sahte girdilerle en iyi {tr(s.min())}, ortanca {tr(np.median(s))} | gerçeğe ulaşan {int((s <= gercek_s[b]).sum())}/{SAHTE_N}")
# Kod 26 / 41
def zamaninda_secim(b):
   """Her katta: yalnız o gün sonucu bilinen kohortlarda blok CV ile en iyi model seçilir ve o kat tahmin edilir."""
   p, kayit = np.full(len(d), np.nan), []
   for kat in katlar(VAL, CONFIG["KAT_AY"]) + katlar(OOT, CONFIG["KAT_AY"]):
       e = bilinen(kat[0], b)
       if len(e) < 8:
           continue
       skorlar = [(s, m) for liste, grup in GRUPLAR if bilgi_ayi(grup) <= b for s, m in zip(olc(blok_cv(grup, e), e)["SKOR"], liste)]
       m = min(skorlar, key=lambda v: v[0])[1]
       p[kat] = ileri(m, kat)[kat]
       kayit.append({"KAT": aralik(kat), "BİLİNEN KOHORT": len(e), "O GÜN SEÇİLEN": ad_yaz(m), "O GÜNKÜ SEÇİMİN HATASI %": wmape(Y[kat], p[kat])})
   return p, pd.DataFrame(kayit)
 
 
for ad, b in CONFIG["SURUMLER"].items():
   p, kayit = zamaninda_secim(b)
   kayit["SABİT MODELİN HATASI %"] = [wmape(Y[k], WF[ad][k]) for k in katlar(VAL, CONFIG["KAT_AY"]) + katlar(OOT, CONFIG["KAT_AY"]) if np.isfinite(p[k]).all()]
   print(f"{ad} (sabit model: {SECIM[ad]})")
   display(kayit.style.format({k: lambda v: tr(v) for k in kayit.columns[3:]}).hide(axis="index"))
# Kod 27 / 41
def dene(ad, model, kat_ay=None, bas=0, son_oot=None, ambargo=0):
   secim = bilinen if not bas else (lambda k, b, veri=None: bilinen(k, b, veri)[bilinen(k, b, veri) >= bas])
   p = ileri(model, VAL, kat_ay, egitim_sec=secim)
   oot = OOT if son_oot is None else OLGUN_NO[-son_oot:]
   p[oot] = ileri(model, oot, kat_ay, egitim_sec=secim)[oot]
   val = np.setdiff1d(VAL, oot)
   gecerli = val[np.isfinite(p[val])]
   o = olc(p, gecerli)
   return {"DENEME": ad, "VAL N": len(gecerli), **{k: o[k] for k in ("WMAPE", "SAPMA", "KOR1", "KOR3")}, "OOT WMAPE": wmape(Y[oot], p[oot]),
           "BLOK WMAPE": olc(blok_cv(model, GEL, kat_ay, ambargo=ambargo), GEL)["WMAPE"]}
 
 
duyarli = []
for ad, m in MODELLER.items():
   duyarli += [dene(f"{ad}: seçilen", m)] + [dene(f"{ad}: {k} aylık kat", m, kat_ay=k) for k in (1, 2) if k != CONFIG["KAT_AY"]]
   duyarli += [dene(f"{ad}: OOT {n} ay", m, son_oot=n) for n in (3, 4) if n != CONFIG["OOT_AY"]]
   duyarli += [dene(f"{ad}: ilk 3 ay eğitimden atılırsa", m, bas=3), dene(f"{ad}: blok CV'de 3 ay ambargo", m, ambargo=3)]
   duyarli += [dene(f"{ad}: ceza c = {tr(c)}", (m[0], m[1], c)) for c in CONFIG["RIDGE_CEZA"] if c != m[2]]
   for pencere in ((6,), (9,), (12,), (6, 12)):
       with faiz_penceresi(pencere):
           duyarli.append(dene(f"{ad}: faiz penceresi {' ve '.join(map(str, pencere))} ay", m))
display(pd.DataFrame(duyarli).style.format({k: lambda v: tr(v) for k in ("WMAPE", "SAPMA", "KOR1", "KOR3", "OOT WMAPE", "BLOK WMAPE")}).hide(axis="index"))
 
# Ağırlıklar ve kohortlar oynatılınca hangi öncül grubu kazanıyor?
def secim_kararliligi(b, tekrar=200):
   """Ağırlıklar rastgele oynatılır, her sınavdan 2 aylık bir blok atılır; aynı seçim kuralı yeniden uygulanır."""
   rng, w0, say = np.random.default_rng(25), np.array(list(CONFIG["AGIRLIK"].values())), Counter()
   sec = (HAM["BILGI_AY"] <= b).to_numpy() & HAM["YON"].to_numpy()
   t, P, Q = HAM.loc[sec, ["ADAY", "OGRENILEN", "GIRDI_N", "YON"]], P_ILERI[sec], P_BLOK[sec]
   val_kat, gel_kat = katlar(VAL, 2), katlar(GEL, 2)
   for _ in range(tekrar):
       w = rng.dirichlet(w0 * 20)
       x = olc(P, np.setdiff1d(VAL, val_kat[rng.integers(len(val_kat))]))
       z = olc(Q, np.setdiff1d(GEL, gel_kat[rng.integers(len(gel_kat))]), 4)
       skor = sum(a * (x[k] + z[k]) / 2 for a, k in zip(w, CONFIG["AGIRLIK"]))
       try:
           say[sade_sec(t.assign(SKOR=skor, EN_KOTU=x["EN_KOTU"]))] += 1
       except ValueError:
           say["kapıyı geçen yok"] += 1
   return pd.Series(say).sort_values(ascending=False) / tekrar * 100
 
 
KARARLILIK = {ad: secim_kararliligi(b) for ad, b in CONFIG["SURUMLER"].items()}
for ad, s in KARARLILIK.items():
   print(f"\n{ad}: ağırlıklar ve kohortlar 200 kez oynatılınca kazananlar")
   print("  " + " | ".join(f"{a} %{v:.0f}" for a, v in s.head(4).items()))
# Kod 28 / 41
def sahte_faiz(rng, blok=6):
   """Politika faizinin aylık değişimleri 6 aylık bloklar hâlinde karıştırılır; serinin yönü de rastgele çevrilir."""
   degisim, parcalar = np.diff(FAIZ.to_numpy()), []
   while sum(map(len, parcalar)) < len(degisim):
       i = rng.integers(0, len(degisim) - blok + 1)
       parcalar.append(degisim[i:i + blok])
   return pd.Series(np.r_[FAIZ.iloc[0], FAIZ.iloc[0] + np.cumsum(np.concatenate(parcalar)[:len(degisim)] * rng.choice([-1, 1]))], index=FAIZ.index)
 
 
PLASEBO = {}
for ad, m in MODELLER.items():
   rng, gercek_w = np.random.default_rng(25), olc(WF[ad], VAL)["WMAPE"]
   s = np.array([olc(ileri(m, VAL, veri=faiz_ekle(d.copy(), sahte_faiz(rng))), VAL)["WMAPE"] for _ in range(200)])
   PLASEBO[ad] = ((s <= gercek_w).sum() + 1) / 201
   print(f"{ad}: gerçek faizle WMAPE %{tr(gercek_w)} | sahte faizlerle ortanca %{tr(np.median(s))}, en iyi %{tr(s.min())} | gerçekten iyi çıkan {int((s <= gercek_w).sum())}/200 (p = {tr(PLASEBO[ad], 3)})")
# 17. Puan Kartı (100 üzerinden)
# Kod 29 / 41
def genisleyen_ortalama(b):
   """En yalın sızıntısız tahmin: o gün sonucu bilinen bütün kohortların ortalaması."""
   p = np.full(len(d), np.nan)
   for kat in katlar(VAL, CONFIG["KAT_AY"]) + katlar(OOT, CONFIG["KAT_AY"]):
       p[kat] = Y[bilinen(kat[0], b)].mean()
   return p
 
 
def duyarlilik(model):
   """Ayar değişince WMAPE en çok kaç puan artıyor? Kıyas hep aynı kohortlarda."""
   p0, q0 = ileri(model, VAL), blok_cv(model, GEL)
   artis = lambda p, p0, s: wmape(Y[s], p[s]) - wmape(Y[s], p0[s])
   p3 = ileri(model, VAL, egitim_sec=lambda k, b, veri=None: bilinen(k, b, veri)[bilinen(k, b, veri) >= 3])
   ortak, diger = VAL[np.isfinite(p3[VAL])], 3 - CONFIG["KAT_AY"]
   sonuc = {}
   for pencere in ((6,), (9,), (12,), (6, 12)):
       with faiz_penceresi(pencere):
           sonuc[f"faiz penceresi {' ve '.join(map(str, pencere))}"] = max(artis(ileri(model, VAL), p0, VAL), artis(blok_cv(model, GEL), q0, GEL))
   return {**sonuc, f"{diger} aylık kat": max(artis(ileri(model, VAL, diger), p0, VAL), artis(blok_cv(model, GEL, diger), q0, GEL)),
           "ilk 3 ay eğitimden atılırsa": artis(p3, p0, ortak), "blok CV'de 3 ay ambargo": artis(blok_cv(model, GEL, ambargo=3), q0, GEL)}
 
 
dogrusal = lambda v, tam, sifir: float(np.clip((v - sifir) / (tam - sifir), 0, 1))
kucuk_p = lambda p: 1.0 if p <= 0.05 else 0.5 if p <= 0.10 else 0.0
buyuk_p = lambda p: 1.0 if p >= 0.05 else 0.5 if p >= 0.01 else 0.0
 
 
def puan_karti(ad):
   """(grup, ölçü, ağırlık, tam puan sınırı, sıfır puan sınırı, değer, alınan oran)"""
   model, p = MODELLER[ad], WF[ad]
   v, o, hepsi, blok, gv, go = olc(p, VAL), olc(p, OOT), olc(p, VO), olc(blok_cv(model, GEL), GEL, 4), olc(G, VAL), olc(G, OOT)
   fark = (np.abs(G[VO] - Y[VO]) - np.abs(p[VO] - Y[VO])) * 100
   e, naif = (p[VO] - Y[VO]) * 100, genisleyen_ortalama(CONFIG["SURUMLER"][ad])
   dm, r2 = hln_dm(fark, UFUK[ad]), 1 - ((p[VO] - Y[VO]) ** 2).sum() / ((naif[VO] - Y[VO]) ** 2).sum()
   bilinen_donus, donus_n = donus_noktasi(p, VO)
   kararli = sum(y for a, y in KARARLILIK[ad].items() if a in MODEL and set(MODEL[a][1]) == set(model[1]))
   satirlar = []
 
   def ekle(grup, olcu, agirlik, deger, tam, sifir, oran=None):
       satirlar.append((grup, olcu, agirlik, tam, sifir, float(deger), dogrusal(deger, tam, sifir) if oran is None else oran))
 
   ekle("Hata", "Validasyon WMAPE", 8, v["WMAPE"], 10, 20)
   ekle("Hata", "OOT WMAPE", 8, o["WMAPE"], 10, 20)
   ekle("Hata", "Validasyonun kötü yarısı", 4, v["EN_KOTU"], 15, 25)
   ekle("Hata", "±%15 içinde kalan kohort (%)", 6, hepsi["IC15"], 80, 50)
   ekle("Hata", "Blok CV WMAPE", 4, blok["WMAPE"], 10, 20)
   ekle("Trend", "Dönüş noktası isabeti (%)", 6, 100 * bilinen_donus / donus_n, 75, 50)
   ekle("Trend", "1 aylık yön isabeti (%)", 4, hepsi["YON1"], 75, 50)
   ekle("Trend", "3 aylık yön isabeti (%)", 4, hepsi["YON3"], 75, 50)
   ekle("Trend", "1 aylık değişim korelasyonu", 3, hepsi["KOR1"], 80, 30)
   ekle("Trend", "3 aylık değişim korelasyonu", 3, hepsi["KOR3"], 80, 30)
   ekle("Trend", "Aylık değişim hatası (D1W)", 3, hepsi["D1W"], 45, 90)
   ekle("Trend", "Oynaklık farkı", 2, abs(hepsi["OYNAKLIK"] - 100), 15, 50)
   ekle("Güncel modele karşı", "Validasyonda iyileşme (%)", 5, 100 * (1 - v["WMAPE"] / gv["WMAPE"]), 10, -10)
   ekle("Güncel modele karşı", "OOT'de iyileşme (%)", 5, 100 * (1 - o["WMAPE"] / go["WMAPE"]), 10, -10)
   ekle("Güncel modele karşı", "Diebold-Mariano p", 5, dm, 0.10, 0.50, None if fark.mean() > 0 else 0.0)
   pt, sapma, mz = pesaran_timmermann(Y[VO], p[VO]), hac(e, np.ones(len(e)), 6).pvalues[0], mincer_zarnowitz(Y[VO] * 100, p[VO] * 100)[1]
   ekle("İstatistik", "Pesaran-Timmermann p", 4, pt, 0.05, 0.10, kucuk_p(pt))
   ekle("İstatistik", "R², ortalamaya karşı", 4, r2, 0.50, 0)
   ekle("İstatistik", "Ortalama sapma p", 3, sapma, 0.05, 0.01, buyuk_p(sapma))
   ekle("İstatistik", "Mincer-Zarnowitz p", 4, mz, 0.05, 0.01, buyuk_p(mz))
   ekle("Sağlamlık", "Hedef karıştırma p", 3, KARISTIRMA[ad], 0.05, 0.10, kucuk_p(KARISTIRMA[ad]))
   ekle("Sağlamlık", "Sahte girdilerle arama p", 4, SAHTE_P[ad], 0.05, 0.10, kucuk_p(SAHTE_P[ad]))
   ekle("Sağlamlık", "Seçim kararlılığı (%)", 3, kararli, 50, 20)
   ekle("Sağlamlık", "Duyarlılık: en büyük artış (puan)", 3, max(duyarlilik(model).values()), 2, 8)
   ekle("Sağlamlık", "OOT − validasyon farkı (puan)", 2, o["WMAPE"] - v["WMAPE"], 2, 10)
   return satirlar
 
 
GECME_NOTU = 85
KOSUL = pd.DataFrame({ad: {"Geleceği bozma farkı 0": SIZINTI[ad] == 0, "Test bilerek konan sızıntıyı yakalıyor": KONTROL > 0,
                          "90+ girdi yok": not any("_90_" in ON(g) for g in m[1]), f"En az {CONFIG['MIN_GIRDI']} farklı girdi": len(set(m[1])) >= CONFIG["MIN_GIRDI"],
                          "Katsayı yönleri doğru": isaret_dogru(m), "OOT seçimde kullanılmadı": not set(OOT) & set(np.r_[VAL, GEL])} for ad, m in MODELLER.items()})
KARTLAR = {ad: puan_karti(ad) for ad in MODELLER}
PUAN = {ad: sum(s[2] * s[6] for s in k) for ad, k in KARTLAR.items()}
sinir = lambda v: tr(v, 2) if 0 < abs(v) < 1 else tr(v, 0)
KART = pd.DataFrame([(s[0], s[1], s[2], sinir(s[3]), sinir(s[4]), *[x for ad in MODELLER for x in (tr(KARTLAR[ad][i][5], 3 if s[1].endswith(" p") else 2 if s[1].startswith("R²") else 1), tr(s[2] * KARTLAR[ad][i][6]))])
                    for i, s in enumerate(KARTLAR[ERKEN])], columns=["GRUP", "ÖLÇÜ", "AĞIRLIK", "TAM PUAN", "SIFIR PUAN", *[k for ad in MODELLER for k in (ad, f"{ad} puan")]])
OZET = pd.DataFrame({ad: {**{g: sum(s[2] * s[6] for s in k if s[0] == g) for g in dict.fromkeys(s[0] for s in k)}, "TOPLAM": PUAN[ad]} for ad, k in KARTLAR.items()})
OZET.insert(0, "EN ÇOK", [*[sum(s[2] for s in KARTLAR[ERKEN] if s[0] == g) for g in OZET.index[:-1]], 100])
 
print("Ön koşullar (biri bile sağlanmazsa puan verilmez)")
display(KOSUL.replace({True: "tamam", False: "KALDI"}))
display(KART.style.hide(axis="index"))
display(OZET.style.format({ad: lambda v: tr(v) for ad in MODELLER}))
for ad in MODELLER:
   print(f"V26 {ad}: {tr(PUAN[ad])} / 100 → {'GEÇTİ' if PUAN[ad] >= GECME_NOTU and KOSUL[ad].all() else 'KALDI'} (sınır {GECME_NOTU})")
print("\nDuyarlılık ayrıntısı (WMAPE artışı, puan):", {ad: {k: tr(x, 1, True) for k, x in duyarlilik(m).items()} for ad, m in MODELLER.items()})
# 18. Yorum
# 19. Gelecek Tahmini
# Kod 30 / 41
TAHMIN_NO = np.flatnonzero(~d["OLGUN"] & d[[ON(k) for k in MODELLER[ERKEN][1]]].notna().all(axis=1))
TAHMIN = pd.DataFrame({"KOHORT": DONEM[TAHMIN_NO], "GÖZLENEN AY": d["GOZLENEN_AY"].iloc[TAHMIN_NO].to_numpy()})
GELECEK, BANT = {}, {}
for ad, m in MODELLER.items():
   hazir = girdi_hazirla(m, d)
   p = tahmin_et(m, hazir, Y, OLGUN_NO, TAHMIN_NO)[0]
   alt, ust = np.quantile(Y[OLGUN_NO] / blok_cv(m, OLGUN_NO)[OLGUN_NO], [0.1, 0.9])
   BANT[ad] = alt, ust
   girdiler = np.column_stack([hazir[0][0], hazir[1]])                     # öncül ortalaması, ΔFaiz, metrik
   disi = (girdiler[TAHMIN_NO, 0] > girdiler[OLGUN_NO, 0].max()) | ((girdiler[TAHMIN_NO, 1:] > girdiler[OLGUN_NO, 1:].max(axis=0)) | (girdiler[TAHMIN_NO, 1:] < girdiler[OLGUN_NO, 1:].min(axis=0))).any(axis=1)
   GELECEK[ad] = pd.Series(p * 100, index=TAHMIN_NO)
   TAHMIN[ad] = p * 100
   TAHMIN[f"{ad} bant"] = [f"{tr(v * alt * 100, 2)} – {tr(v * ust * 100, 2)}" if np.isfinite(v) else "-" for v in p]
   TAHMIN[f"{ad} aralık dışı"] = np.where(disi & np.isfinite(p), "evet", "")
   TAHMIN[f"V25 {ad}"] = tahmin_et(ESKI_MODEL[ad], girdi_hazirla(ESKI_MODEL[ad], d), Y, OLGUN_NO, TAHMIN_NO)[0] * 100
TAHMIN["Güncel model"] = G[TAHMIN_NO] * 100
TAHMIN["Kontrol: bugüne kadarki 90+"] = d["BIRIKEN"].iloc[TAHMIN_NO].to_numpy() * 100
display(TAHMIN.style.format({k: lambda v: tr(v, 2) for k in [*MODELLER, *[f"V25 {ad}" for ad in MODELLER], "Güncel model", "Kontrol: bugüne kadarki 90+"]}, na_rep="-").hide(axis="index"))
# 20. V26 Sunum Grafikleri
# Kod 31 / 41
# Ortak ayarlar ve yardımcılar
TURUNCU, MOR, SOLUK = "#B4581A", "#6E4BA8", "#AEB8C8"
_tipler = {f.name for f in font_manager.fontManager.ttflist}
STIL = {"font.family": next((f for f in ("Inter", "Arial") if f in _tipler), "DejaVu Sans"), "font.size": 12, "text.color": RENK["GERCEK"],
       "axes.labelcolor": RENK["YAZI"], "xtick.color": RENK["YAZI"], "ytick.color": RENK["YAZI"], "axes.spines.top": False, "axes.spines.right": False,
       "axes.spines.left": False, "axes.edgecolor": RENK["IZGARA"], "xtick.major.size": 0, "ytick.major.size": 0}
 
 
def slayt_stili(ciz):
   """Slayt stilini yalnız o grafiğe uygular; yukarıdaki grafiklerin ayarları değişmez."""
   def sarili(*girdi):
       with plt.rc_context(STIL):
           ciz(*girdi)
           plt.show()
   return sarili
 
 
binlik = lambda v: f"{v:,.0f}".replace(",", ".")
ay_adi = lambda i: str(d["AY"].iloc[i])
girdi_yaz = lambda m: " + ".join([carpim(onculler(m[1])), *metrikler(m[1]), "ΔFaiz"])
giren = {g: ad for ad, m in reversed(MODELLER.items()) for g in m[1]}                    # modele giren öncül → sürüm (rengi)
 
 
def baslik(fig, yazi, alt=None):
   fig.text(0.012, 0.985, yazi, fontsize=20, fontweight="bold", va="top")
   if alt:
       fig.text(0.012, 1 - 0.52 / fig.get_figheight(), alt, color=RENK["YAZI"], va="top")
# Slayt 2 · 12M90 sık yön değiştiriyor
# Kod 32 / 41
@slayt_stili
def slayt2_tarihce():
   y, x = Y[OLGUN_NO] * 100, np.arange(len(OLGUN_NO))
   dy = np.diff(y)
   donus = np.flatnonzero((np.sign(dy[1:]) != np.sign(dy[:-1])) & (np.abs(dy[1:]) > CONFIG["YON_TOLERANSI"] * 100)) + 2
   fig = plt.figure(figsize=(16, 7.4))
   baslik(fig, f"12M90 sık yön değiştiriyor: {len(y)} ayda {len(donus)} dönüş", "Eksen başvuru ayı. Turuncu: yönün değiştiği ay. Modelden istenen, bu dönüşleri önceden görmek.")
   izgara = fig.add_gridspec(3, 1, height_ratios=[4.4, 1.2, 1.2], left=0.075, right=0.99, top=0.84, bottom=0.06, hspace=0.3)
 
   ax = fig.add_subplot(izgara[0])
   ax.bar(x, y, width=0.78, color=[TURUNCU if i in donus else RENK["MAVI"] for i in x])
   for xi, v in zip(x, y):
       ax.text(xi, v + 0.03, tr(v, 2), ha="center", va="bottom", fontsize=10)
   yil = d["AY"].iloc[OLGUN_NO].dt.year.to_numpy()
   for k in np.unique(yil):
       a, b = x[yil == k][[0, -1]]
       ax.plot([a - 0.4, b + 0.4], [y.max() * 1.17] * 2, color=RENK["GRI"], lw=1.2)
       ax.text((a + b) / 2, y.max() * 1.19, f"{k} ortalaması %{tr(y[yil == k].mean(), 2)}", ha="center", va="bottom", fontweight="bold")
   ax.set(ylim=(0, y.max() * 1.27), yticks=[])
   alanlar = [ax]
   for no, seri, bicim in [(1, d["BASVURU_ADEDI"].to_numpy(float) / 1000, binlik), (2, d["ORTALAMA_LIMIT"].to_numpy(float), lambda v: f"\\${binlik(v)}")]:
       ax, v = fig.add_subplot(izgara[no]), seri[OLGUN_NO]
       ax.bar(x, v, width=0.78, color=SOLUK)
       for i in sorted({0, int(v.argmax()), len(v) - 1}):
           ax.text(i, v[i] + v.max() * 0.04, bicim(v[i]), ha="center", va="bottom", fontweight="bold", fontsize=11)
       ax.set(ylim=(0, v.max() * 1.3), yticks=[])
       alanlar.append(ax)
   for ax, ad in zip(alanlar, ["12M90\n(%)", "Başvuru\nbin / ay", "Ortalama\nlimit"]):
       ax.text(-0.012, 0.45, ad, transform=ax.transAxes, ha="right", va="center", fontweight="bold")
       ax.set(xlim=(-0.6, len(x) - 0.4), xticks=[])
   alanlar[-1].set_xticks(x[::3], [ay_adi(i) for i in OLGUN_NO[::3]])
 
 
slayt2_tarihce()
# Slayt 3 · Öncüller 12M90 ile birlikte hareket ediyor
# Kod 33 / 41
def egilim_paneli(ax, ad, kolon, renk, bicim, carpan=100):
   """Aylık eğilim. Gri çizgi 12M90'ın kendisi, panelin ölçeğine yayılmış: yalnız yön karşılaştırılır."""
   v, h = d[kolon].to_numpy(float) * carpan, Y * 100
   dolu = np.flatnonzero(np.isfinite(v) & (d["GOZLENEN_AY"].to_numpy() >= 2))                 # 2. ayı dolmamış kohortta başvuru sayısı çok az
   alt, ust, son = v[dolu].min(), v[dolu].max(), dolu[-1]
   ax.axvspan(OLGUN_NO[-1] + 0.5, len(d) - 0.5, color=RENK["TAHMIN"], lw=0)
   ax.plot(OLGUN_NO, (h[OLGUN_NO] - h[OLGUN_NO].min()) / np.ptp(h[OLGUN_NO]) * (ust - alt) + alt, color=RENK["GRI"], lw=1.6)
   ax.plot(dolu, v[dolu], color=renk, lw=2.4)
   ax.plot(son, v[son], "o", ms=6, color=renk, clip_on=False)
   ax.set(xlim=(-0.5, len(d) - 0.5), ylim=(alt - (ust - alt) * 0.08, ust + (ust - alt) * 0.1), xticks=[], yticks=[])
   ax.spines["bottom"].set_visible(False)
   yaz = lambda x, y, yazi, **ek: ax.text(x, y, yazi, transform=ax.transAxes, **ek)
   yaz(0, 1.05, ad, fontweight="bold", fontsize=13)
   yaz(1, 1.05, f"kor. {tr(np.corrcoef(v[OLGUN_NO], h[OLGUN_NO])[0, 1], 2, True)}", ha="right")
   yaz(0, -0.05, f"{ay_adi(0)}: {bicim(v[0])}", va="top", color=RENK["YAZI"], fontsize=10.5)
   yaz(1, -0.05, f"{ay_adi(son)}: {bicim(v[son])}", va="top", ha="right", color=renk, fontweight="bold", fontsize=10.5)
 
 
def egilim_lejanti(fig, cizgiler):
   ogeler = [Line2D([], [], color=r, lw=2.4, label=y) for r, y in cizgiler] + [
       Line2D([], [], color=RENK["GRI"], lw=1.6, label="12M90 (ayrı ölçek)"), Patch(color=RENK["TAHMIN"], label="Sonucu henüz belli olmayan kohortlar")]
   fig.legend(handles=ogeler, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.5 / fig.get_figheight()), ncol=len(ogeler), frameon=False, columnspacing=1.8)
 
 
@slayt_stili
def slayt3_onculler():
   fig, eksen = plt.subplots(2, 6, figsize=(16, 6.6))
   fig.subplots_adjust(left=0.012, right=0.988, top=0.78, bottom=0.07, hspace=0.55, wspace=0.12)
   baslik(fig, "Öncüller 12M90 ile birlikte hareket ediyor")
   egilim_lejanti(fig, [(RENK[ad], f"{ad} modelde") for ad in MODELLER] + [(MOR, "Modele girmeyen")])
   for ax, k in zip(eksen.flat, ONCU_KODLARI):
       egilim_paneli(ax, k, ON(k), RENK[giren[k]] if k in giren else MOR, lambda v: f"%{tr(v, 2)}")
   for ax in eksen.flat[len(ONCU_KODLARI):]:
       ax.axis("off")
 
 
slayt3_onculler()
# Slayt 4 · Başvuru metrikleri: yalnız KKB skoru, o da küçük bir katkıyla
# Kod 34 / 41
@slayt_stili
def slayt4_basvuru():
   fig, eksen = plt.subplots(1, 4, figsize=(16, 4.4))
   fig.subplots_adjust(left=0.012, right=0.988, top=0.66, bottom=0.12, wspace=0.1)
   giren_ek = [k for k in EK if k in giren]
   baslik(fig, f"Başvuru metriklerinden yalnız {' ve '.join(giren_ek)} skoru modelde" if giren_ek else "Başvuru metrikleri modele girmedi")
   egilim_lejanti(fig, [(RENK[ad], f"{ad} modelde") for ad in dict.fromkeys(giren[k] for k in giren_ek)] + [(MOR, "Modele girmeyen")])
   metrikler_ = [("KKB skoru", "KKB", 1, binlik), ("MM skoru", "MM", 100, lambda v: f"%{tr(v, 1)}"), ("Kalibre PD", "PD", 100, lambda v: f"%{tr(v, 2)}"),
                 ("Ortalama limit", "LIMIT", 1, lambda v: f"\\${binlik(v)}")]
   for ax, (ad, k, carpan, bicim) in zip(eksen, metrikler_):
       egilim_paneli(ax, ad, EK[k], RENK[giren[k]] if k in giren else MOR, bicim, carpan)
 
 
slayt4_basvuru()
# Slayt 5 · Faiz hızla artınca aynı gecikme daha çok 90+'ya dönüşüyor
# Kod 35 / 41
@slayt_stili
def slayt5_faiz():
   b = CONFIG["SURUMLER"][GEC]
   degisim, x = faiz_degisimi(d["AY"], b)[OLGUN_NO], np.arange(len(OLGUN_NO))
   fig, (ust, alt) = plt.subplots(2, 1, figsize=(16, 7.6), sharex=True)
   fig.subplots_adjust(left=0.045, right=0.74, top=0.85, bottom=0.06, hspace=0.3)
   baslik(fig, "Faiz hızla artınca aynı gecikme daha çok 90+’ya dönüşüyor")
   for ad, m in MODELLER.items():
       oran = Y[OLGUN_NO] / girdi_hazirla(m, d)[0][0, OLGUN_NO] * 100
       kor = np.corrcoef(oran, faiz_degisimi(d["AY"], bilgi_ayi(m))[OLGUN_NO])[0, 1]
       ust.plot(x, oran / np.median(oran), color=RENK[ad], lw=2.6, marker="o", ms=4, label=f"{carpim(onculler(m[1]))} → 90_12 (ΔFaiz ile korelasyon {tr(kor, 2, True)})")
   ust.axhline(1, color=RENK["GRI"], lw=1)
   ust.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1)))
   ust.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)
   ust.legend(loc="upper right", frameon=False)
   ust.set_title("Dönüşüm oranı ÷ kendi ortancası", loc="left", fontweight="bold", fontsize=13)
   alt.bar(x, degisim, width=0.75, color=np.where(degisim >= 0, TURUNCU, RENK["MAVI"]))
   alt.axhline(0, color=RENK["YAZI"], lw=1)
   alt.set(xlim=(-1, len(x)))
   alt.set_xticks(x[::3], [ay_adi(i) for i in OLGUN_NO[::3]])
   alt.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 0, True) if v else "0"))
   alt.set_title(f"ΔFaiz: politika faizinin son 9-12 aylık değişimi (puan, kohortun {b}. ayında)", loc="left", fontweight="bold", fontsize=13)
   fig.text(0.77, 0.85, "Hata (WMAPE)", fontweight="bold", fontsize=13)
   fig.text(0.77, 0.815, "faizsiz V25 → faizli V26", color=RENK["YAZI"])
   for i, ad in enumerate(MODELLER):
       for j, (donem, s) in enumerate({"validasyon": VAL, "OOT": OOT}.items()):
           y = 0.72 - 0.33 * i - 0.12 * j
           fig.text(0.77, y, f"%{tr(olc(ESKI_WF[ad], s)['WMAPE'])} → %{tr(olc(WF[ad], s)['WMAPE'])}", fontsize=20, fontweight="bold", color=RENK[ad])
           fig.text(0.77, y - 0.03, f"{ad} model, {donem}", color=RENK["YAZI"])
 
 
slayt5_faiz()
# Slayt 6 · Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı
# Kod 36 / 41
@slayt_stili
def slayt6_walk_forward(ad):
   b = CONFIG["SURUMLER"][ad]
   renkler = {"Eğitim": RENK["EGITIM"], "Sonucu o gün bilinmeyen": RENK["BOSLUK"], "Validasyon": TURUNCU, "OOT": MOR, "Tahmin": RENK["YESIL"]}
   n_olgun = len(OLGUN_NO)
   n_son = int(np.flatnonzero(np.isfinite(GELECEK[ad].reindex(range(len(d)))))[-1]) + 1
   adimlar = [("Validasyon", k) for k in katlar(VAL, CONFIG["KAT_AY"])] + [("OOT", k) for k in katlar(OOT, CONFIG["KAT_AY"])]
   boy = max(6.4, 0.37 * len(adimlar) + 2.7)                                      # kat kısalınca satır artar, grafik uzar
   fig, ax = plt.subplots(figsize=(16, boy))
   fig.subplots_adjust(left=0.115, right=0.99, top=1 - 0.83 / boy, bottom=0.9 / boy)
   baslik(fig, "Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı", f"{ad} model, {CONFIG['KAT_AY']} aylık katlar. Etiketteki sayı, o gün eğitimde kullanılan kohort sayısı.")
 
   def cubuk(satir, bas, n, tur, yazi=None):
       ax.barh(satir, n, left=bas, height=0.68, color=renkler[tur], edgecolor="white", lw=1.2)
       if yazi:
           ax.text(bas + n / 2, satir, yazi, ha="center", va="center", fontweight="bold", color=RENK["GERCEK"] if tur == "Eğitim" else "white")
 
   etiketler = ["Bölme"]
   cubuk(0, 0, VAL[0], "Eğitim", f"İlk eğitim · {VAL[0]}")
   cubuk(0, VAL[0], len(VAL), "Validasyon", f"Validasyon · {len(VAL)}")
   cubuk(0, OOT[0], len(OOT), "OOT", f"OOT · {len(OOT)}")
   cubuk(0, n_olgun, n_son - n_olgun, "Tahmin", f"Tahmin · {n_son - n_olgun}")
   for satir, (tur, kat) in enumerate(adimlar, 1):
       n = len(bilinen(kat[0], b))
       cubuk(satir, 0, n, "Eğitim")
       cubuk(satir, n, kat[0] - n, "Sonucu o gün bilinmeyen")
       cubuk(satir, kat[0], len(kat), tur)
       etiketler.append(f"{'OOT ' if tur == 'OOT' else ''}{ay_adi(kat[0])} · {n}")
   cubuk(len(adimlar) + 1, 0, n_olgun, "Eğitim")
   cubuk(len(adimlar) + 1, n_olgun, n_son - n_olgun, "Tahmin")
   etiketler.append(f"Üretim · {n_olgun}")
   yer = np.arange(0, n_son, 3)
   ax.set(yticks=range(len(etiketler)), yticklabels=etiketler, xticks=yer, xticklabels=[ay_adi(i) for i in yer], xlim=(0, n_son))
   ax.invert_yaxis()
   ax.spines["bottom"].set_visible(False)
   fig.legend(handles=[Patch(color=r, label=k) for k, r in renkler.items()], loc="lower left", bbox_to_anchor=(0.11, 0.0), ncol=5, frameon=False)
 
 
slayt6_walk_forward(ERKEN)
# Slayt 7 · Aday taraması
# Kod 37 / 41
@slayt_stili
def slayt7_arama():
   en_iyi = lambda grup: tuple(grup.sort_values("SKOR").iloc[0][["SKOR", "WMAPE"]]) if len(grup) else None
   uygun = ADAY[ADAY["YON"]]                                             # katsayı yönü doğru adaylar
   metrik, yapi = uygun["ADAY"].str.contains("|".join(EK)), uygun["ADAY"].str[0]
   paneller = {
       "Bilgi ayı": {f"{k}. ay": en_iyi(uygun[uygun["BILGI_AY"] == k]) for k in sorted(uygun["BILGI_AY"].unique())},
       "Girdi sayısı (faiz hariç)": {**({"1 (filtre dışı)": en_iyi(ELENEN[ELENEN["YON"]])} if len(ELENEN) else {}), **{str(k): en_iyi(uygun[uygun["GIRDI_N"] == k]) for k in sorted(uygun["GIRDI_N"].unique())}},
       "Model yapısı": {ad: en_iyi(uygun[yapi == k]) for k, ad in [("F", "Dönüşüm (F)"), ("H", "Harman (H)"), ("R", "Ridge (R)")]},
       "Başvuru metriği (F)": {"Yok": en_iyi(uygun[~metrik & (yapi == "F")]), **{ad: en_iyi(uygun[uygun["ADAY"].str.contains(k) & (yapi == "F")]) for ad, k in [("MM", "MM"), ("KKB", "KKB"), ("Limit", "LIMIT"), ("PD", "PD")]}}}
   fig = plt.figure(figsize=(16, 5.2))
   eksen = [fig.add_axes([x, 0.03, w, 0.71]) for x, w in [(0.048, 0.115), (0.25, 0.115), (0.452, 0.115), (0.625, 0.115), (0.865, 0.115)]]
   toplam = len(ADAY) + len(ELENEN)
   baslik(fig, f"{binlik(toplam)} aday denendi; faizli dönüşüm yapısı öne çıktı")
   kucuk = 1 - 0.62 / 5.2
   fig.text(0.012, kucuk, "Grubun en iyi adayı:", color=RENK["YAZI"])
   fig.text(0.118, kucuk, "karar skoru", fontweight="bold")
   fig.text(0.19, kucuk, "WMAPE’si", fontweight="bold", color=MOR)
   fig.text(0.25, kucuk, "(düşük iyi; mavi: en iyi grup)", color=RENK["YAZI"])
   ust = max(v[0] for p in paneller.values() for v in p.values() if v)
   for ax, (ad, satirlar) in zip(eksen, paneller.items()):
       satirlar = {k: v for k, v in satirlar.items() if v}
       enk = min(v[0] for v in satirlar.values())
       for i, (skor, hata) in enumerate(satirlar.values()):
           ax.barh(i, skor / ust * 11, height=0.6, color=RENK["MAVI"] if skor == enk else SOLUK)
           ax.text(17, i, tr(skor), ha="right", va="center", fontweight="bold")
           ax.text(22, i, tr(hata), ha="right", va="center", color=MOR)
       ax.set(xlim=(0, 22), ylim=(5.6, -0.6), xticks=[], yticks=range(len(satirlar)), yticklabels=list(satirlar))
       ax.spines["bottom"].set_visible(False)
       ax.set_title(ad, loc="left", fontweight="bold", fontsize=13, x=-0.3 if ad == "Bilgi ayı" else -0.38)
   ax, m = eksen[-1], pd.DataFrame(ml).pivot(index="MODEL", columns="SÜRÜM", values="WMAPE")[list(MODELLER)].sort_values(GEC)
   for j, ad in enumerate(MODELLER):
       for i, v in enumerate([olc(WF[ad], VAL)["WMAPE"], *m[ad]]):
           ax.text(10 + j * 11, i, tr(v), ha="right", va="center", color=RENK[ad], fontweight="bold" if i == 0 else "normal")
       ax.text(10 + j * 11, -0.62, ad, ha="right", va="center", color=RENK[ad], fontsize=11)
   ax.set(xlim=(0, 22), ylim=(5.6, -0.6), xticks=[], yticks=range(len(m) + 1), yticklabels=["V26", *m.index])
   ax.set_ylim(6.6, -0.6)
   ax.spines["bottom"].set_visible(False)
   ax.set_title("Makine öğrenmesi, val. hatası", loc="left", fontweight="bold", fontsize=13, x=-0.72, pad=16)
 
 
slayt7_arama()
# Slayt 8 · Binlerce adaydan iki sade modele
# Kod 38 / 41
@slayt_stili
def slayt8_huni():
   fig, eksen = plt.subplots(1, 2, figsize=(16, 5.4))
   fig.subplots_adjust(left=0.012, right=0.99, top=0.8, bottom=0.02, wspace=0.04)
   baslik(fig, f"{binlik(len(ADAY) + len(ELENEN))} adaydan iki sade modele")
   for ax, (ad, b) in zip(eksen, CONFIG["SURUMLER"].items()):
       havuz = ADAY[ADAY["BILGI_AY"] <= b]
       gecen = kapidan_gecen(havuz)
       yakin = gecen[gecen["SKOR"] <= gecen["SKOR"].min() + CONFIG["YAKINLIK"]]
       assert sade_sec(havuz) == SECIM[ad]                            # Bölüm 11'deki seçimle aynı olmalı
       adimlar = [(len(havuz) + int((ELENEN["BILGI_AY"] <= b).sum()), f"aday, en geç {b}. ay bilgisi"), (len(havuz), f"faiz dışında en az {CONFIG['MIN_GIRDI']} girdi"), (int(havuz["YON"].sum()), "katsayı yönleri doğru"),
                  (len(gecen), f"kötü yarıda bile hata ≤ %{CONFIG['EN_KOTU_MAX']:.0f}"), (len(yakin), f"en iyi skorun {tr(CONFIG['YAKINLIK'])} puan yakınında"), (1, f"en sadesi: {girdi_yaz(MODELLER[ad])}")]
       for i, (sayi, yazi) in enumerate(adimlar):                     # çubuk boyu adım sırasını gösterir, sayıyla orantılı değildir
           genislik, son = 52 - 7 * i, i == len(adimlar) - 1
           ax.barh(i, genislik, height=0.8, color=RENK["GERCEK"] if son else RENK[ad])
           ax.text(1.5, i, binlik(sayi), color="white", fontsize=18, fontweight="bold", va="center")
           ax.text(genislik + 1.5, i, yazi, va="center", color=RENK["GERCEK"] if son else RENK["YAZI"], fontsize=13, fontweight="bold" if son else "normal")
       ax.set(xlim=(0, 100), ylim=(len(adimlar) - 0.5, -0.5))
       ax.set_title(f"{ad} model", loc="left", fontweight="bold", fontsize=14, color=RENK[ad])
       ax.axis("off")
 
 
slayt8_huni()
# Slayt 9 · Hata: güncel model ve V26
# Kod 39 / 41
@slayt_stili
def slayt9_hata():
   fig, (sol, sag) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 2.1]})
   fig.subplots_adjust(left=0.035, right=0.985, top=0.8, bottom=0.12, wspace=0.12)
   seriler = [("Güncel model", G, RENK["GUNCEL"]), *[(f"V26 {ad}", p, RENK[ad]) for ad, p in WF.items()]]
   for i, (ad, p, renk) in enumerate(seriler):
       for j, s in enumerate((VAL, OOT)):
           v = olc(p, s)["WMAPE"]
           sol.bar(j + (i - 1) * 0.27, v, width=0.25, color=renk, label=ad if j == 0 else None)
           sol.text(j + (i - 1) * 0.27, v + 0.3, tr(v), ha="center", fontweight="bold")
   sol.set_xticks([0, 1], ["Validasyon", "OOT"])
   sol.set_yticks([])
   sol.set_title("Hata, WMAPE (%)", loc="left", fontweight="bold", fontsize=13)
   sinir = CONFIG["KABUL_SINIRI"]
   sag.axhspan(-sinir, sinir, color="#EEF2F7", lw=0)
   sag.axhline(0, color=RENK["GRI"], lw=1)
   for ad, p, renk in seriler:
       sag.plot(VO, (p[VO] / Y[VO] - 1) * 100, color=renk, lw=2.2, marker="o", ms=4, ls=(0, (5, 3)) if ad == "Güncel model" else "-")
   sag.axvline(OOT[0] - 0.5, color=TURUNCU, lw=1.2, ls=":")
   sag.text(OOT[0] - 0.4, 33, "OOT", color=TURUNCU, fontweight="bold", va="top")
   sag.set(ylim=(-20, 34), xticks=VO[::2], xticklabels=[ay_adi(i) for i in VO[::2]])
   sag.tick_params(axis="x", labelsize=10)
   sag.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("+" if v > 0 else "−") + f"%{abs(v):.0f}" if v else "0"))
   sag.set_title(f"Kohort başına fark (gölgeli: ±%{sinir:.0f})", loc="left", fontweight="bold", fontsize=13)
   fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.925), ncol=3, frameon=False)
   ok = lambda ad, s: f"%{tr(olc(G, s)['WMAPE'])} → %{tr(olc(WF[ad], s)['WMAPE'])}"
   baslik(fig, f"{GEC} model hatayı düşürüyor: validasyon {ok(GEC, VAL)}, OOT {ok(GEC, OOT)}")
 
 
slayt9_hata()
# Slayt 10 · Trend değişimi: bir önceki aya göre değişim
# Kod 40 / 41
@slayt_stili
def slayt10_trend():
   fig, eksen = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
   fig.subplots_adjust(left=0.04, right=0.985, top=0.78, bottom=0.12, wspace=0.05)
   dg = np.diff(Y[VO]) * 100
   for ax, (ad, p) in zip(eksen, WF.items()):
       ax.bar(np.arange(len(dg)) - 0.2, dg, width=0.38, color=RENK["GERCEK"], label="Gerçekleşen")
       ax.bar(np.arange(len(dg)) + 0.2, np.diff(p[VO]) * 100, width=0.38, color=RENK[ad], label=f"V26 {ad}")
       ax.axhline(0, color=RENK["GRI"], lw=1)
       ax.set_xticks(range(0, len(dg), 3), [ay_adi(i) for i in VO[1:][::3]])
       (dv, nv), (dt, nt) = donus_noktasi(p, VAL), donus_noktasi(p, VO)
       ax.set_title(f"{ad}: dönüşlerin validasyonda {dv}/{nv}, OOT dahil {dt}/{nt} tanesi doğru", loc="left", fontweight="bold", fontsize=13)
       ax.legend(frameon=False, loc="upper right")
   eksen[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1, True) if v else "0"))
   baslik(fig, "Trend değişimi: bir önceki aya göre değişim (puan)")
 
 
slayt10_trend()
# Slayt 11-12 · Tahminler
# Kod 41 / 41
@slayt_stili
def slayt11_tahmin(ad):
   p, gelecek = WF[ad], GELECEK[ad].dropna()
   fig, ax = plt.subplots(figsize=(16, 7.6))
   fig.subplots_adjust(left=0.045, right=0.985, top=0.84, bottom=0.09)
   ax.axvspan(OOT[0] - 0.5, OOT[-1] + 0.5, color=RENK["OOT"], lw=0)
   ax.axvspan(OOT[-1] + 0.5, len(d) - 0.5, color=RENK["TAHMIN"], lw=0)
   ax.fill_between(gelecek.index, gelecek * BANT[ad][0], gelecek * BANT[ad][1], color=RENK[ad], alpha=0.14, lw=0, label="%10-90 hata bandı")
   g = np.flatnonzero(np.isfinite(G) & (np.arange(len(d)) >= VAL[0] - 3))
   ax.plot(g, G[g] * 100, color=RENK["GUNCEL"], lw=2, ls=(0, (5, 3)), label="Güncel model")
   o = OLGUN_NO[OLGUN_NO >= VAL[0] - 3]
   ax.plot(o, Y[o] * 100, color=RENK["GERCEK"], lw=2.8, marker="o", ms=5, label="Gerçekleşen")
   ax.plot(VO, p[VO] * 100, color=RENK[ad], lw=2.4, marker="o", ms=4, label=f"V26 {ad} model")
   ax.plot(np.r_[VO[-1], gelecek.index], np.r_[p[VO[-1]] * 100, gelecek], color=RENK[ad], lw=2.4, marker="o", ms=5, mfc="white", mew=2)
   for k, v in gelecek.items():
       alta = np.isfinite(G[k]) and G[k] * 100 >= v - 0.05                        # etiket, güncel modelin çizgisine değmesin
       onceki, sonraki = gelecek.get(k - 1, p[VO[-1]] * 100), gelecek.get(k + 1, v)
       yon = np.sign(v - onceki) + np.sign(sonraki - v)                           # +2: çıkıyor, 0: dönüyor, -2: iniyor
       kay = 0 if not alta else 17 if yon == 2 and min(v - onceki, sonraki - v) > 0.05 else 3 if v - onceki > 0.05 else 0 if sonraki > v + 0.05 else -9
       ax.annotate(tr(v, 2), (k, v), textcoords="offset points", xytext=(20, -4) if alta and k == gelecek.index[-1] else (kay, -20 if alta else 10), ha="center", color=RENK[ad], fontweight="bold",
                   fontsize=11, path_effects=[pe.withStroke(linewidth=3, foreground="white")])
   ust = max(np.nanmax(G[g]) * 100, (gelecek * BANT[ad][1]).max(), Y[o].max() * 100) + 0.2
   ax.set(xlim=(VAL[0] - 3.5, len(d) - 0.4), ylim=(1.0, ust))
   ax.text(OOT[0] - 0.4, ust - 0.02, "OOT", va="top", fontweight="bold", color=TURUNCU)
   ax.text(OOT[-1] + 0.6, ust - 0.02, "Tahmin", va="top", fontweight="bold", color=RENK["YESIL"])
   if 202607 in DONEM:
       renk_atama = int(np.flatnonzero(DONEM == 202607)[0])
       ax.axvline(renk_atama, color=RENK["GRI"], lw=1.2, ls=":")
       ax.text(renk_atama - 0.12, 1.04, "Renk atama\ngüncellemesi", ha="right", va="bottom", fontsize=10.5, color=RENK["YAZI"])
   yer = np.arange(VAL[0] - 3, len(d), 3)
   ax.set_xticks(yer, [ay_adi(i) for i in yer])
   ax.tick_params(axis="x", pad=9)
   ax.yaxis.set_major_locator(MultipleLocator(0.5))
   ax.yaxis.set_major_formatter(PCT_AX)
   ax.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)
   ax.set_axisbelow(True)
   baslik(fig, f"V26 {ad} model: tahmin {bilgi_ayi(MODELLER[ad])}. ayın sonunda hazır",
          f"Hata (WMAPE): validasyon %{tr(olc(p, VAL)['WMAPE'])}, OOT %{tr(olc(p, OOT)['WMAPE'])}   ·   güncel model aynı kohortlarda %{tr(olc(G, VAL)['WMAPE'])} ve %{tr(olc(G, OOT)['WMAPE'])}")
   h, e = ax.get_legend_handles_labels()
   sira = [e.index(k) for k in ("Gerçekleşen", f"V26 {ad} model", "%10-90 hata bandı", "Güncel model")]
   ax.legend([h[i] for i in sira], [e[i] for i in sira], loc="lower left", bbox_to_anchor=(0, 0.995), ncol=4, frameon=False)
 