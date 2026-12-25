# L12M90 – Model V25 · Kodlar
# Çalıştırmadan önce: df_raw.xlsx, defterle aynı klasörde olmalı.
# Hücre hücre çalıştırmak için: "Kod 1"den "Kod 40"e kadar her "Kod" başlığının altındaki bölümü sırayla ayrı bir hücreye yapıştırın.
# Tek seferde çalıştırmak için: belgenin tamamını seçip tek hücreye yapıştırın. Başlıklar # ile başladığı için kod sayılmaz.
# Gerekli paketler: pandas, openpyxl, numpy, scipy, scikit-learn, statsmodels, matplotlib, threadpoolctl
# 0. Parametreler ve Lokal Veri Yükleme
# Kod 1 / 40
PARAMETRE = {
   "VERI_DOSYASI": "df_raw.xlsx",
   "BASLANGIC": 202301,             # model geliştirme bu kohorttan başlar, öncesi hiç kullanılmaz
   "BILGI_AYI": "2026-12",          # içinde bulunulan ay; bu ay ve sonrası bilinmiyor sayılır
   "KAT_AY": 2,                     # cross validation katı: 1 veya 2 ay
   "OOT_AY": 4,                     # OOT: 3 veya 4 ay
   "SURUMLER": {"2 aylık": 2, "4 aylık": 4},      # sürüm adı: kullanılabilecek en geç öncül ayı
   "MIN_GIRDI": 2,                  # model en az bu kadar farklı girdi kullanır (tek girdiye bağlı kalınmaz)
   "ORAN_KANTIL": 0.50,             # aramada dönüşüm oranının alındığı nokta (0,50 = ortanca); son hâli Bölüm 11'de belirlenir
}
# Kod 2 / 40
# Dataiku dışında çalışırken df, df_raw.xlsx'ten okunur.
import pandas as pd
if "df" not in globals():
   df = pd.read_excel(PARAMETRE["VERI_DOSYASI"])
print(PARAMETRE["VERI_DOSYASI"], df.shape)
# 1. TUTARSAL L12M90 Modeli Tahmini
# Kod 3 / 40
df = df.drop(columns=df.filter(regex="_ADETSEL$").columns)
# Kod 4 / 40
df.columns
# Kod 5 / 40
df.head()
# 2. Model ve Tahmin Verisini Ayır
# Kod 6 / 40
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
# Kod 7 / 40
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
# Kod 8 / 40
CONFIG = {
   "HEDEF_TUR": "TUTARSAL",
   "HEDEF_SON": "90_12",
   "HEDEF_OLGUNLASMA_AY": 12,
   "RAPOR_GECIKME_AY": 0,
   "MIN_TRAIN": 6,                  # tahmin için en az bu kadar sonucu belli kohort gerekir
 
   # Aday havuzu
   "YUVA": 3,                       # D modelinde ortalamaya en çok 3 öncül girer; bir öncül tekrar edebilir (ağırlığı artar)
   "RIDGE_CEZA": (0.1, 0.3, 0.6, 1.0),
 
   # Karar skoru (düşük iyi, bütün parçalar yüzde). Trendin payı en yüksek: 0,35
   "AGIRLIK": {"WMAPE": 0.30, "EN_KOTU": 0.15, "TREND_KAYBI": 0.35, "MUTLAK_SAPMA": 0.10, "OYNAKLIK_FARKI": 0.10},
   "EN_KOTU_MAX": 15.0,             # validasyonun kötü yarısında bile hata en fazla %15 (istek: fark en çok %10-15)
   "YAKINLIK": 0.5,                 # en iyi skora bu kadar yakın olanlardan en sadesi seçilir
   "KABUL_SINIRI": 15.0,            # kohort başına kabul edilen en büyük fark (%)
   "YON_TOLERANSI": 0.0005,         # 0,05 puandan küçük değişim "yatay" sayılır
 
   "LIMIT_KOLON": LIMIT_USD,
   "LIMIT_PAYDA_KOLON": "BASVURU_ADEDI",
   **{k: PARAMETRE[k] for k in ("BILGI_AYI", "KAT_AY", "OOT_AY", "SURUMLER", "MIN_GIRDI", "ORAN_KANTIL")},
}
SON_AY = max(CONFIG["SURUMLER"].values())
 
# Başvuru anında bilinen metrikler (0. ay). Makro değişken yoktur.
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
print("Öncüller:", ONCU_KODLARI, "| Başvuru metrikleri:", list(EK), "| Makro: yok")
# 5. Veri Hazırlama, Olgunlaşma ve Bölme
# Kod 9 / 40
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
# 6. Makro Yok: Bilgi Dönüşüm Oranından Geliyor
# Kod 10 / 40
fig, eksen = plt.subplots(1, 4, figsize=(16, 3.6), sharex=True)
for ax, k in zip(eksen, ("20_2", "30_2", "20_4", "45_4")):
   oran = Y[OLGUN_NO] / d[ON(k)].to_numpy(float)[OLGUN_NO]
   x = d["AY"].iloc[OLGUN_NO].dt.to_timestamp()
   ax.plot(x, oran, color=RENK["GERCEK"], lw=2, marker="o", ms=3)
   ax.axhline(np.quantile(oran, CONFIG["ORAN_KANTIL"]), color=RENK["MAVI"], ls="--", lw=1.6)
   ax.axvspan(pd.Timestamp("2023-07-01"), pd.Timestamp("2023-12-31"), color=RENK["OOT"], lw=0)
   ax.set_ylim(0, None)
   ax.set_title(f"90_12 ÷ {k}   (kesikli: {tr(np.quantile(oran, CONFIG['ORAN_KANTIL']), 2)})", loc="left", fontweight="bold")
   ax.grid(axis="y", alpha=0.3)
   ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
   ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
plt.tight_layout()
plt.show()
# 7. Model Yapıları ve Doğrulama Motoru
# Kod 11 / 40
# model = (yapı, öncüller, ayar). D'de öncüller yerine bir liste dizisi verilirse hepsi tek seferde hesaplanır (hızlı arama için).
coklu = lambda model: isinstance(model[1][0], list)
bilgi_ayi = lambda model: max(GIRDI_AYI[g] for g in (sum(model[1], []) if coklu(model) else model[1]))
 
 
def girdi_hazirla(model, veri):
   if coklu(model):
       L = {k: np.log(veri[ON(k)].to_numpy(float)) for k in ONCU_KODLARI}
       return np.exp([np.mean([L[g] for g in grup], axis=0) for grup in model[1]])
   A = np.column_stack([veri[ON(g)].to_numpy(float) for g in model[1]])
   return np.exp(np.log(A).mean(axis=1)) if model[0] == "D" else A
 
 
def ogren(model, x, y, egitim):
   yapi, _, ayar = model
   if yapi == "D":
       return np.exp(np.quantile(np.log(y[egitim] / x[..., egitim]), ayar, axis=-1, keepdims=True))
   ort, std = x[egitim].mean(axis=0), x[egitim].std(axis=0)
   Z = (x[egitim] - ort) / std
   k = np.linalg.solve(Z.T @ Z + ayar * len(egitim) * np.eye(Z.shape[1]), Z.T @ (y[egitim] - y[egitim].mean())) / std
   return y[egitim].mean() - ort @ k, k
 
 
def uygula(model, ogrenilen, x, satir):
   return x[..., satir] * ogrenilen if model[0] == "D" else ogrenilen[0] + x[satir] @ ogrenilen[1]
 
 
def katlar(satirlar, kat_ay):
   return [satirlar[i:i + kat_ay] for i in range(0, len(satirlar), kat_ay)]
 
 
bos_tahmin = lambda model, x: np.full(x.shape if model[0] == "D" else len(x), np.nan)
 
 
def ileri(model, satirlar, kat_ay=None, veri=None, egitim_sec=bilinen):
   """Walk-forward: kattaki bütün kohortlar, katın ilk kohortunun tahmin gününde bilinenle tahmin edilir."""
   veri = d if veri is None else veri
   x, y = girdi_hazirla(model, veri), veri[HEDEF].to_numpy(float)
   p = bos_tahmin(model, x)
   for kat in katlar(satirlar, kat_ay or CONFIG["KAT_AY"]):
       egitim = egitim_sec(kat[0], bilgi_ayi(model), veri)
       if len(egitim) >= CONFIG["MIN_TRAIN"]:
           p[..., kat] = uygula(model, ogren(model, x, y, egitim), x, kat)
   return p
 
 
def blok_cv(model, satirlar, kat_ay=None, veri=None, ambargo=0):
   """Her blok sırayla dışarıda; kalan kohortlarla eğitilip o blok tahmin edilir. ambargo: bloğun iki yanından atılan ay."""
   veri = d if veri is None else veri
   x, y = girdi_hazirla(model, veri), veri[HEDEF].to_numpy(float)
   p = bos_tahmin(model, x)
   for kat in katlar(satirlar, kat_ay or CONFIG["KAT_AY"]):
       kalan = np.array([j for j in satirlar if j < kat[0] - ambargo or j > kat[-1] + ambargo])
       p[..., kat] = uygula(model, ogren(model, x, y, kalan), x, kat)
   return p
 
 
VO = np.r_[VAL, OOT]
# 8. Eğitim, Validasyon ve OOT Takvimi
# Kod 12 / 40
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
# Kod 13 / 40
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
# Kod 14 / 40
def aday_listesi(min_girdi=CONFIG["MIN_GIRDI"]):
   D = {}
   for n in range(1, CONFIG["YUVA"] + 1):
       for g in combinations_with_replacement(ONCU_KODLARI, n):
           pay = tuple(sorted((k, v / n) for k, v in Counter(g).items()))
           D.setdefault(pay, ("D", list(g), CONFIG["ORAN_KANTIL"]))                      # (20_2, 20_2) ile (20_2) aynı modeldir
   R = [("R", list(g), c) for n in (1, 2) for g in combinations(ONCU_KODLARI + list(EK), n) if not set(g) <= set(EK) for c in CONFIG["RIDGE_CEZA"]]
   return [m for m in list(D.values()) + R if len(set(m[1])) >= min_girdi]
 
 
carpim = lambda g, ara=" · ": ara.join(k + {1: "", 2: "²", 3: "³"}[v] for k, v in Counter(g).items())
ad_yaz = lambda m: f"D({carpim(m[1])})" if m[0] == "D" else f"R({' + '.join(m[1])}) c={m[2]}".replace(".", ",")
 
 
def sinav(model, veri=None):
   """İki sınavın tahminleri: ileri yürüyen (validasyon) ve blok CV (geliştirme dönemi)."""
   return ileri(model, VAL, veri=veri), blok_cv(model, GEL, veri=veri)
 
 
def tablo_yap(modeller, p, q):
   a, b = olc(p, VAL), olc(q, GEL, dilim=4)
   return pd.DataFrame({
       "ADAY": [ad_yaz(m) for m in modeller], "BILGI_AY": [bilgi_ayi(m) for m in modeller], "GIRDI_N": [len(set(m[1])) for m in modeller],
       "OGRENILEN": [1 if m[0] == "D" else 1 + len(m[1]) for m in modeller],
       "SKOR": (a["SKOR"] + b["SKOR"]) / 2, "SKOR_ILERI": a["SKOR"], "SKOR_BLOK": b["SKOR"],
       **{k: a[k] for k in ("WMAPE", "EN_KOTU", "MAKS", "IC15", "TREND_KAYBI", "YON1", "KOR1", "YON3", "KOR3", "D1W", "SAPMA", "OYNAKLIK")},
       "BLOK_WMAPE": b["WMAPE"], "BLOK_TREND": b["TREND_KAYBI"], "BLOK_SAPMA": b["SAPMA"]})
 
 
def d_gruplari(modeller):
   """D modelleri aynı bilgi ayına göre gruplanır; her grup tek seferde hesaplanır."""
   ayri = {}
   for m in modeller:
       if m[0] == "D":
           ayri.setdefault(bilgi_ayi(m), []).append(m)
   return {ay: (liste, ("D", [m[1] for m in liste], liste[0][2])) for ay, liste in ayri.items()}
 
 
def tara(modeller):
   t = pd.concat([tablo_yap(liste, *sinav(grup)) for liste, grup in d_gruplari(modeller).values()] +
                 [tablo_yap([m], *(v[None, :] for v in sinav(m))) for m in modeller if m[0] == "R"], ignore_index=True)
   return t.sort_values("SKOR").reset_index(drop=True)
 
 
MODEL_LISTESI = aday_listesi()
D_GRUP, MODEL = d_gruplari(MODEL_LISTESI), {ad_yaz(m): m for m in MODEL_LISTESI}
ADAY = tara(MODEL_LISTESI)
ELENEN = tara([m for m in aday_listesi(1) if len(set(m[1])) < CONFIG["MIN_GIRDI"]]) if CONFIG["MIN_GIRDI"] > 1 else ADAY.head(0)     # filtreye takılanlar, yalnız kıyas için
 
SUTUN = ["ADAY", "BILGI_AY", "OGRENILEN", "SKOR", "SKOR_ILERI", "SKOR_BLOK", "WMAPE", "EN_KOTU", "MAKS", "IC15", "KOR1", "KOR3", "D1W", "SAPMA", "BLOK_WMAPE", "BLOK_TREND"]
goster = lambda t, s=SUTUN: display(t[s].style.format({k: lambda v: tr(v) for k in s if t[k].dtype == float}).hide(axis="index"))
print(f"Aday sayısı: {len(ADAY)} (en az {CONFIG['MIN_GIRDI']} girdi filtresine takılan: {len(ELENEN)}) | validasyon {aralik(VAL)} ({len(VAL)} kohort), blok CV {aralik(GEL)} ({len(GEL)} kohort)")
for ad, b in CONFIG["SURUMLER"].items():
   print(f"\nEn geç {b}. ay bilgisiyle ilk 8")
   goster(ADAY[ADAY["BILGI_AY"] <= b].head(8))
# Kod 15 / 40
ML = {"ElasticNet": lambda: ElasticNet(0.05, l1_ratio=0.5), "Huber": lambda: HuberRegressor(alpha=1.0, max_iter=5000), "SVR": lambda: SVR(C=1, epsilon=0.05, gamma=0.1),
     "RandomForest": lambda: RandomForestRegressor(100, min_samples_leaf=2, random_state=0),
     "ExtraTrees": lambda: ExtraTreesRegressor(100, min_samples_leaf=2, random_state=0),
     "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.06, random_state=0)}
 
 
def ml_ileri(yap, b, girdiler):
   A, p = d[[ON(g) for g in girdiler]].to_numpy(float) * 100, np.full(len(d), np.nan)
   for kat in katlar(VAL, CONFIG["KAT_AY"]):
       e = bilinen(kat[0], b)
       p[kat] = make_pipeline(StandardScaler(), yap()).fit(A[e], Y[e] * 100).predict(A[kat]).ravel() / 100
   return p
 
 
ml = [{"SÜRÜM": ad, "MODEL": isim, **{k: olc(ml_ileri(yap, b, [k for k in ONCU_KODLARI if oncul_ay(k) <= b]), VAL)[k] for k in ("WMAPE", "EN_KOTU", "MAKS", "KOR1", "KOR3")}}
     for ad, b in CONFIG["SURUMLER"].items() for isim, yap in ML.items()]
display(pd.DataFrame(ml).style.format({k: lambda v: tr(v) for k in ("WMAPE", "EN_KOTU", "MAKS", "KOR1", "KOR3")}).hide(axis="index"))
# 11. Model Seçimi
# Kod 16 / 40
def sade_sec(havuz):
   gecen = havuz[havuz["EN_KOTU"] <= CONFIG["EN_KOTU_MAX"]]
   if gecen.empty:
       raise ValueError("Kapıyı geçen aday yok; sınırları gözden geçirin.")
   yakin = gecen[gecen["SKOR"] <= gecen["SKOR"].min() + CONFIG["YAKINLIK"]]
   return yakin.sort_values(["OGRENILEN", "GIRDI_N", "SKOR"]).iloc[0]["ADAY"]
 
 
for ad, b in CONFIG["SURUMLER"].items():
   havuz = ADAY[ADAY["BILGI_AY"] <= b]
   gecen = havuz[havuz["EN_KOTU"] <= CONFIG["EN_KOTU_MAX"]]
   print(f"{ad}: {len(havuz)} aday → kapıyı geçen {len(gecen)} → en iyi skora yakın {(gecen['SKOR'] <= gecen['SKOR'].min() + CONFIG['YAKINLIK']).sum()} → seçilen {sade_sec(havuz)}")
 
SECIM = {ad: sade_sec(ADAY[ADAY["BILGI_AY"] <= b]) for ad, b in CONFIG["SURUMLER"].items()}
MODELLER = {ad: MODEL[a] for ad, a in SECIM.items()}
kart = ADAY.set_index("ADAY").loc[list(SECIM.values())].reset_index()
kart.insert(0, "SÜRÜM", list(SECIM))
goster(kart, ["SÜRÜM"] + SUTUN)
ERKEN, GEC = list(CONFIG["SURUMLER"])
# En az 2 girdi kuralı neyi değiştirdi?
# Kod 17 / 40
if len(ELENEN):
   kiyas = pd.concat([pd.concat([kart[kart["SÜRÜM"] == ad].assign(DURUM="seçilen"),
                                 ELENEN[ELENEN["BILGI_AY"] <= b].head(1).assign(SÜRÜM=ad, DURUM="en iyi tek girdili (elendi)")]) for ad, b in CONFIG["SURUMLER"].items()])
   goster(kiyas, ["SÜRÜM", "DURUM", "ADAY", "SKOR", "WMAPE", "MAKS", "KOR1", "KOR3", "D1W", "SAPMA", "BLOK_WMAPE", "BLOK_TREND"])
# Oran noktası: ortanca mı, biraz altı mı?
# Kod 18 / 40
def kantil_tablosu(noktalar=(0.30, 0.35, 0.40, 0.45, 0.50, 0.60)):
   satirlar = []
   for ad, m in MODELLER.items():
       for q in noktalar if m[0] == "D" else ():
           s = tablo_yap([m], *(v[None, :] for v in sinav((m[0], m[1], q)))).iloc[0]
           satirlar.append({"SÜRÜM": ad, "NOKTA": q, **{k: s[k] for k in ("SKOR", "WMAPE", "SAPMA", "KOR3", "BLOK_WMAPE", "BLOK_SAPMA")}})
   return pd.DataFrame(satirlar)
 
 
KANTIL = kantil_tablosu()
for ad, t in KANTIL.groupby("SÜRÜM", sort=False):
   t = t.set_index("NOKTA")["SKOR"]
   yakin = t.index[t <= t.min() + CONFIG["YAKINLIK"]]
   nokta = min(yakin, key=lambda q: (abs(q - CONFIG["ORAN_KANTIL"]), t[q]))
   MODELLER[ad] = ("D", MODELLER[ad][1], nokta)
   print(f"{ad}: oran noktası {tr(nokta, 2)} (SKOR ortancada {tr(t[CONFIG['ORAN_KANTIL']])}, en iyi noktada {tr(t.min())})")
display(KANTIL.style.format({"NOKTA": lambda v: tr(v, 2), **{k: lambda v: tr(v) for k in KANTIL.columns[2:]}}).hide(axis="index"))
# 12. Formüller
# Kod 19 / 40
def son_egitim(model):
   o = ogren(model, girdi_hazirla(model, d), Y, OLGUN_NO)
   return float(o[0]) if model[0] == "D" else o
 
 
def formul(model):
   o = son_egitim(model)
   if model[0] == "D":
       n = len(model[1])
       ic = model[1][0] if n == 1 else f"({carpim(model[1], ' × ')})^(1/{n})"
       return f"90_12 = {ic} × {tr(o, 3)}"
   return f"90_12 = {tr(o[0] * 100, 3)} " + " ".join(f"{tr(k, 3, True)}·{g}" for g, k in zip(model[1], o[1]))
 
 
for ad, m in MODELLER.items():
   print(f"{ad} | {formul(m)}")
   x = girdi_hazirla(m, d)
   gecmis = [np.exp(np.quantile(np.log(Y[OLGUN_NO[:n]] / x[OLGUN_NO[:n]]), m[2])) for n in range(CONFIG["MIN_TRAIN"], len(OLGUN_NO) + 1)] if m[0] == "D" else []
   if gecmis:
       print(f"          oran, veri biriktikçe {tr(min(gecmis), 2)} – {tr(max(gecmis), 2)} aralığında kaldı")
# 13. Performans Tablosu ve Grafik
# Kod 20 / 40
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
# Kod 21 / 40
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
KIYAS = pd.DataFrame([s for ad, p in {**{f"V25 {a}": p for a, p in WF.items()}, "Güncel model": G, "Naif (son 6 kohort ort.)": NAIF}.items() for s in perf_satiri(ad, p)])
display(KIYAS.sort_values("DÖNEM", key=lambda k: k.map({x: i for i, x in enumerate(DONEMLER)}), kind="stable").style.format(PF, na_rep="-").hide(axis="index"))
 
donus = pd.DataFrame([{"MODEL": ad, "Validasyon": "{}/{}".format(*donus_noktasi(p, VAL)), "Validasyon + OOT": "{}/{}".format(*donus_noktasi(p, VO))} for ad, p in {**{f"V25 {a}": p for a, p in WF.items()}, "Güncel model": G, "Naif": NAIF}.items()])
print("Dönüş noktası: aylık yön değiştiğinde yeni yönü bilme")
display(donus.style.hide(axis="index"))
# Kod 22 / 40
HATA = pd.DataFrame({"KOHORT": DONEM[VO], "BÖLGE": np.where(np.isin(VO, OOT), "OOT", "Val."), "GERÇEKLEŞEN": Y[VO] * 100,
                    **{ad: p[VO] * 100 for ad, p in WF.items()}, "Güncel": G[VO] * 100,
                    **{f"{ad} fark %": (p[VO] / Y[VO] - 1) * 100 for ad, p in WF.items()}, "Güncel fark %": (G[VO] / Y[VO] - 1) * 100})
farklar = [k for k in HATA.columns if k.endswith("fark %")]
boya = lambda v: "color:#C8102E;font-weight:bold" if abs(v) > CONFIG["KABUL_SINIRI"] else ""
print(f"Kohort kohort fark (kırmızı: ±%{CONFIG['KABUL_SINIRI']:.0f} dışında)")
display(HATA.style.format({**{k: lambda v: tr(v, 2) for k in ["GERÇEKLEŞEN", *WF, "Güncel"]}, **{k: lambda v: tr(v, 0, True) for k in farklar}}).map(boya, subset=farklar).hide(axis="index"))
# 15. İstatistiksel Testler
# Kod 23 / 40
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
# 16. Veri Sızıntısı ve Aşırı Uyum Testleri
# Kod 24 / 40
def gelecek_boz(T, rng):
   veri = d.copy()
   gec = (veri["HEDEF_ERISIM"] >= T).to_numpy()
   veri.loc[gec, HEDEF] = rng.uniform(0.001, 0.2, gec.sum())
   for k in ONCU_KODLARI:
       gec = (veri["AY"] + oncul_ay(k) >= T).to_numpy()
       veri.loc[gec, ON(k)] = rng.uniform(0.001, 0.2, gec.sum())
   return veri
 
 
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
   x, sonuc = girdi_hazirla(m, d), []
   for _ in range(200):
       veri = d.copy()
       veri.loc[OLGUN_NO, HEDEF] = rng.permutation(Y[OLGUN_NO])
       y = veri[HEDEF].to_numpy(float)
       sonuc.append(wmape(y[VAL], ileri(m, VAL, veri=veri)[VAL]))
   gercek_w = olc(WF[ad], VAL)["WMAPE"]
   KARISTIRMA[ad] = (sum(s <= gercek_w for s in sonuc) + 1) / (len(sonuc) + 1)
   print(f"{ad}: hedef karıştırılınca WMAPE ortalama %{tr(np.mean(sonuc))} (gerçekte %{tr(gercek_w)}); gerçekten iyi çıkan {sum(s <= gercek_w for s in sonuc)}/200")
# Kod 25 / 40
def en_iyi_skor(veri=None):
   """D aramasının tamamını yapar; her sürüm için ulaşılan en iyi SKOR."""
   skor = {ay: ((olc(p, VAL)["SKOR"] + olc(q, GEL, 4)["SKOR"]) / 2).min() for ay, (_, grup) in D_GRUP.items() for p, q in [sinav(grup, veri)]}
   return {b: min(v for ay, v in skor.items() if ay <= b) for b in CONFIG["SURUMLER"].values()}
 
 
def sahte_oncul(rng):
   """Bütün öncüller aynı miktarda zamanda kaydırılır: aralarındaki ilişki korunur, hedefle bağları kopar."""
   veri, kay = d.copy(), int(rng.integers(5, len(OLGUN_NO) - 5))
   for k in ONCU_KODLARI:
       veri.loc[OLGUN_NO, ON(k)] = np.roll(d[ON(k)].to_numpy(float)[OLGUN_NO], kay) * np.exp(rng.normal(0, 0.03, len(OLGUN_NO)))
   return veri
 
 
rng = np.random.default_rng(25)
SAHTE_P = {}
gercek_s, sahte = en_iyi_skor(), [en_iyi_skor(sahte_oncul(rng)) for _ in range(200)]
for ad, b in CONFIG["SURUMLER"].items():
   s = np.array([v[b] for v in sahte])
   SAHTE_P[ad] = ((s <= gercek_s[b]).sum() + 1) / (len(s) + 1)
   print(f"{ad}: gerçek veride en iyi SKOR {tr(gercek_s[b])} | sahte öncüllerle en iyi {tr(s.min())}, ortanca {tr(np.median(s))} | gerçeğe ulaşan {int((s <= gercek_s[b]).sum())}/200")
# Kod 26 / 40
def zamaninda_secim(b):
   """Her katta: yalnız o gün sonucu bilinen kohortlarda blok CV ile en iyi D modeli seçilir ve o kat tahmin edilir."""
   p, kayit = np.full(len(d), np.nan), []
   for kat in katlar(VAL, CONFIG["KAT_AY"]) + katlar(OOT, CONFIG["KAT_AY"]):
       e = bilinen(kat[0], b)
       if len(e) < 8:
           continue
       skorlar = [(s, m) for ay, (liste, grup) in D_GRUP.items() if ay <= b for s, m in zip(olc(blok_cv(grup, e), e)["SKOR"], liste)]
       m = min(skorlar, key=lambda v: v[0])[1]
       p[kat] = ileri(m, kat)[kat]
       kayit.append({"KAT": aralik(kat), "BİLİNEN KOHORT": len(e), "O GÜN SEÇİLEN": ad_yaz(m), "O GÜNKÜ SEÇİMİN HATASI %": wmape(Y[kat], p[kat])})
   return p, pd.DataFrame(kayit)
 
 
for ad, b in CONFIG["SURUMLER"].items():
   p, kayit = zamaninda_secim(b)
   kayit["SABİT MODELİN HATASI %"] = [wmape(Y[k], WF[ad][k]) for k in katlar(VAL, CONFIG["KAT_AY"]) + katlar(OOT, CONFIG["KAT_AY"]) if np.isfinite(p[k]).all()]
   print(f"{ad} (sabit model: {SECIM[ad]})")
   display(kayit.style.format({k: lambda v: tr(v) for k in kayit.columns[3:]}).hide(axis="index"))
# Kod 27 / 40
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
   if m[0] == "D":
       duyarli += [dene(f"{ad}: oran noktası {tr(q, 2)}", (m[0], m[1], q)) for q in (0.40, 0.45, 0.50) if q != m[2]]
display(pd.DataFrame(duyarli).style.format({k: lambda v: tr(v) for k in ("WMAPE", "SAPMA", "KOR1", "KOR3", "OOT WMAPE", "BLOK WMAPE")}).hide(axis="index"))
 
# Ağırlıklar ve kohortlar oynatılınca hangi öncül grubu kazanıyor?
def secim_kararliligi(b, tekrar=500):
   """Ağırlıklar rastgele oynatılır, her sınavdan 2 aylık bir blok atılır; aynı seçim kuralı yeniden uygulanır."""
   rng, w0, say = np.random.default_rng(25), np.array(list(CONFIG["AGIRLIK"].values())), Counter()
   gruplar = [(liste, *sinav(grup)) for ay, (liste, grup) in D_GRUP.items() if ay <= b]
   modeller = [m for liste, _, _ in gruplar for m in liste]
   P, Q = (np.concatenate([g[i] for g in gruplar]) for i in (1, 2))
   t = pd.DataFrame({"ADAY": [ad_yaz(m) for m in modeller], "OGRENILEN": 1, "GIRDI_N": [len(set(m[1])) for m in modeller]})
   val_kat, gel_kat = katlar(VAL, 2), katlar(GEL, 2)
   for _ in range(tekrar):
       w = rng.dirichlet(w0 * 20)
       x = olc(P, np.setdiff1d(VAL, val_kat[rng.integers(len(val_kat))]))
       z = olc(Q, np.setdiff1d(GEL, gel_kat[rng.integers(len(gel_kat))]), 4)
       skor = sum(a * (x[k] + z[k]) / 2 for a, k in zip(w, CONFIG["AGIRLIK"]))
       try:
           say[sade_sec(t.assign(SKOR=skor, WMAPE=x["WMAPE"], EN_KOTU=x["EN_KOTU"]))] += 1
       except ValueError:
           say["kapıyı geçen yok"] += 1
   return pd.Series(say).sort_values(ascending=False) / tekrar * 100
 
 
KARARLILIK = {ad: secim_kararliligi(b) for ad, b in CONFIG["SURUMLER"].items()}
for ad, s in KARARLILIK.items():
   print(f"\n{ad}: ağırlıklar ve kohortlar 500 kez oynatılınca kazananlar")
   print("  " + " | ".join(f"{a} %{v:.0f}" for a, v in s.head(4).items()))
# 17. Puan Kartı (100 üzerinden)
# Kod 28 / 40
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
   return {f"{diger} aylık kat": max(artis(ileri(model, VAL, diger), p0, VAL), artis(blok_cv(model, GEL, diger), q0, GEL)),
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
                          "OOT seçimde kullanılmadı": not set(OOT) & set(np.r_[VAL, GEL])} for ad, m in MODELLER.items()})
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
   print(f"V25 {ad}: {tr(PUAN[ad])} / 100 → {'GEÇTİ' if PUAN[ad] >= GECME_NOTU and KOSUL[ad].all() else 'KALDI'} (sınır {GECME_NOTU})")
print("\nDuyarlılık ayrıntısı (WMAPE artışı, puan):", {ad: {k: tr(x, 1, True) for k, x in duyarlilik(m).items()} for ad, m in MODELLER.items()})
# 18. Yorum
# 19. Gelecek Tahmini
# Kod 29 / 40
TAHMIN_NO = np.flatnonzero(~d["OLGUN"] & d[[ON(k) for k in MODELLER[ERKEN][1]]].notna().all(axis=1))
TAHMIN = pd.DataFrame({"KOHORT": DONEM[TAHMIN_NO], "GÖZLENEN AY": d["GOZLENEN_AY"].iloc[TAHMIN_NO].to_numpy()})
GELECEK, BANT = {}, {}
for ad, m in MODELLER.items():
   x, o = girdi_hazirla(m, d), son_egitim(m)
   p = uygula(m, o, x, TAHMIN_NO)
   alt, ust = np.quantile(Y[OLGUN_NO] / blok_cv(m, OLGUN_NO)[OLGUN_NO], [0.1, 0.9])
   BANT[ad] = alt, ust
   olcu = x if x.ndim == 1 else x[:, 0]
   disi = olcu[TAHMIN_NO] > olcu[OLGUN_NO].max()
   GELECEK[ad] = pd.Series(p * 100, index=TAHMIN_NO)
   TAHMIN[ad] = p * 100
   TAHMIN[f"{ad} bant"] = [f"{tr(v * alt * 100, 2)} – {tr(v * ust * 100, 2)}" if np.isfinite(v) else "-" for v in p]
   TAHMIN[f"{ad} aralık dışı"] = np.where(disi & np.isfinite(p), "evet", "")
TAHMIN["Güncel model"] = G[TAHMIN_NO] * 100
TAHMIN["Kontrol: bugüne kadarki 90+"] = d["BIRIKEN"].iloc[TAHMIN_NO].to_numpy() * 100
display(TAHMIN.style.format({k: lambda v: tr(v, 2) for k in [*MODELLER, "Güncel model", "Kontrol: bugüne kadarki 90+"]}, na_rep="-").hide(axis="index"))
# 20. V25 Sunum Grafikleri
# Kod 30 / 40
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
giren = {g: ad for ad, m in reversed(MODELLER.items()) for g in m[1]}                    # modele giren öncül → sürüm (rengi)
 
 
def baslik(fig, yazi, alt=None):
   fig.text(0.012, 0.985, yazi, fontsize=20, fontweight="bold", va="top")
   if alt:
       fig.text(0.012, 1 - 0.52 / fig.get_figheight(), alt, color=RENK["YAZI"], va="top")
# Slayt 2 · 12M90 sık yön değiştiriyor
# Kod 31 / 40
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
# Kod 32 / 40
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
# Slayt 4 · Başvuru metrikleri 2023'ten beri yol göstermiyor
# Kod 33 / 40
@slayt_stili
def slayt4_basvuru():
   fig, eksen = plt.subplots(1, 4, figsize=(16, 4.4))
   fig.subplots_adjust(left=0.012, right=0.988, top=0.66, bottom=0.12, wspace=0.1)
   en_guclu = max(abs(np.corrcoef(d[k].to_numpy(float)[OLGUN_NO], Y[OLGUN_NO])[0, 1]) for k in EK.values())
   baslik(fig, "Başvuru metrikleri 2023’ten beri yol göstermiyor")
   egilim_lejanti(fig, [(RENK["YESIL"], f"Başvuru anı metriği (12M90 ile korelasyonu en çok {tr(en_guclu, 2)}; modele girmedi)")])
   metrikler = [("KKB skoru", "KKB", 1, binlik), ("MM skoru", "MM", 100, lambda v: f"%{tr(v, 1)}"), ("Kalibre PD", "PD", 100, lambda v: f"%{tr(v, 2)}"),
                ("Ortalama limit", "LIMIT", 1, lambda v: f"\\${binlik(v)}")]
   for ax, (ad, k, carpan, bicim) in zip(eksen, metrikler):
       egilim_paneli(ax, ad, EK[k], RENK["YESIL"], bicim, carpan)
 
 
slayt4_basvuru()
# Slayt 5 · Modelin öğrendiği tek sayı: dönüşüm oranı
# Kod 34 / 40
@slayt_stili
def slayt5_donusum():
   fig, (sol, sag) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [2, 1]})
   fig.subplots_adjust(left=0.04, right=0.985, top=0.79, bottom=0.08, wspace=0.12)
   baslik(fig, "Modelin öğrendiği tek sayı: dönüşüm oranı", "Dönüşüm oranı = 12. aydaki 90+ ÷ erken gecikme. 2023’ün ikinci yarısında kabardı, 2025’in çoğunda bugün kullanılan oranın altında kaldı.")
   for ad, m in MODELLER.items():
       oran = Y / girdi_hazirla(m, d) if m[0] == "D" else Y / uygula(m, son_egitim(m), girdi_hazirla(m, d), np.arange(len(d)))
       merkez = son_egitim(m) if m[0] == "D" else 1
       sol.plot(OLGUN_NO, oran[OLGUN_NO] / merkez, color=RENK[ad], lw=2.4, marker="o", ms=4, label=f"{ad} model" + (f": bugünkü oran {tr(merkez, 3)}" if m[0] == "D" else ""))
   sol.axhline(1, color=RENK["GERCEK"], lw=1.4, ls=(0, (5, 3)))
   sol.set_xticks(OLGUN_NO[::3], [ay_adi(i)[2:] for i in OLGUN_NO[::3]])
   sol.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1)))
   sol.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)
   sol.legend(loc="upper right", frameon=False)
   sol.set_title("Gerçekleşen oran ÷ bugün kullanılan oran", loc="left", fontweight="bold", fontsize=13)
 
   r = {k: Y[OLGUN_NO] / d[ON(k)].to_numpy(float)[OLGUN_NO] for k in ONCU_KODLARI}
   oynak = pd.Series({k: v.std() / v.mean() * 100 for k, v in r.items()}).sort_values()
   sag.barh(range(len(oynak)), oynak, height=0.68, color=[RENK[giren[k]] if k in giren else SOLUK for k in oynak.index])
   for i, v in enumerate(oynak):
       sag.text(v + 0.4, i, f"%{tr(v)}", va="center", fontweight="bold" if oynak.index[i] in giren else "normal")
   sag.set(yticks=range(len(oynak)), yticklabels=oynak.index, xticks=[], xlim=(0, oynak.max() * 1.15))
   sag.invert_yaxis()
   sag.spines["bottom"].set_visible(False)
   sag.set_title("Oranın oynaklığı (renkli: modele giren)", loc="left", fontweight="bold", fontsize=13)
 
 
slayt5_donusum()
# Slayt 6 · Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı
# Kod 35 / 40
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
# Kod 36 / 40
@slayt_stili
def slayt7_arama():
   en_iyi = lambda grup: tuple(grup.sort_values("SKOR").iloc[0][["SKOR", "WMAPE"]]) if len(grup) else None
   metrik = ADAY["ADAY"].str.contains("|".join(EK))
   paneller = {
       "Bilgi ayı": {f"{k}. ay": en_iyi(ADAY[ADAY["BILGI_AY"] == k]) for k in sorted(ADAY["BILGI_AY"].unique())},
       "Farklı girdi sayısı": {**({"1 (filtre dışı)": en_iyi(ELENEN)} if len(ELENEN) else {}), **{str(k): en_iyi(ADAY[ADAY["GIRDI_N"] == k]) for k in sorted(ADAY["GIRDI_N"].unique())}},
       "Model yapısı": {"Dönüşüm (D)": en_iyi(ADAY[ADAY["ADAY"].str.startswith("D")]), "Ridge (R)": en_iyi(ADAY[ADAY["ADAY"].str.startswith("R")])},
       "Başvuru metriği eklemek": {"Yok": en_iyi(ADAY[~metrik]), **{ad: en_iyi(ADAY[ADAY["ADAY"].str.contains(k)]) for ad, k in [("MM", "MM"), ("KKB", "KKB"), ("Limit", "LIMIT"), ("PD", "PD")]}}}
   fig = plt.figure(figsize=(16, 5.2))
   eksen = [fig.add_axes([x, 0.03, w, 0.71]) for x, w in [(0.048, 0.115), (0.25, 0.115), (0.452, 0.115), (0.625, 0.115), (0.865, 0.115)]]
   toplam = len(ADAY) + len(ELENEN)
   baslik(fig, f"{binlik(toplam)} aday denendi; tek oranlı dönüşüm yapısı öne çıktı")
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
   ax.set(xlim=(0, 22), ylim=(5.6, -0.6), xticks=[], yticks=range(len(m) + 1), yticklabels=["V25", *m.index])
   ax.set_ylim(6.6, -0.6)
   ax.spines["bottom"].set_visible(False)
   ax.set_title("Makine öğrenmesi, val. hatası", loc="left", fontweight="bold", fontsize=13, x=-0.72, pad=16)
 
 
slayt7_arama()
# Slayt 8 · Yüzlerce adaydan iki sade modele
# Kod 37 / 40
import textwrap
 
TERIM = {"KKB": "ortalama KKB skoru", "MM": "ortalama MM skoru", "PD": "kalibre PD", "LIMIT": "ortalama limit"}
 
 
def fonksiyon_yaz(model):
   """Modelin açık fonksiyonu, öğrenilen katsayılarla (Bölüm 12'deki formül). Oranlar yüzde olarak girilir ve çıkar."""
   if model[0] == "D":
       return formul(model)
   sabit, k = son_egitim(model)                                       # ridge: doğrusal toplam
   return f"90_12 = {tr(sabit * 100, 3)}" + "".join(
       f" {'+' if v >= 0 else '−'} {tr(abs(v), 3) if g in ONCU_KODLARI else tr(abs(v) * 100, 5)}·{g}" for g, v in zip(model[1], k))
 
 
def terim_yaz(model):
   """Fonksiyondaki her terimin anlamı."""
   oncul = [f"{k}: {oncul_ay(k)}. ayda {k.split('_')[0]}+ gün gecikmedeki tutarın oranı (%)" if k in ONCU_KODLARI else f"{k}: {TERIM[k]}" for k in dict.fromkeys(model[1])]
   oran = [f"{tr(son_egitim(model), 3)}: dönüşüm oranı (90_12 ÷ öncül ortalaması), geçmiş kohortların {tr(model[2], 2)} noktası"] if model[0] == "D" else []
   return oncul + oran
 
 
@slayt_stili
def slayt8_huni():
   fig, eksen = plt.subplots(2, 2, figsize=(16, 7.3), gridspec_kw={"height_ratios": [4.0, 1.75]})
   fig.subplots_adjust(left=0.012, right=0.988, top=0.855, bottom=0.015, wspace=0.03, hspace=0.06)
   baslik(fig, f"{binlik(len(ADAY) + len(ELENEN))} adaydan iki sade modele")
   for ax, kutu, (ad, b) in zip(*eksen, CONFIG["SURUMLER"].items()):
       havuz = ADAY[ADAY["BILGI_AY"] <= b]
       gecen = havuz[havuz["EN_KOTU"] <= CONFIG["EN_KOTU_MAX"]]
       yakin = gecen[gecen["SKOR"] <= gecen["SKOR"].min() + CONFIG["YAKINLIK"]]
       assert sade_sec(havuz) == SECIM[ad]                            # Bölüm 11'deki seçimle aynı olmalı
       adimlar = [(len(havuz) + int((ELENEN["BILGI_AY"] <= b).sum()), f"aday, en geç {b}. ay bilgisi"), (len(havuz), f"en az {CONFIG['MIN_GIRDI']} farklı girdi"),
                  (len(gecen), f"kötü yarıda bile hata ≤ %{CONFIG['EN_KOTU_MAX']:.0f}"), (len(yakin), f"en iyi skorun {tr(CONFIG['YAKINLIK'])} puan yakınında"), (1, f"en sadesi: {carpim(MODELLER[ad][1])}")]
       for i, (sayi, yazi) in enumerate(adimlar):                     # çubuk boyu adım sırasını gösterir, sayıyla orantılı değildir
           genislik, son = 52 - 7 * i, i == len(adimlar) - 1
           ax.barh(i, genislik, height=0.8, color=RENK["GERCEK"] if son else RENK[ad])
           ax.text(1.5, i, binlik(sayi), color="white", fontsize=18, fontweight="bold", va="center")
           ax.text(genislik + 1.5, i, yazi, va="center", color=RENK["GERCEK"] if son else RENK["YAZI"], fontsize=13, fontweight="bold" if son else "normal")
       ax.set(xlim=(0, 100), ylim=(len(adimlar) - 0.5, -0.5))
       ax.set_title(f"{ad} model", loc="left", fontweight="bold", fontsize=14, color=RENK[ad])
       ax.axis("off")
       # Altta: modelin açık fonksiyonu ve terimlerin anlamı
       kutu.set(facecolor="#F1F4F8", xticks=[], yticks=[])
       kutu.spines[:].set_visible(False)
       kutu.text(0.02, 0.91, f"{ad} modelin fonksiyonu", transform=kutu.transAxes, va="top", fontsize=12, fontweight="bold", color=RENK[ad])
       kutu.text(0.02, 0.72, textwrap.fill(fonksiyon_yaz(MODELLER[ad]), 74), transform=kutu.transAxes, va="top", fontsize=14, fontweight="bold")
       kutu.text(0.02, 0.07, "\n".join(terim_yaz(MODELLER[ad])), transform=kutu.transAxes, va="bottom", fontsize=11.5, color=RENK["YAZI"], linespacing=1.4)
 
 
slayt8_huni()
# Slayt 9 · Hata: güncel model ve V25
# Kod 38 / 40
@slayt_stili
def slayt9_hata():
   fig, (sol, sag) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 2.1]})
   fig.subplots_adjust(left=0.035, right=0.985, top=0.8, bottom=0.12, wspace=0.12)
   seriler = [("Güncel model", G, RENK["GUNCEL"]), *[(f"V25 {ad}", p, RENK[ad]) for ad, p in WF.items()]]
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
# Kod 39 / 40
@slayt_stili
def slayt10_trend():
   fig, eksen = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
   fig.subplots_adjust(left=0.04, right=0.985, top=0.78, bottom=0.12, wspace=0.05)
   dg = np.diff(Y[VO]) * 100
   for ax, (ad, p) in zip(eksen, WF.items()):
       ax.bar(np.arange(len(dg)) - 0.2, dg, width=0.38, color=RENK["GERCEK"], label="Gerçekleşen")
       ax.bar(np.arange(len(dg)) + 0.2, np.diff(p[VO]) * 100, width=0.38, color=RENK[ad], label=f"V25 {ad}")
       ax.axhline(0, color=RENK["GRI"], lw=1)
       ax.set_xticks(range(0, len(dg), 3), [ay_adi(i) for i in VO[1:][::3]])
       (dv, nv), (dt, nt) = donus_noktasi(p, VAL), donus_noktasi(p, VO)
       ax.set_title(f"{ad}: dönüşlerin validasyonda {dv}/{nv}, OOT dahil {dt}/{nt} tanesi doğru", loc="left", fontweight="bold", fontsize=13)
       ax.legend(frameon=False, loc="upper right")
   eksen[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1, True) if v else "0"))
   baslik(fig, "Trend değişimi: bir önceki aya göre değişim (puan)")
 
 
slayt10_trend()
# Slayt 11-12 · Tahminler
# Kod 40 / 40
def tahmin_tablosu(ax, ad):
   """Grafiğin altındaki tablo: bütün modellerin aylık tahminleri (%). Grafikteki model koyu yazılır ve bandı eklenir."""
   yaz = lambda v: tr(v, 2) if np.isfinite(v) else "–"
   satirlar = [("Tahmin (%)", [ay_adi(i) for i in TAHMIN_NO], "baslik")]
   for m in MODELLER:
       satirlar.append((f"V25 {m} model", [yaz(v) for v in GELECEK[m]], "secili" if m == ad else ""))
       if m == ad:
           satirlar.append(("%10-90 hata bandı", [f"{yaz(v * BANT[m][0])} – {yaz(v * BANT[m][1])}" if np.isfinite(v) else "–" for v in GELECEK[m]], "bant"))
   satirlar.append(("Güncel model", [yaz(v) for v in G[TAHMIN_NO] * 100], ""))
   ilk = 0.15                                                                     # ilk sütunun genişliği
   en = (1 - ilk) / len(TAHMIN_NO)
   for i, (isim, degerler, tur) in enumerate(satirlar):
       if tur in ("secili", "bant"):
           ax.axhspan(i - 0.5, i + 0.5, color=RENK[ad], alpha=0.10, lw=0)
       if tur != "secili":                                                        # modelin satırı ile bandı arasına çizgi çekilmez
           ax.axhline(i + 0.5, color=RENK["GRI"] if tur == "baslik" else RENK["IZGARA"], lw=1)
       bicim = {"va": "center", "fontsize": 11 if tur == "bant" else 12.5, "fontweight": "bold" if tur in ("baslik", "secili") else "normal",
                "color": RENK[ad] if tur == "secili" else RENK["YAZI"] if tur in ("baslik", "bant") else RENK["GERCEK"]}
       ax.text(0.008, i, isim, **bicim)
       for j, deger in enumerate(degerler):
           ax.text(ilk + (j + 0.5) * en, i, deger, ha="center", **bicim)
   ax.set(xlim=(0, 1), ylim=(len(satirlar) - 0.5, -0.5))
   ax.axis("off")
 
 
@slayt_stili
def slayt11_tahmin(ad):
   p, gelecek = WF[ad], GELECEK[ad].dropna()
   fig, (ax, alt) = plt.subplots(2, 1, figsize=(16, 9.4), gridspec_kw={"height_ratios": [5.6, 1.85]})
   fig.subplots_adjust(left=0.045, right=0.985, top=0.87, bottom=0.015, hspace=0.14)
   ax.axvspan(OOT[0] - 0.5, OOT[-1] + 0.5, color=RENK["OOT"], lw=0)
   ax.axvspan(OOT[-1] + 0.5, len(d) - 0.5, color=RENK["TAHMIN"], lw=0)
   ax.fill_between(gelecek.index, gelecek * BANT[ad][0], gelecek * BANT[ad][1], color=RENK[ad], alpha=0.14, lw=0, label="%10-90 hata bandı")
   g = np.flatnonzero(np.isfinite(G) & (np.arange(len(d)) >= VAL[0] - 3))
   ax.plot(g, G[g] * 100, color=RENK["GUNCEL"], lw=2, ls=(0, (5, 3)), label="Güncel model")
   o = OLGUN_NO[OLGUN_NO >= VAL[0] - 3]
   ax.plot(o, Y[o] * 100, color=RENK["GERCEK"], lw=2.8, marker="o", ms=5, label="Gerçekleşen")
   ax.plot(VO, p[VO] * 100, color=RENK[ad], lw=2.4, marker="o", ms=4, label=f"V25 {ad} model")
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
   baslik(fig, f"V25 {ad} model: tahmin {bilgi_ayi(MODELLER[ad])}. ayın sonunda hazır",
          f"Hata (WMAPE): validasyon %{tr(olc(p, VAL)['WMAPE'])}, OOT %{tr(olc(p, OOT)['WMAPE'])}   ·   güncel model aynı kohortlarda %{tr(olc(G, VAL)['WMAPE'])} ve %{tr(olc(G, OOT)['WMAPE'])}")
   h, e = ax.get_legend_handles_labels()
   sira = [e.index(k) for k in ("Gerçekleşen", f"V25 {ad} model", "%10-90 hata bandı", "Güncel model")]
   ax.legend([h[i] for i in sira], [e[i] for i in sira], loc="lower left", bbox_to_anchor=(0, 0.995), ncol=4, frameon=False)
   tahmin_tablosu(alt, ad)
 