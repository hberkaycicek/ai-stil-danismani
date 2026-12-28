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
GIRDI_AYI = {**{k: oncul_ay(k) for k in ONCUL_KODLARI}, **{k: 0 for k in TUM_METRIKLER}}  # girdinin bilindiği ay
# aday havuzu
ADAY_ONCUL = [k for k in ONCUL_KODLARI if k not in CONFIG["HARIC_GIRDILER"]]
ADAY_METRIK = [k for k in (TUM_METRIKLER if CONFIG["ORTALAMA_3AY"] else METRIK_KOLON) if k not in CONFIG["HARIC_GIRDILER"]]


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


def girdi_siniri_yaz(sinirlar):
    """Girdi sınırının yazılışı: iki modelde aynıysa '3', farklıysa '2 aylık 3, 4 aylık 4'."""
    yazi = ["sınırsız" if s == np.inf else str(s) for s in sinirlar.values()]
    return yazi[0] if len(set(yazi)) == 1 else ", ".join(f"{ad} {s}" for ad, s in zip(MODEL_AY, yazi))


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
        ("MIN_GIRDI", "En az farklı girdi; katsayıları her fold'da sıfırdan farklı", girdi_siniri_yaz(MIN_GIRDI)),
        ("MAX_GIRDI", "En çok girdi", girdi_siniri_yaz(MAX_GIRDI)),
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
