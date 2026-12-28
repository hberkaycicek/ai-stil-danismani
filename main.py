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



## 5 - Eğitim, validasyon ve OOT

* **OOT:** sonucu belli son `OOT_AY` kohort. Aday seçiminde kullanılmaz; yalnız sondaki tek kontrolde bakılır (Bölüm 9.1).
* **Validasyon:** en az `MIN_TRAIN` kohortla eğitilebilen ilk kohorttan OOT'ye kadar. `VAL_AY` verilirse yalnız son o kadar kohort alınır.
* **Walk-forward:** validasyon `FOLD_AY` uzunluğunda fold'lara bölünür. Her fold'da model, yalnız o gün sonucu bilinen kohortlarla yeniden eğitilir.

**Boşluk nasıl hesaplanıyor?** Bir kohortun sonucu 12 ay sonra belli olur. 2 aylık model tahmini 2. ayın sonunda yapar; o gün en yeni 9 kohortun sonucu daha belli değildir, bunlar eğitime alınmaz. 4 aylık model iki ay daha beklediği için boşluk 7 kohorttur. Yani **boşluk = 12 − model ayı − 1**. Tablo her fold'da bunu denetler; kural bozulursa defter durur.

**Ayar değişince düzen nasıl uyum sağlar?** Tarihler, fold'lar ve boşluk yeniden hesaplanır. Validasyonda `MIN_TREND_KOHORT`'tan (ya da verdiğiniz `VAL_AY`'dan) az kohort kalırsa `MIN_TRAIN` yalnız gerektiği kadar, en çok `MIN_TRAIN_ALT`'a kadar kısalır. Fold sayısı `MIN_FOLD`'un altında kalırsa `FOLD_AY` yine yalnız gerektiği kadar kısalır. İkisi de aşağıda yazılır; bu kararlar kohort sayısına bakar, hataya bakmaz.

Varsayılan düzen: 2023-06 başlangıç, en az 7 kohort eğitim, 3 aylık fold, 6 ay OOT.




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



## 6 - Regresyon motoru

`90_12 = sabit + katsayı₁ × girdi₁ + katsayı₂ × girdi₂` (üçüncü girdi varsa aynı biçimde eklenir)

| Aile | Katsayılar nasıl bulunur? |
|---|---|
| Doğrusal | En küçük kareler, ceza yok |
| Ridge | Ceza katsayıları küçültür; benzer girdiler yükü paylaşır |
| Lasso | Ceza zayıf girdinin katsayısını sıfırlayabilir |
| ElasticNet | İkisinin yarı yarıya karışımı |

* Girdiler ve hedef **yalnız o fold'un eğitim kohortlarıyla** standartlaştırılır; gelecekten ortalama ya da sapma taşınmaz.
* **Katsayı nasıl okunur?** Katsayı 1,5 ise girdi 0,1 puan artınca tahmin 0,15 puan artar.
* **Logaritma** (`LOG_DONUSUM`): varsayılan kapalıdır. `True` yapılırsa regresyon, girdiler ve hedefin logaritmasıyla kurulur; formül çarpımlı olur: `90_12 = sabit × girdi₁^üs₁ × girdi₂^üs₂`.
* Ceza kohort başınadır; eğitim uzadıkça ayrıca ayarlamak gerekmez.
* Binlerce aday aynı anda çözülsün diye çözücü burada yazılmıştır; hücrenin sonunda scikit-learn ile karşılaştırılır.

Bütün hata sayıları **walk-forward** sınavındandır (`ileri`). **Blok çapraz doğrulama** (`blok_cv`) seçimde kullanılmaz; yalnız hata bandı ve yardımcı testler içindir.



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
    kodlar = [*ONCUL_KODLARI, *TUM_METRIKLER]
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



## 7 - Ölçüler ve karar skoru

| Ölçü | Anlamı |
|---|---|
| `WMAPE` | Toplam mutlak hata ÷ toplam gerçekleşen (%) |
| `EN_KOTU` | Validasyonun iki yarısından kötü olanın WMAPE'si |
| `SINIR_ICI` | Farkı kabul sınırının (`KABUL_SINIRI`) içinde kalan kohortların payı (%) |
| `YON1`, `YON3` | 1 ve 3 aylık değişimin yönünü bilme oranı (%) |
| `KOR1`, `KOR3` | 1 ve 3 aylık değişimlerin korelasyonu (yüzde olarak) |
| `TREND_KAYBI` | 100 − dört trend ölçüsünün ortalaması |
| `SAPMA` | Ortalama fazla (+) ya da eksik (−) tahmin (%) |
| `D1W` | Aylık değişimdeki hata ÷ gerçek değişim (%), düşük iyi |
| `SKOR` | `AGIRLIK` ile tartılmış toplam, düşük iyi. **Yalnız validasyondan hesaplanır** |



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
    YON: katsayı yönleri | AKTIF: katsayısı sıfır olmayan girdi sayısı | PAY: en etkili girdinin payı (%);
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
    toplam = np.abs(k).sum(axis=2)
    olculer = {
        "ASIRI_UYUM": np.median(uyum, axis=0), "ARALIK_DISI": np.sum(disi, axis=0), "FOLD_SAPMA": np.mean(sapma, axis=0),
        "YON": (k * beklenen >= 0).all(axis=(0, 2)), "AKTIF": (np.abs(k) > 1e-9).sum(axis=2).min(axis=0),
        "PAY": (np.abs(k).max(axis=2) / np.where(toplam > 0, toplam, np.nan)).max(axis=0) * 100
    }
    return olculer, naif, np.mean(naif_sapma)


def donus_noktasi(p, satirlar):
    """Gerçekleşenin aylık yönü değiştiğinde modelin yeni yönü kaç kez bildiği: (bilinen, toplam)."""
    dy, dt = np.diff(Y[satirlar]), np.diff(p[satirlar])
    donus = np.flatnonzero((np.sign(dy[1:]) != np.sign(dy[:-1])) & (np.abs(dy[1:]) > CONFIG["YON_TOLERANSI"])) + 1
    return int((np.sign(dy[donus]) == np.sign(dt[donus])).sum()), len(donus)




