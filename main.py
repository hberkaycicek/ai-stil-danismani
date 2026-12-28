## 5 - Eğitim, validasyon ve OOT

* **OOT:** sonucu belli son `OOT_AY` kohort. Aday seçiminde kullanılmaz; yalnız sondaki tek kontrolde bakılır (Bölüm 9.1).
* **Validasyon:** en az `MIN_TRAIN` kohortla eğitilebilen ilk kohorttan OOT'ye kadar. `VAL_AY` verilirse yalnız son o kadar kohort alınır.
* **Walk-forward:** validasyon `FOLD_AY` uzunluğunda fold'lara bölünür. Her fold'da model, yalnız o gün sonucu bilinen kohortlarla yeniden eğitilir.

**Boşluk nasıl hesaplanıyor?** Bir kohortun sonucu 12 ay sonra belli olur. 2 aylık model tahmini 2. ayın sonunda yapar; o gün en yeni 9 kohortun sonucu daha belli değildir, bunlar eğitime alınmaz. 4 aylık model iki ay daha beklediği için boşluk 7 kohorttur. Yani **boşluk = 12 − model ayı − 1**. Tablo her fold'da bunu denetler; kural bozulursa defter durur.

**Ayar değişince düzen nasıl uyum sağlar?** Tarihler, fold'lar ve boşluk yeniden hesaplanır. Validasyonda `MIN_TREND_KOHORT`'tan (ya da verdiğiniz `VAL_AY`'dan) az kohort kalırsa `MIN_TRAIN` yalnız gerektiği kadar, en çok `MIN_TRAIN_ALT`'a kadar kısalır. Fold sayısı `MIN_FOLD`'un altında kalırsa `FOLD_AY` yine yalnız gerektiği kadar kısalır. İkisi de aşağıda yazılır; bu kararlar kohort sayısına bakar, hataya bakmaz.

Varsayılan düzen v25_1 ile aynıdır: 2023-02 başlangıç, 8 kohort eğitim, 5 aylık fold, 6 ay OOT.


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

`ln(90_12) = a + üs₁ × ln(girdi₁) + üs₂ × ln(girdi₂)`, yani `90_12 = sabit × girdi₁^üs₁ × girdi₂^üs₂` (üçüncü girdi varsa aynı biçimde eklenir)

| Aile | Katsayılar nasıl bulunur? |
|---|---|
| Doğrusal | En küçük kareler, ceza yok |
| Ridge | Ceza katsayıları küçültür; benzer girdiler yükü paylaşır |
| Lasso | Ceza zayıf girdinin katsayısını sıfırlayabilir |
| ElasticNet | İkisinin yarı yarıya karışımı |

* Girdiler ve hedef **yalnız o fold'un eğitim kohortlarıyla** standartlaştırılır; gelecekten ortalama ya da sapma taşınmaz.
* **Logaritma** (`LOG_DONUSUM`): girdiler ve hedefin logaritmasıyla regresyon kurulur, tahmin yüzdeye geri çevrilir. Üs 0,30 ise girdi %10 artınca tahmin yaklaşık %3 artar. `False` yapılırsa formül toplamalı olur: `90_12 = sabit + katsayı₁ × girdi₁ + katsayı₂ × girdi₂`.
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



## 8 - Aday taraması

Aday = girdi grubu × regresyon ailesi × ceza. Girdi grubunda `MIN_GIRDI` ile `MAX_GIRDI` arası girdi (`None` → sınırsız), bunların en az biri öncül, en çok biri başvuru metriğidir. Hepsi aynı walk-forward sınavına girer. **Tabloda OOT yoktur.**

**Sağlam skor:** adayın kendi skoru ile komşu düzenlerdeki (başlangıç ±1 ay, fold ±1 ay; `DUZEN_DENEME` içinde kalanlar) skorlarının ortalamasıdır; payını `KOMSU_PAYI` belirler. Yalnız tek bir düzende şansla iyi görünen aday geriye düşer.

**Pay:** en etkili girdinin tahmindeki payı (standart katsayıların büyüklüğünden), en yüksek olduğu fold'da. %100 ise model fiilen tek girdilidir.


# 8 - ADAY TARAMASI (OOT'ye bakılmaz)
def aday_gruplari():
    """Bütün adaylar. Birlikte çözülebilenler (aynı ay, girdi sayısı, aile ve ceza) tek Model'de toplanır."""
    en_cok = min(CONFIG["MAX_GIRDI"] or np.inf, len(ADAY_ONCUL) + 1)  # None → sınırsız
    gruplar = [list(g) for n in range(1, int(en_cok) + 1) for g in combinations(ADAY_ONCUL, n)]
    gruplar += [[*g, m] for g in gruplar if len(g) < en_cok for m in ADAY_METRIK]
    ayri = {}
    for g in gruplar:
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
            "GIRDI_N": len(m.girdi[0]), "METRIK": ["".join(k for k in g if k in TUM_METRIKLER) for g in m.girdi]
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


def komsu_duzenler():
    """Seçilen düzenin komşuları (başlangıç ±1 ay, fold ±1 ay), tara() seçenekleri olarak. OOT ayları aynı kalır."""
    komsular = []
    for kay in (-1, 1):
        try:
            veri = kohort_tablosu(int((kohortlar["AY"].iloc[0] + kay).strftime("%Y%m")))
        except ValueError:  # veride o başlangıç yoksa o komşu atlanır
            continue
        gelistirme = np.flatnonzero(veri["OLGUN"])[:-CONFIG["OOT_AY"]]
        satirlar = val_kohortlari(gelistirme, veri)
        if len(satirlar) >= CONFIG["MIN_TREND_KOHORT"] - 1:
            komsular.append({"veri": veri, "satirlar": satirlar, "gelistirme": gelistirme})
    komsular += [{"fold_ay": f} for f in (FOLD_AY - 1, FOLD_AY + 1)
                 if f in CONFIG["DUZEN_DENEME"]["FOLD_AY"]]
    return komsular


KOMSULAR = komsu_duzenler() if CONFIG["KOMSU_PAYI"] else []


def saglam_tara(gruplar):
    """tara() ve SAGLAM skor: kendi skoru ile komşu düzenlerdeki ortalama skorun KOMSU_PAYI ile tartılmışı."""
    t, p = tara(gruplar)
    komsu = [tara(gruplar, yalniz_skor=True, **k)[0]["SKOR"] for k in KOMSULAR]
    pay = CONFIG["KOMSU_PAYI"] if komsu else 0
    t["SAGLAM"] = (1 - pay) * t["SKOR"] + (pay * np.mean(komsu, axis=0) if komsu else 0)
    return t, p


GRUPLAR = aday_gruplari()
YAPI = {yapi_adi(g): g for m in GRUPLAR for g in m.girdi}  # yapı adı → girdi listesi
HAM, P_VAL = saglam_tara(GRUPLAR)  # bütün adayların ölçüleri ve validasyon tahminleri
YETERLI = HAM["AKTIF"] >= CONFIG["MIN_GIRDI"]  # katsayısı sıfırlanan girdi sayılmaz
ADAY = HAM[YETERLI].sort_values("SAGLAM", kind="stable")
SUTUN = ["YAPI", "AILE", "CEZA", "SAGLAM", "SKOR", "WMAPE", "EN_KOTU", "SINIR_ICI", "YON1", "KOR1", "ASIRI_UYUM", "PAY"]


def goster(t, s=SUTUN):
    """Aday tablosunu gösterir."""
    tablo(t[s], {k: (lambda v, n=2 if k == "CEZA" else 1: tr(v, n)) for k in s if t[k].dtype == float})


print(f"{binlik(len(HAM))} aday; {binlik(len(ADAY))} tanesinde en az {CONFIG['MIN_GIRDI']} etkin girdi var"
      f" | {len(KOMSULAR)} komşu düzen")
for ad, b in MODEL_AY.items():
    print(f"\n{ad} model: her regresyon ailesinin en iyi skorlu adayı (kurallar henüz uygulanmadı)")
    goster(ADAY[ADAY["BILGI_AY"] <= b].groupby("AILE", sort=False).head(1))


## 9 - Model seçimi

Seçim **yalnız validasyona** bakar. Kurallar sırayla uygulanır; sınırları `KURALLAR`'dadır:

1. **Girdi sayısı:** her fold'da katsayısı sıfırdan farklı en az `MIN_GIRDI` girdi.
2. **Katsayı yönü ve metrik katkısı:** öncül ve PD artınca 90_12 artar, KKB skoru artınca düşer. Başvuru metriği validasyonun iki yarısında da hatayı düşürür. *(Kapatılamaz.)*
3. **Tek girdiye bağımlı değil:** en etkili girdinin payı hiçbir fold'da `TEK_GIRDI_PAYI_MAX`'ı aşmaz.
4. **Aşırı uyum yok:** `ASIRI_UYUM_MAX`, `ARALIK_KATI_MAX`.
5. **Naif tahminden iyi:** `NAIFTEN_IYI`; hata, kötü yarı ve fold sapması üçünde de.
6. **Trend:** `YON_MIN`, `KOR_MIN`.
7. **Gerçekleşenden sapma:** `KOTU_YARI_MAX`, `SINIR_ICI_MIN`.
8. **Güncel modelden iyi:** `IYILESME_MIN`.

**Karar:** kuralları geçenlerden, sağlam skoru en iyiye `YAKINLIK` kadar yakın olanların en az girdilisi; eşitlikte skoru en iyi olan. Bütün kuralları geçen yoksa en çok kuralı geçenler arasından seçilir ve bu yazılır; ama 1–3. kurallar her durumda zorunludur.



# 9 - MODEL SEÇİMİ (yalnız validasyon)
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
        f"güncel modelden en az %{KURAL['IYILESME_MIN'] or 0:.0f} düşük hata" + kapali("IYILESME_MIN"):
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
    havuz = ADAY[ADAY["BILGI_AY"] <= b]
    gecen = kurallar(havuz, hata_siniri(VAL)).cummin(axis=1)  # bir kuralda kalan aday sonrakilere giremez
    return [(f"aday, en geç {b}. ay bilgisi", int((HAM["BILGI_AY"] <= b).sum())),
            (f"her fold'da en az {CONFIG['MIN_GIRDI']} etkin girdi", len(havuz)),
            *[(k, int(v)) for k, v in gecen.sum().items()]]


SECIM = {}  # model adı → validasyonun seçtiği aday
sinir_yazisi = "kapalı" if KURAL["IYILESME_MIN"] is None else f"%{tr(hata_siniri(VAL))}"
print(f"Validasyonda güncel modelin hatası %{tr(wmape(Y[VAL], GUNCEL[VAL]))}; adaylar için üst sınır {sinir_yazisi}")
for ad, b in MODEL_AY.items():
    havuz = ADAY[ADAY["BILGI_AY"] <= b]
    sart(len(havuz), f"{ad} model için en az {CONFIG['MIN_GIRDI']} etkin girdili aday yok;"
         " cezayı küçültün ya da havuzu genişletin.")
    SECIM[ad] = sade_sec(havuz, hata_siniri(VAL))
    sart(SECIM[ad]["GECEN"] > 0, "Zorunlu kuralları geçen aday yok; havuzu ya da dönemleri genişletin.")
    print(f"\n{ad} model")
    for kural, n in huni(ad):
        print(f"   {binlik(n):>6}  {kural}")
    if huni(ad)[-1][1] == 0:
        print(f"   UYARI: bütün kuralları geçen aday yok; seçilen aday 7 kuralın {SECIM[ad]['GECEN']} tanesini geçiyor.")
goster(pd.concat([SECIM[ad].to_frame().T.assign(MODEL=ad) for ad in MODEL_AY]).infer_objects(), ["MODEL", *SUTUN])


### 9.1 OOT kontrolü ve son karar

* Seçilen model OOT'de **bir kez** sınanır: hatası güncel modelden en az `IYILESME_MIN` düşük olmalıdır.
* Geçemezse **başka aday aranmaz**; defter modeli kullanmamanızı yazar. Böylece OOT, model seçmek için kullanılmamış olur.
* Tarafsız sınav `CANLI_BASLANGIC` ve sonrasıdır.



# 9.1 OOT KONTROLÜ VE SON KARAR
def ad_yaz(m):
    """Modelin tam adı: girdiler, aile ve ceza."""
    return f"{yapi_adi(m.girdi)} ({m.aile}" + (f", ceza {tr(m.ceza, 2)})" if m.ceza else ")")


def donuk_model(b):
    """CONFIG'de sabitlenmiş model; bu ay için kayıt yoksa None."""
    kayit = CONFIG["DONUK"].get(b)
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


## 10 - Formüller

Bugün sonucu bilinen bütün kohortlarla öğrenilmiş son hâli. Logaritmalı formülde katsayılar üstür. Alttaki tablo, katsayıların fold'dan fold'a ne kadar değiştiğini ve her girdinin tahmindeki payını gösterir.


# 10 - FORMÜLLER
def katsayilar(model, egitim):
    """Dönen: (sabit, {girdi: katsayı}, {girdi: pay %}); 90_12 yüzde, öncüller yüzde, metrikler kendi biriminde."""
    sabit, k, standart = (v[0] for v in ogren(model, girdi_hazirla(model, kohortlar), Y, egitim))
    pay = np.abs(standart) / max(np.abs(standart).sum(), 1e-12) * 100
    metrik = np.array([g in TUM_METRIKLER for g in model.girdi])
    if CONFIG["LOG_DONUSUM"]:  # çarpımlı formül: katsayılar üs olur
        return 100 * np.exp(sabit) / 100 ** k[~metrik].sum(), dict(zip(model.girdi, k)), dict(zip(model.girdi, pay))
    return sabit * 100, dict(zip(model.girdi, k * np.where(metrik, 100, 1))), dict(zip(model.girdi, pay))


def formul(model):
    """Modelin açık formülü; katsayılar sonucu belli bütün kohortlardan."""
    sabit, k, _ = katsayilar(model, OLGUN_NO)
    if CONFIG["LOG_DONUSUM"]:
        return f"90_12 = {tr(sabit, 3)}" + "".join(f" × {g}^({tr(v, 3)})" for g, v in k.items())
    return f"90_12 = {tr(sabit, 3)}" + "".join(f" {'−' if v < 0 else '+'} {tr(abs(v), 3)} × {g}" for g, v in k.items())


satirlar = []
for ad, m in MODELLER.items():
    print(f"{ad} model ({m.aile}) | {formul(m)}   (oranlar yüzde olarak)")
    for fold in [*FOLDLAR, None]:
        sabit, k, pay = katsayilar(m, OLGUN_NO if fold is None else bilinen(fold[0], model_ayi(m)))
        satirlar.append({
            "MODEL": ad, "TAHMİN EDİLEN": "bugünkü formül" if fold is None else aralik(fold), "SABİT": tr(sabit, 3),
            "KATSAYILAR": " | ".join(f"{g}: {tr(v, 3)}" for g, v in k.items()),
            "PAYLAR": " | ".join(f"{g}: %{tr(v, 0)}" for g, v in pay.items())
        })
tablo(pd.DataFrame(satirlar))



## 11 - Performans ve güncel modelle kıyas

Bütün tahminler walk-forward sınavındandır: her kohort yalnız o gün bilinenle tahmin edildi. Model validasyona bakılarak seçildiği için validasyon hatası iyimserdir; tarafsıza en yakın sayı OOT'dir.

**Güncel model:** bugün kullanılan model. **Naif:** o gün sonucu belli son 6 kohortun ortalaması.
**Ayar denerken dikkat:** OOT sonucuna bakıp ayarı ona göre değiştirmek de sızıntıdır. Ayarı validasyona göre seçin, OOT'ye en son bakın.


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


## 12 - İstatistik testleri

Validasyon + OOT kohortlarında. **Kohort sayısı az** ve validasyon seçimde kullanıldı; p değerleri iyimserdir. "Kanıt yok", iki model eşit demek değildir; veri farkı göstermeye yetmemiştir.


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



## 16 - Gelecek tahmini ve izleme

12 ayı dolmamış kohortların 12. ay tahmini; katsayılar sonucu bilinen bütün kohortlardan öğrenilir.

* **%80 hata bandı:** her kohort sırayla dışarıda bırakılır; bu hataların dağılımından iki yana eşit bir bant kurulur.
* **Aralık dışı:** eğitimde görülmemiş kadar düşük ya da yüksek girdiler. Bu aylarda tahmin yön olarak okunmalıdır.
* **Biriken 90+:** kohortun bugüne kadarki 90+ oranı. Yalnız uyarı içindir; modele, seçime ve puana girmez.

**Aylık kullanım:** `BILGI_AYI` bir ay ilerletilir, `DONDUR = True` yapılır, güncel modelin yeni tahmini 2.2'ye eklenir. Model yılda bir, ya da "bandın dışında" uyarısı iki ay üst üste sürerse yeniden seçilir. Yeni kohortların sonucu gelene kadar model, güncel modelin yanında **gölge** olarak izlenir.,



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
