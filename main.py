## 13 - Veri sızıntısı ve aşırı uyum testleri

* **Geleceği bozma:** her tahminde o gün bilinmeyen her değer rastgele sayıyla değiştirilir. Tahmin değişirse sızıntı vardır. Testin çalıştığını görmek için bilerek sızıntılı bir eğitim de denenir.
* **OOT'yi bozma:** OOT'nin bütün değerleri bozulup arama baştan yapılır; aday skorları ve kurallar değişmemelidir.
* **Hedef karıştırma:** hedefler kohortlar arasında karıştırılınca başarı kaybolmalıdır.
* **Sahte girdi:** girdiler zamanda kaydırılıp aramanın tamamı yeniden yapılır. Sahte veri de aynı skora ulaşıyorsa başarı yalnız çok aday denemekten geliyordur.


# 13 - SIZINTI VE AŞIRI UYUM TESTLERİ
def en_buyuk_fark(p, q):
    """İki tahmin arasındaki en büyük fark. Biri boşken öteki doluysa sonsuz döner; boş değer sızıntıyı gizleyemez."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    dolu = ~np.isnan(p) & ~np.isnan(q)
    if (np.isnan(p) != np.isnan(q)).any() or not dolu.any():
        return np.inf
    return float(np.abs(p - q)[dolu].max())


def gelecek_boz(tahmin_gunu, rng):
    """Tahmin gününde bilinmeyen her değeri (hedef, öncül, metrik) rastgele sayıyla değiştirir."""
    veri = kohortlar.copy()
    gec = (veri["HEDEF_ERISIM"] >= tahmin_gunu).to_numpy()
    veri.loc[gec, HEDEF] = rng.uniform(0.001, 0.2, gec.sum())
    for k in ONCUL_KODLARI:
        gec = (veri["AY"] + oncul_ay(k) >= tahmin_gunu).to_numpy()
        veri.loc[gec, kolon_adi(k)] = rng.uniform(0.001, 0.2, gec.sum())
    gec = (veri["AY"] >= tahmin_gunu).to_numpy()  # başvuru metrikleri: henüz açılmamış kohortlar
    for k in METRIK_KOLONLARI:
        veri.loc[gec, k] *= rng.uniform(0.5, 2, gec.sum())
    return veri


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
for k in [HEDEF, *ONCUL_KOLONLARI, *METRIK_KOLONLARI]:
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
    """Her adayın, validasyon fold'larında ve bütün geliştirme döneminde katsayısı sıfır olmayan en az girdi sayısı."""
    veri = kohortlar if veri is None else veri
    if L1_PAYI[m.aile] == 0:  # yalnız Lasso ve ElasticNet katsayı sıfırlar
        return np.full(len(m.girdi), len(m.girdi[0]))
    X, y = girdi_hazirla(m, veri), veri[HEDEF].to_numpy(float)
    egitimler = [*(bilinen(f[0], model_ayi(m), veri) for f in foldlar(VAL)), GEL]
    return np.min([(np.abs(ogren(m, X, y, e)[2]) > 1e-9).sum(axis=1) for e in egitimler], axis=0)


def en_iyi_skor(veri=None):
    """Aramanın tamamını yapar; her model için ulaşılan en iyi skor."""
    t = tara(GRUPLAR, veri, yalniz_skor=True)[0]
    t["AKTIF"] = np.concatenate([aktif_sayisi(m, veri) for m in GRUPLAR])
    return {ad: t.loc[uygun(t, b), "SKOR"].min() for ad, b in MODEL_AY.items()}


def sahte_girdi(rng):
    """Bütün girdiler aynı miktarda zamanda kaydırılır (hedefle bağları kopar), öncüllere %3 rastgele oynama eklenir."""
    veri = kohortlar.copy()
    kay = int(rng.integers(5, len(OLGUN_NO) - 5))
    for k in [*ONCUL_KOLONLARI, *METRIK_KOLONLARI]:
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



### 13.1 Sürecin yeniden oynatılması

Her fold'da **model seçimi de** yalnız o gün bilinenle yapılsaydı ne olurdu? O gün walk-forward sınava yetecek kohort olmadığından, seçim blok çapraz doğrulamayla yapılır.

# 13.1 SÜRECİN YENİDEN OYNATILMASI: seçim ve katsayılar yalnız o gün bilinenle
def o_gun_sec(e, b, veri):
    """Bölüm 9'un seçimi, yalnız verilen kohortlarla (komşu düzen ve güncel model kıyası olmadan)."""
    gruplar = [m for m in GRUPLAR if model_ayi(m) <= b and len(m.girdi[0]) <= MAX_GIRDI[b]]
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
    girdiler = [*[oncul_kolon(k) for k in ONCUL_KODLARI if oncul_ay(k) <= b], *METRIK_KOLONLARI]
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


## 14 - Duyarlılık ve seçimin kararlılığı

* **Tek tek:** seçilen model sabit, her satırda bir ayar değişir.
* **Bütün düzenler:** seçilen model `DUZEN_DENEME`'deki başlangıç × fold × OOT uzunluğu birleşimlerinin hepsinde yeniden sınanır. Seçim bittikten sonra yapılır, seçime girmez. Düzenler aynı son kohortları paylaşır, bağımsız sınav sayılmaz.
* **Kararlılık:** skor ağırlıkları ve kohortlar oynatılınca aynı yapı mı seçiliyor?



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


satirlar = []
for ad, m in MODELLER.items():
    satirlar.append(dene(ad, "seçilen model", m))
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
        "blok CV'de 3 ay ambargo": artis(blok_cv(model, GEL, ambargo=3), q0, GEL)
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



## 15 - Puan kartı (100 üzerinden)

Ağırlıklar ve sınırlar Bölüm 2.3'tedir. **Ön koşullardan** biri bile sağlanmazsa model geçemez. Puan geçmiş sınavların karnesidir, canlıya alma onayı değildir.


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
    katsayi = ogren(m, girdi_hazirla(m, kohortlar), Y, OLGUN_NO)[1][0]
    return {
        "Geleceği bozma farkı 0": SIZINTI[ad] == 0 and SIZINTI_SECIM[ad] == 0,
        "Test bilerek konan sızıntıyı yakalıyor": min(KONTROL, KONTROL_SECIM) > 0,
        "OOT bozulunca seçim değişmiyor": OOT_FARK == 0,
        "90+ girdi yok": not any("_90_" in kolon_adi(g) for g in m.girdi),
        f"En az {girdi_siniri_yaz(MIN_GIRDI)} etkin girdi": (np.abs(katsayi) > 1e-9).sum() >= MIN_GIRDI[MODEL_AY[ad]],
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



## 16 - Gelecek tahmini ve izleme

12 ayı dolmamış kohortların 12. ay tahmini; katsayılar sonucu bilinen bütün kohortlardan öğrenilir.

* **%80 hata bandı:** her kohort sırayla dışarıda bırakılır; bu hataların dağılımından iki yana eşit bir bant kurulur.
* **Aralık dışı:** eğitimde görülmemiş kadar düşük ya da yüksek girdiler. Bu aylarda tahmin yön olarak okunmalıdır.
* **Biriken 90+:** kohortun bugüne kadarki 90+ oranı. Yalnız uyarı içindir; modele, seçime ve puana girmez.

**Aylık kullanım:** `BILGI_AYI` bir ay ilerletilir, `DONDUR = True` yapılır, güncel modelin yeni tahmini 2.2'ye eklenir. Model yılda bir, ya da "bandın dışında" uyarısı iki ay üst üste sürerse yeniden seçilir. Yeni kohortların sonucu gelene kadar model, güncel modelin yanında **gölge** olarak izlenir.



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



## 17 - Özet ve yorum

Bu bölümü kod yazar; ayar ya da veri değişince kendiliğinden yenilenir.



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



### 17.1 Mail özeti

Direktöre gönderilen maildeki tablo ve cümleler; bütün sayılar bu çalıştırmadan gelir. Başlangıç kıyasında seçim baştan yapılır: aynı adaylar, kurallar ve OOT ayları, yalnız eğitim `KIYAS_BASLANGIC` ayından başlar.



# 17.1 MAİL ÖZETİ
def degisken_yaz(m):
    """Modelin değişkenleri, maildeki yazılışıyla: '30_2, kalibre PD (3 aylık ort.)'."""
    metrik_adi = {"KKB": "KKB skoru", "MM": "MM skoru", "PD": "kalibre PD", "LIMIT": "ortalama limit"}
    adlar = {**metrik_adi, **{f"{k}3": f"{v} (3 aylık ort.)" for k, v in metrik_adi.items()}}
    return ", ".join(adlar.get(g, g) for g in m.girdi)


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



## 18 - Sunum slaytları

Sunumun 11 sayfası sırasıyla aşağıdadır. Sayılar, başlıklar ve grafikler yukarıdaki hücrelerden gelir; ayar ya da veri değişince slaytlar da kendiliğinden yenilenir. İlk hücre ortak görünümü kurar, sonraki her hücre bir slayt çizer; son hücre hepsini tek PDF dosyasına kaydeder (`SUNUM_PDF`).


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
    """3 aylık ortalamanın asıl metriği: 'PD3' → 'PD'; öteki girdiler aynı kalır."""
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
GIRMEYEN = ("Modele girmeyen", MOR)
