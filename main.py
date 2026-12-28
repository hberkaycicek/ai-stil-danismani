## 8 - Aday taraması

Aday = girdi grubu × regresyon ailesi × ceza. Girdi grubunda `MIN_GIRDI` ile `MAX_GIRDI` arası girdi (her model için ayrı; `None` → sınırsız), bunların en az biri öncül, en çok biri başvuru metriğidir. Hepsi aynı walk-forward sınavına girer. **Tabloda OOT yoktur.**

**Sağlam skor:** adayın kendi skoru ile komşu düzenlerdeki (başlangıç ±1 ay, fold ±1 ay; `DUZEN_DENEME` içinde kalanlar) skorlarının ortalamasıdır; payını `KOMSU_PAYI` belirler. Yalnız tek bir düzende şansla iyi görünen aday geriye düşer.

**Pay:** en etkili girdinin tahmindeki payı (standart katsayıların büyüklüğünden), en yüksek olduğu fold'da. %100 ise model fiilen tek girdilidir.


# 8 - ADAY TARAMASI (OOT'ye bakılmaz)
def aday_gruplari():
    """Bütün adaylar. Birlikte çözülebilenler (aynı ay, girdi sayısı, aile ve ceza) tek Model'de toplanır."""
    en_cok = min(max(MAX_GIRDI.values()), len(ADAY_ONCUL) + 1)
    gruplar = [list(g) for n in range(1, int(en_cok) + 1) for g in combinations(ADAY_ONCUL, n)]
    gruplar += [[*g, m] for g in gruplar if len(g) < en_cok for m in ADAY_METRIK]
    ayri = {}
    for g in gruplar:
        if not any(max(GIRDI_AYI[k] for k in g) <= b and len(g) <= n for b, n in MAX_GIRDI.items()):
            continue  # hiçbir modelin kullanamayacağı grup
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


def duzen(baslangic):
    """Eğitim verilen aydan başlarsa tara() seçenekleri: kohort tablosu, validasyon ve geliştirme. OOT ayları aynı kalır."""
    veri = kohort_tablosu(baslangic)
    gelistirme = np.flatnonzero(veri["OLGUN"])[:-CONFIG["OOT_AY"]]
    return {"veri": veri, "satirlar": val_kohortlari(gelistirme, veri), "gelistirme": gelistirme}


def komsu_duzenler(ana):
    """Verilen düzenin komşuları: başlangıç ±1 ay, fold ±1 ay."""
    komsular = []
    for kay in (-1, 1):
        try:
            komsu = duzen(int((ana["veri"]["AY"].iloc[0] + kay).strftime("%Y%m")))
        except ValueError:  # veride o başlangıç yoksa o komşu atlanır
            continue
        if len(komsu["satirlar"]) >= CONFIG["MIN_TREND_KOHORT"] - 1:
            komsular.append(komsu)
    return komsular + [{**ana, "fold_ay": f} for f in (FOLD_AY - 1, FOLD_AY + 1) if f in CONFIG["DUZEN_DENEME"]["FOLD_AY"]]


ANA_DUZEN = {"veri": kohortlar, "satirlar": VAL, "gelistirme": GEL}
KOMSULAR = komsu_duzenler(ANA_DUZEN) if CONFIG["KOMSU_PAYI"] else []


def saglam_tara(gruplar, ana, komsular):
    """tara() ve SAGLAM skor: kendi skoru ile komşu düzenlerdeki ortalama skorun KOMSU_PAYI ile tartılmışı."""
    t, p = tara(gruplar, **ana)
    komsu = [tara(gruplar, yalniz_skor=True, **k)[0]["SKOR"] for k in komsular]
    pay = CONFIG["KOMSU_PAYI"] if komsu else 0
    t["SAGLAM"] = (1 - pay) * t["SKOR"] + (pay * np.mean(komsu, axis=0) if komsu else 0)
    return t, p


def uygun(t, b, etkin=True):
    """b. ay modelinin adayları: en geç b. ay bilgisi, en çok MAX_GIRDI girdi; etkin=True ise en az MIN_GIRDI etkin girdi.
    Katsayısı sıfırlanan girdi etkin sayılmaz."""
    s = (t["BILGI_AY"] <= b) & (t["GIRDI_N"] <= MAX_GIRDI[b])
    return s & (t["AKTIF"] >= MIN_GIRDI[b]) if etkin else s


GRUPLAR = aday_gruplari()
YAPI = {yapi_adi(g): g for m in GRUPLAR for g in m.girdi}  # yapı adı → girdi listesi
HAM, P_VAL = saglam_tara(GRUPLAR, ANA_DUZEN, KOMSULAR)  # bütün adayların ölçüleri ve validasyon tahminleri
ADAY = HAM[np.any([uygun(HAM, b) for b in MODEL_AY.values()], axis=0)]  # en az bir modelin girdi sınırına uyanlar
ADAY = ADAY.sort_values("SAGLAM", kind="stable")
SUTUN = ["YAPI", "AILE", "CEZA", "SAGLAM", "SKOR", "WMAPE", "EN_KOTU", "SINIR_ICI", "YON1", "KOR1", "ASIRI_UYUM", "PAY"]


def goster(t, s=SUTUN):
    """Aday tablosunu gösterir."""
    tablo(t[s], {k: (lambda v, n=2 if k == "CEZA" else 1: tr(v, n)) for k in s if t[k].dtype == float})


print(f"{binlik(len(HAM))} aday; {binlik(len(ADAY))} tanesinde en az {girdi_siniri_yaz(MIN_GIRDI)} etkin girdi var"
      f" | {len(KOMSULAR)} komşu düzen")
for ad, b in MODEL_AY.items():
    print(f"\n{ad} model: her regresyon ailesinin en iyi skorlu adayı (kurallar henüz uygulanmadı)")
    goster(ADAY[uygun(ADAY, b)].groupby("AILE", sort=False).head(1))



## 9 - Model seçimi

Seçim **yalnız validasyona** bakar. Kurallar sırayla uygulanır; sınırları `KURALLAR`'dadır:

**Ön şart – girdi sayısı:** her fold'da katsayısı sıfırdan farklı en az `MIN_GIRDI`, toplamda en çok `MAX_GIRDI` girdi. İkisi de her model için ayrı verilebilir.

1. **Katsayı yönü ve metrik katkısı:** öncül ve PD artınca 90_12 artar, KKB skoru artınca düşer. Başvuru metriği validasyonun iki yarısında da hatayı düşürür. *(Kapatılamaz.)*
2. **Tek girdiye bağımlı değil:** en etkili girdinin payı hiçbir fold'da `TEK_GIRDI_PAYI_MAX`'ı aşmaz.
3. **Aşırı uyum yok:** `ASIRI_UYUM_MAX`, `ARALIK_KATI_MAX`.
4. **Naif tahminden iyi:** `NAIFTEN_IYI`; hata, kötü yarı ve fold sapması üçünde de.
5. **Trend:** `YON_MIN`, `KOR_MIN`.
6. **Gerçekleşenden sapma:** `KOTU_YARI_MAX`, `SINIR_ICI_MIN`.
7. **Güncel modelden iyi:** `IYILESME_MIN`.

**Karar:** kuralları geçenlerden, sağlam skoru en iyiye `YAKINLIK` kadar yakın olanların en az girdilisi; eşitlikte skoru en iyi olan. Bütün kuralları geçen yoksa en çok kuralı geçenler arasından seçilir ve bu yazılır; ama ön şart ile 1. ve 2. kurallar her durumda zorunludur.



# 9 - MODEL SEÇİMİ (yalnız validasyon)
IYI_CARPAN = 1 - (KURAL["IYILESME_MIN"] or 0) / 100  # güncel modelin hatasıyla çarpılınca izin verilen en büyük hata


def hata_siniri(satirlar, y=Y, guncel=GUNCEL):
    """Verilen kohortlarda, güncel modele göre izin verilen en büyük WMAPE (kural kapalıysa sınırsız)."""
    return np.inf if KURAL["IYILESME_MIN"] is None else IYI_CARPAN * wmape(y[satirlar], guncel[satirlar])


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
        ("güncel modelden düşük hata (kapalı)" if KURAL["IYILESME_MIN"] is None
         else f"güncel modelden en az %{KURAL['IYILESME_MIN']:.0f} düşük hata"):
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
    havuz = ADAY[uygun(ADAY, b)]
    gecen = kurallar(havuz, hata_siniri(VAL)).cummin(axis=1)  # bir kuralda kalan aday sonrakilere giremez
    return [(f"aday, en geç {b}. ay bilgisi", int(uygun(HAM, b, etkin=False).sum())),
            (f"her fold'da en az {MIN_GIRDI[b]} etkin girdi", len(havuz)),
            *[(k, int(v)) for k, v in gecen.sum().items()]]


SECIM = {}  # model adı → validasyonun seçtiği aday
sinir_yazisi = "kapalı" if KURAL["IYILESME_MIN"] is None else f"%{tr(hata_siniri(VAL))}"
print(f"Validasyonda güncel modelin hatası %{tr(wmape(Y[VAL], GUNCEL[VAL]))}; adaylar için üst sınır {sinir_yazisi}")
for ad, b in MODEL_AY.items():
    havuz = ADAY[uygun(ADAY, b)]
    sart(len(havuz), f"{ad} model için en az {MIN_GIRDI[b]} etkin girdili aday yok;"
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

**Ayar denerken dikkat:** OOT sonucuna bakıp ayarı ona göre değiştirmek de sızıntıdır. Ayarı validasyona göre seçin, OOT'ye en son bakın.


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

Bugün sonucu bilinen bütün kohortlarla öğrenilmiş son hâli. `LOG_DONUSUM` açılırsa katsayılar üs olur. Alttaki tablo, katsayıların fold'dan fold'a ne kadar değiştiğini ve her girdinin tahmindeki payını gösterir.


# 10 - FORMÜLLER
def katsayilar(model, egitim):
    """Dönen: (sabit, {girdi: katsayı}, {girdi: pay %}); 90_12 yüzde, öncüller yüzde, metrikler kendi biriminde."""
    sabit, k, standart = (v[0] for v in ogren(model, girdi_hazirla(model, kohortlar), Y, egitim))
    pay = np.abs(standart) / max(np.abs(standart).sum(), 1e-12) * 100
    metrik = np.array([g in TUM_METRIKLER for g in model.girdi])
    if CONFIG["LOG_DONUSUM"]:  # çarpımlı formül: katsayılar üs olur
        return 100 * np.exp(sabit) / 100 ** k[~metrik].sum(), dict(zip(model.girdi, k)), dict(zip(model.girdi, pay))
    return sabit * 100, dict(zip(model.girdi, k * np.where(metrik, 100, 1))), dict(zip(model.girdi, pay))


def katsayi_yaz(v):
    """Katsayının yazılışı; 0,01'den küçük olanlar sıfır görünmesin diye 5 haneyle."""
    return tr(v, 3 if abs(v) >= 0.01 or v == 0 else 5)


def formul(model):
    """Modelin açık formülü; katsayılar sonucu belli bütün kohortlardan."""
    sabit, k, _ = katsayilar(model, OLGUN_NO)
    if CONFIG["LOG_DONUSUM"]:
        return f"90_12 = {tr(sabit, 3)}" + "".join(f" × {g}^({tr(v, 3)})" for g, v in k.items())
    return f"90_12 = {tr(sabit, 3)}" + "".join(f" {'−' if v < 0 else '+'} {katsayi_yaz(abs(v))} × {g}" for g, v in k.items())


satirlar = []
for ad, m in MODELLER.items():
    ondalik = "".join(f"; {g} ondalık: %2 = 0,02" for g in m.girdi if g.startswith(("PD", "MM")))
    print(f"{ad} model ({m.aile}) | {formul(m)}   (öncüller yüzde{ondalik})")
    for fold in [*FOLDLAR, None]:
        sabit, k, pay = katsayilar(m, OLGUN_NO if fold is None else bilinen(fold[0], model_ayi(m)))
        satirlar.append({
            "MODEL": ad, "TAHMİN EDİLEN": "bugünkü formül" if fold is None else aralik(fold), "SABİT": tr(sabit, 3),
            "KATSAYILAR": " | ".join(f"{g}: {katsayi_yaz(v)}" for g, v in k.items()),
            "PAYLAR": " | ".join(f"{g}: %{tr(v, 0)}" for g, v in pay.items())
        })
tablo(pd.DataFrame(satirlar))


## 11 - Performans ve güncel modelle kıyas

Bütün tahminler walk-forward sınavındandır: her kohort yalnız o gün bilinenle tahmin edildi. Model validasyona bakılarak seçildiği için validasyon hatası iyimserdir; tarafsıza en yakın sayı OOT'dir.

**Güncel model:** bugün kullanılan model. **Naif:** o gün sonucu belli son 6 kohortun ortalaması.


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


