### Slayt 1 · Özet


# Slayt 1 - Özet
def slayt_ozet():
    """Amaç, hedef, aday girdiler, veri ve altı adım."""
    fig = plt.figure(figsize=GRAFIK)
    fig.canvas.draw()  # yazı genişliklerini ölçebilmek için
    cizici = fig.canvas.get_renderer()

    # Üst satır: girdi → model → hedef
    fig.text(0, 0.945, "Proje amacı:", fontweight="bold", fontsize=13.5, va="center")
    x = 0.108
    for parca, zemin in [(f"Erken gecikme (ilk {ILK_AY}–{SON_AY} ay)", "#DCE6F5"), ("→", None),
                         ("Regresyon modeli", "#DCE6F5"), ("→", None), ("12 aylık tutarsal 90+ tahmini", RENK["YESIL"])]:
        hedef = zemin == RENK["YESIL"]
        t = fig.text(x + (0.012 if zemin else 0), 0.945, parca, va="center", fontsize=13.5 if zemin else 15,
                     bbox={"boxstyle": "round,pad=0.55", "fc": zemin, "ec": "none"} if zemin else None,
                     color="white" if hedef else RENK["GERCEK"], fontweight="bold" if hedef else "normal")
        x = t.get_window_extent(cizici).x1 / fig.bbox.width + (0.02 if zemin else 0.008)

    # Orta satır: üç bilgi kartı; her kartta (kalın yazı, düz yazı) satırları
    oncul_satirlari = [" · ".join(ADAY_ONCUL[i:i + 6]) for i in range(0, len(ADAY_ONCUL), 6)]
    metrikler = [METRIK_BILGI[k][0] for k in METRIK_KOLON if {k, f"{k}3"} & set(ADAY_METRIK)]
    metrik_yazisi = " · ".join(metrikler[:3]) + "".join(f" ·\n{m}" for m in metrikler[3:])
    aylik_var, ortalama_var = (any((g in METRIK_KOLON) == aylik for g in ADAY_METRIK) for aylik in (True, False))
    metrik_yazisi += f" ({'kendileri ve ' if aylik_var else ''}3 aylık ortalamaları)" if ortalama_var else ""
    kartlar = [
        (0, 0.27, "Hedef", [
            (HEDEF, ""), ("", "Kredi kartı kohortunun ilk 12 ayında\n90+ gün gecikmeye düşen tutar oranı."),
            ("Öncül X_Y:", "ilk Y ayda X+ gün\ngecikmeye düşen tutar oranı.")]),
        (0.285, 0.455, f"Aday girdiler ({len(ADAY_ONCUL) + len(metrikler)} değişken)", [
            (f"Gecikme öncülleri ({len(ADAY_ONCUL)}):", " ·\n".join(oncul_satirlari)),
            (f"Başvuru anı ({len(metrikler)}):", metrik_yazisi if metrikler else "havuzda yok"),
            ("Regresyon:", " · ".join(CONFIG["AILELER"]))]),
        (0.755, 0.245, "Veri", [
            ("Kohort:", f"{ay_adi(0)} – {ay_adi(TAHMIN_NO[-1])}"), ("Sonucu bilinen:", f"{len(OLGUN_NO)}"),
            ("Tahmin edilecek:", f"{len(TAHMIN_NO)}"), ("Bilgi ayı:", CONFIG["BILGI_AYI"]),
            ("Birim:", "aylık kart kohortu")]),
    ]
    for x0, en, ad, satirlar in kartlar:
        ax, sol, y = kutu(fig, [x0, 0.385, en, 0.465], RENK["KUTU"]), 0.0125 / en, 0.72
        ax.text(sol, 0.865, ad, fontsize=15, fontweight="bold")
        for koyu, duz in satirlar:
            t = ax.text(sol, y, koyu, fontweight="bold", color=RENK["GERCEK"] if duz else RENK["MAVI"])
            girinti = t.get_window_extent(cizici).width / ax.bbox.width + 0.004 / en if koyu else 0
            for i, parca in enumerate(duz.split("\n") if duz else ()):
                y -= 0.095 if i else 0
                ax.text(sol + (0 if i else girinti), y, parca, color=RENK["YAZI"])
            y -= 0.13

    # Alt satır: altı adım
    en_cok = "" if max(MAX_GIRDI.values()) == np.inf else f", en çok {girdi_siniri_yaz(MAX_GIRDI)}"
    girdi_yazisi = f"seçilen modelde en az\n{girdi_siniri_yaz(MIN_GIRDI)}{en_cok} girdi"
    if len(set(zip(MIN_GIRDI.values(), MAX_GIRDI.values()))) > 1:  # sınırlar modele göre farklı
        girdi_yazisi = "\n".join(f"{ad}: {MIN_GIRDI[b]}" + ("+" if MAX_GIRDI[b] == np.inf else f"–{MAX_GIRDI[b]}") + " girdi"
                                 for ad, b in MODEL_AY.items())
    kapali_kural = sum("(kapalı)" in ad for ad, _ in huni(ERKEN))
    adimlar = [
        ("1 · Veri", f"Başlangıç {ay_adi(0)};\nsonucu belli olmayan\nkohort eğitime girmez"),
        ("2 · Aday havuzu", f"{binlik(len(HAM))} regresyon;\n{girdi_yazisi}"),
        ("3 · Walk-forward", f"{len(VAL)} kohort validasyon:\n{len(foldlar(VAL))} fold, her birinde\nen çok {FOLD_AY} ay"),
        ("4 · Seçim", f"{KURAL_SAYISI} kural, {kapali_kural} tanesi\nkapalı" if kapali_kural
         else f"{KURAL_SAYISI} kural: trend, sapma,\naşırı uyum, güncel\nmodelden düşük hata"),
        ("5 · OOT", f"{len(OOT)} kohort; seçimde\nkullanılmadı, sonda\n"
         + ("kontrol edildi" if CONFIG["OOT_KONTROLU"] else "kontrol kapalı")),
        ("6 · Tahmin", f"{len(OLGUN_NO)} kohortla eğitim,\n{len(TAHMIN_NO)} kohort tahmin"),
    ]
    for i, (ad, aciklama) in enumerate(adimlar):
        ax = kutu(fig, [i * 0.1703, 0.03, 0.1485, 0.275], RENK["GERCEK"])
        ax.text(0.07, 0.86, ad, va="top", fontsize=13.5, fontweight="bold", color="#8DB4EC")
        ax.text(0.07, 0.60, aciklama, va="top", color="white", linespacing=1.4)
        if i:
            fig.text(i * 0.1703 - 0.011, 0.17, "→", ha="center", va="center", fontsize=13, color=RENK["YAZI"])
    return fig


KURAL_SAYISI = len(huni(ERKEN)) - 2  # huninin ilk iki satırı kural değil, havuzdur
slayt(1, slayt_ozet, "L12M90 Erken Uyarı Modeli")



### Slayt 2 · 12M90'ın geçmişi

# Slayt 2 - 12M90'ın geçmişi
def donus_aylari(y):
    """Dönüş: bir önceki belirgin değişime göre yönü değişen ay ("yatay" aylar atlanır)."""
    degisim = np.diff(y)
    belirgin = np.flatnonzero(np.abs(degisim) > CONFIG["YON_TOLERANSI"])
    yon = np.sign(degisim[belirgin])
    return belirgin[1:][yon[1:] != yon[:-1]] + 1


def slayt_tarihce():
    """Aylık 12M90 çubukları, dönüş ayları turuncu; altta başvuru adedi ve ortalama limit."""
    y, x = Y[OLGUN_NO] * 100, np.arange(len(OLGUN_NO))
    fig = plt.figure(figsize=GRAFIK)
    izgara = fig.add_gridspec(3, 1, height_ratios=[4.6, 1.2, 1.2], left=0.068, right=0.997, top=0.99, bottom=0.05,
                              hspace=0.27)
    eksen = [fig.add_subplot(g) for g in izgara]

    eksen[0].bar(x, y, width=0.78, color=[TURUNCU if i in DONUSLER else RENK["MAVI"] for i in x])
    for xi, v in zip(x, y):
        eksen[0].text(xi, v + 0.03, tr(v, 2), ha="center", va="bottom", fontsize=10.5)
    yillar = kohortlar["AY"].iloc[OLGUN_NO].dt.year.to_numpy()
    for yil in np.unique(yillar):
        ilk, son = x[yillar == yil][[0, -1]]
        eksen[0].plot([ilk - 0.4, son + 0.4], [y.max() * 1.15] * 2, color=RENK["GRI"], lw=1.2)
        eksen[0].text((ilk + son) / 2, y.max() * 1.17, f"{yil} ortalaması %{tr(y[yillar == yil].mean(), 2)}",
                      ha="center", fontweight="bold")
    eksen[0].set_ylim(0, y.max() * 1.26)

    for ax, kolon, bolen, yaz in [(eksen[1], "BASVURU_ADEDI", 1000, binlik),
                                  (eksen[2], "ORTALAMA_LIMIT", 1, lambda v: rf"\${binlik(v)}")]:
        v = kohortlar[kolon].to_numpy(float)[OLGUN_NO] / bolen
        ax.bar(x, v, width=0.78, color=SOLUK)
        for i in sorted({0, int(v.argmax()), len(v) - 1}):
            ax.text(i, v[i] + v.max() * 0.04, yaz(v[i]), ha="center", fontweight="bold", fontsize=11)
        ax.set_ylim(0, v.max() * 1.3)

    for ax, ad in zip(eksen, ["12M90\n(%)", "Başvuru\nbin / ay", "Ortalama\nlimit"]):
        ax.text(-0.012, 0.45, ad, transform=ax.transAxes, ha="right", va="center", fontweight="bold")
        ax.set(xlim=(-0.6, len(x) - 0.4), xticks=[], yticks=[])
    ay_ekseni(eksen[2], x[::3], OLGUN_NO[::3])
    return fig


DONUSLER = donus_aylari(Y[OLGUN_NO])
slayt(2, slayt_tarihce, f"12M90 sık yön değiştiriyor: {len(OLGUN_NO)} ayda {len(DONUSLER)} dönüş")


### Slayt 3 · Gecikme öncülleri

# Slayt 3 - Gecikme öncülleri
def hedef_kor(kolon):
    """Girdinin 12M90 ile korelasyonu (sonucu belli kohortlar)."""
    return np.corrcoef(kohortlar[kolon].to_numpy(float)[OLGUN_NO], Y[OLGUN_NO])[0, 1]


def egilim_paneli(ax, ad, kolon, renk, yaz, carpan=100):
    """Bir girdinin aylık eğilimi (renkli) ve 12M90 (gri, ayrı ölçek)."""
    v, son_satir = kohortlar[kolon].to_numpy(float) * carpan, len(kohortlar) - 0.5
    dolu = np.flatnonzero(np.isfinite(v) & (kohortlar["GOZLENEN_AY"].to_numpy() >= ILK_AY))
    alt, ust, son = v[dolu].min(), v[dolu].max(), dolu[-1]
    hedef = Y[OLGUN_NO]
    ax.axvspan(OLGUN_NO[-1] + 0.5, son_satir, color=RENK["TAHMIN"], lw=0)
    ax.plot(OLGUN_NO, (hedef - hedef.min()) / np.ptp(hedef) * (ust - alt) + alt, color=RENK["GRI"], lw=1.5)
    ax.plot(dolu, v[dolu], color=renk, lw=2.3)
    ax.plot(son, v[son], "o", ms=6, color=renk, clip_on=False)
    pay = ust - alt
    ax.set(xlim=(-0.5, son_satir), ylim=(alt - pay * 0.08, ust + pay * 0.1), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    for x, y, yazi, bicim in [
        (0, 1.04, ad, {"fontweight": "bold", "fontsize": 13}),
        (1, 1.04, f"kor. {tr(hedef_kor(kolon), 2, True)}", {"ha": "right", "fontsize": 11.5}),
        (0, -0.04, f"{ay_adi(0)}: {yaz(v[0])}", {"va": "top", "color": RENK["YAZI"], "fontsize": 10}),
        (1, -0.04, f"{ay_adi(son)}: {yaz(v[son])}",
         {"va": "top", "ha": "right", "color": renk, "fontweight": "bold", "fontsize": 10}),
    ]:
        ax.text(x, y, yazi, transform=ax.transAxes, **bicim)


def egilim_lejanti(fig, kodlar):
    """Lejant: girdinin girdiği modeller, 12M90 ve sonucu belli olmayan dönem."""
    cizgiler = dict.fromkeys(GIREN.get(k, GIRMEYEN) for k in sorted(kodlar, key=lambda k: k not in GIREN))
    isaret = [Line2D([], [], color=renk, lw=2.4, label=yazi) for yazi, renk in cizgiler]
    isaret += [Line2D([], [], color=RENK["GRI"], lw=1.5, label="12M90 (ayrı ölçek)"),
               Patch(color=RENK["TAHMIN"], label="Sonucu henüz belli olmayan kohortlar")]
    fig.legend(handles=isaret, loc="upper left", bbox_to_anchor=(0, 1), ncol=len(isaret), frameon=False,
               columnspacing=1.8, borderaxespad=0.2)


def slayt_onculler():
    """Her öncül için bir panel."""
    satir = -(-len(ONCUL_KODLARI) // 6)  # satır başına 6 panel
    fig, eksen = plt.subplots(satir, 6, figsize=GRAFIK, squeeze=False)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.865, bottom=0.045, hspace=0.33, wspace=0.12)
    egilim_lejanti(fig, ONCUL_KODLARI)
    for ax in eksen.flat[len(ONCUL_KODLARI):]:
        ax.axis("off")
    for ax, k in zip(eksen.flat, ONCUL_KODLARI):
        egilim_paneli(ax, k, oncul_kolon(k), GIREN.get(k, GIRMEYEN)[1], lambda v: f"%{tr(v, 2)}")
    return fig


ayni_yonde = all(hedef_kor(oncul_kolon(k)) > 0 for k in ONCUL_KODLARI)
slayt(3, slayt_onculler, "Öncüller 12M90 ile birlikte hareket ediyor" if ayni_yonde else "Öncüllerin 12M90 ile ilişkisi")

### Slayt 4 · Başvuru metrikleri

# Slayt 4 - Başvuru metrikleri
def slayt_basvuru():
    """Her başvuru metriği için bir panel."""
    fig, eksen = plt.subplots(1, len(METRIK_KOLON), figsize=GRAFIK)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.83, bottom=0.07, wspace=0.1)
    egilim_lejanti(fig, METRIK_KOLON)
    for ax, (k, kolon) in zip(eksen, METRIK_KOLON.items()):
        ad, _, carpan, yaz, _ = METRIK_BILGI[k]
        egilim_paneli(ax, ad[0].upper() + ad[1:], kolon, GIREN.get(k, GIRMEYEN)[1], yaz, carpan)
    return fig


giren_metrikler = [METRIK_BILGI[k][0] for k in METRIK_KOLON if k in GIREN]
slayt(4, slayt_basvuru, f"Başvuru metriklerinden {' ve '.join(giren_metrikler)} modele girdi" if giren_metrikler
      else "Başvuru metrikleri modele girmedi")


### Slayt 5 · Regresyon formülü


# Slayt 5 - Regresyon formülü
def girdi_yaz(g, deger):
    """Girdinin formüldeki birimiyle yazılışı: öncül yüzde ('0,44'), metrik kendi biriminde ('0,0163')."""
    return METRIK_BILGI[temel_kod(g)][4](deger) if g in TUM_METRIKLER else tr(deger * 100, 2)


def us_yaz(taban, us):
    """Kalın yazılmış taban ve üs (matplotlib yazımıyla)."""
    taban, us = (s.replace("_", r"\_").replace(",", "{,}") for s in (taban, us))
    return rf"$\mathbf{{{taban}^{{\,{us}}}}}$"


def acik_formul(model, degerler=None):
    """Formülün sağ tarafı; degerler verilirse girdi adlarının yerine sayıları yazar."""
    sabit, k, _ = katsayilar(model, OLGUN_NO)
    ad = degerler or {g: g for g in model.girdi}
    if CONFIG["LOG_DONUSUM"]:
        return tr(sabit, 3) + "".join(f" × {us_yaz(ad[g], tr(v, 3))}" for g, v in k.items())
    return tr(sabit, 3) + "".join(f" {'−' if v < 0 else '+'} {katsayi_yaz(abs(v))} × {ad[g]}" for g, v in k.items())


def girdi_etkisi(model):
    """Girdi %10 artınca tahmin yüzde kaç değişir? (öteki girdiler ortalama değerinde)"""
    ortalama = kohortlar.loc[OLGUN_NO, [kolon_adi(g) for g in model.girdi]].to_numpy(float).mean(axis=0)
    sabit, k, _ = (v[0] for v in ogren(model, girdi_hazirla(model, kohortlar), Y, OLGUN_NO))
    hesapla = lambda x: np.exp(sabit + olcek(x) @ k) if CONFIG["LOG_DONUSUM"] else sabit + x @ k
    artmis = ortalama * (1 + 0.1 * np.eye(len(model.girdi)))
    return {g: (hesapla(x) / hesapla(ortalama) - 1) * 100 for g, x in zip(model.girdi, artmis)}


def slayt_formul():
    """Üstte formülün eğitim verisine uyumu ve girdilerin etkisi; altta örnek hesap."""
    fig, gercek = plt.figure(figsize=GRAFIK), Y[OLGUN_NO] * 100
    uyum = {ad: tahmin_et(m, girdi_hazirla(m, kohortlar), Y, OLGUN_NO, OLGUN_NO)[0] * 100 for ad, m in MODELLER.items()}
    tumu = np.concatenate([gercek, *uyum.values()])
    sinir = (np.floor(tumu.min() * 10) / 10 - 0.3, np.ceil(tumu.max() * 10) / 10 + 0.1)
    for i, (ad, p) in enumerate(uyum.items()):
        ax = fig.add_axes([0.052 + 0.335 * i, 0.345, 0.27, 0.56])
        ax.plot(sinir, sinir, color=RENK["GRI"], lw=1.4, ls=KESIK)
        ax.scatter(p, gercek, s=46, color=RENK[ad], alpha=0.75, lw=0)
        ax.set(xlim=sinir, ylim=sinir)
        ax.grid(color=RENK["IZGARA"], lw=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        for e in (ax.xaxis, ax.yaxis):
            e.set_major_locator(MultipleLocator(0.4))
            e.set_major_formatter(FuncFormatter(lambda v, _: f"%{tr(v)}"))
        ax.set_xlabel("Formülün verdiği 90_12", fontsize=11.5)
        ax.set_ylabel("" if i else "Gerçekleşen 90_12", fontsize=11.5)
        kalin(ax, f"{ad} model", RENK[ad])
        ax.text(0.97, 0.05, f"korelasyon {tr(np.corrcoef(p, gercek)[0, 1], 2, True)}", transform=ax.transAxes,
                ha="right", color=RENK["YAZI"])

    ax = fig.add_axes([0.745, 0.345, 0.25, 0.56])
    etkiler = [(ad, g, v) for ad, m in MODELLER.items() for g, v in girdi_etkisi(m).items()]
    yer = [i + 0.6 * (ad == GEC) for i, (ad, _, _) in enumerate(etkiler)]  # iki model arasında küçük boşluk
    en_uzun = max(abs(v) for _, _, v in etkiler)
    for y, (ad, _, v) in zip(yer, etkiler):
        ax.barh(y, abs(v), height=0.72, color=RENK[ad])
        ax.text(abs(v) + en_uzun * 0.017, y, f"{'−' if v < 0 else '+'}%{tr(abs(v))}", va="center", fontweight="bold")
    ax.set(yticks=yer, xticks=[], xlim=(0, en_uzun * 1.25), ylim=(yer[-1] + 0.6, -0.6))
    ax.set_yticklabels([g for _, g, _ in etkiler], fontsize=12.5)
    ax.spines["bottom"].set_visible(False)
    kalin(ax, "Girdi %10 artınca tahmin", x=-0.16)

    ortak = np.flatnonzero(np.isfinite(GELECEK[GEC]))
    ornek = TAHMIN_NO[ortak[len(ortak) // 2]]  # iki modelin de tahmin ettiği ortadaki kohort
    for i, (ad, m) in enumerate(MODELLER.items()):
        k = kutu(fig, [0.504 * i, 0.02, 0.496, 0.205], RENK["KUTU"])
        deger = {g: girdi_yaz(g, kohortlar[kolon_adi(g)].iloc[ornek]) for g in m.girdi}
        girdiler = "   ".join(f"{g} = {'' if g in TUM_METRIKLER else '%'}{v}" for g, v in deger.items())
        sigdir = min(1, 3 / len(m.girdi))  # 3'ten çok girdide yazı küçülür
        k.text(0.025, 0.80, f"Örnek hesap, {ad} model ({ay_adi(ornek)} kohortu)", va="center", fontweight="bold",
               color=RENK[ad])
        k.text(0.025, 0.50, f"Girdiler:  {girdiler}", va="center", color=RENK["YAZI"], fontsize=12 * sigdir)
        k.text(0.025, 0.20, f"Tahmin:  {acik_formul(m, deger)} = %{tr(GELECEK[ad][ornek], 2)}", va="center",
               fontweight="bold", fontsize=13 * sigdir)
    return fig


slayt(5, slayt_formul, "Regresyon, erken gecikmeyi 12. aydaki 90+ oranına çeviriyor",
      "Her nokta sonucu bilinen bir kohort (eğitim verisi). Kesikli çizgi: formül = gerçekleşen."
      " Katsayılar her ay yeni sonuçlarla yenilenir.")


### Slayt 6 · Walk-forward düzeni

# Slayt 6 - Walk-forward düzeni
def slayt_walk_forward():
    """Her satır bir fold: eğitim, sonucu o gün bilinmeyen kohortlar ve tahmin edilen aylar."""
    fig, son_olgun = plt.figure(figsize=GRAFIK), len(OLGUN_NO)
    renkler = {"Eğitim": RENK["EGITIM"], "Sonucu o gün bilinmeyen": RENK["BOSLUK"], "Validasyon": TURUNCU, "OOT": MOR,
               "Tahmin": RENK["YESIL"]}
    for j, (ad, m) in enumerate(MODELLER.items()):
        ax = fig.add_axes([0.095 + 0.508 * j, 0.15, 0.392, 0.765])
        tahmin_n = int(GELECEK[ad].notna().sum())
        # satır → (adı, [(tür, kohort sayısı, yazısı)])
        satirlar = [("Bölme", [(tur, n, f"{yazi} · {n}") for tur, n, yazi in (
            ("Eğitim", VAL[0], "İlk dönem"), ("Validasyon", len(VAL), "Validasyon"), ("OOT", len(OOT), "OOT"),
            ("Tahmin", tahmin_n, "Tahmin"))])]
        for no, fold in enumerate(FOLDLAR, 1):
            bilinen_n, bolge = len(bilinen(fold[0], model_ayi(m))), "OOT" if fold[0] in OOT else "Validasyon"
            satirlar.append((f"{'OOT' if bolge == 'OOT' else f'Fold {no}'} · {ay_adi(fold[0])}", [
                ("Eğitim", bilinen_n, bilinen_n), ("Sonucu o gün bilinmeyen", fold[0] - bilinen_n, fold[0] - bilinen_n),
                (bolge, len(fold), len(fold))]))
        satirlar.append(("Üretim", [("Eğitim", son_olgun, son_olgun), ("Tahmin", tahmin_n, tahmin_n)]))
        for y, (_, parcalar) in enumerate(satirlar):
            x = 0
            for tur, n, yazi in parcalar:
                ax.barh(y, n, left=x, height=0.7, color=renkler[tur], edgecolor="white", lw=1.2)
                acik_zemin = tur in ("Eğitim", "Sonucu o gün bilinmeyen")
                ax.text(x + n / 2, y, yazi, ha="center", va="center", fontweight="bold", fontsize=11,
                        color=RENK["GERCEK"] if acik_zemin else "white")
                x += n
        ax.set(yticks=range(len(satirlar)), xlim=(0, son_olgun + len(TAHMIN_NO)))
        ax.set_yticklabels([ad_ for ad_, _ in satirlar], fontsize=11.5)
        yer = np.arange(0, son_olgun + len(TAHMIN_NO), 6)
        ay_ekseni(ax, yer, yer, fontsize=11)
        ax.invert_yaxis()
        ax.spines["bottom"].set_visible(False)
        ilk = len(bilinen(VAL[0], model_ayi(m)))
        kalin(ax, f"{ad} model", RENK[ad], fontsize=14, x=-0.24, pad=9)
        ax.text(1, 1.025, f"ilk eğitim {ilk} kohort, bilinmeyen dönem {VAL[0] - ilk} ay", transform=ax.transAxes, ha="right",
                color=RENK["YAZI"], fontsize=11.5)
    fig.legend(handles=[Patch(color=renk, label=tur) for tur, renk in renkler.items()], loc="lower left",
               bbox_to_anchor=(0.085, 0), ncol=5, frameon=False)
    return fig


slayt(6, slayt_walk_forward, "Her tahminin eğitimi, o gün gerçekten bilinen veriyle yapıldı",
      f"{len(foldlar(VAL))} fold walk-forward validasyon, ardından OOT. Çubuktaki sayı: kohort sayısı.")

### Slayt 7 · Aday taraması

# Slayt 7 - Aday taraması
def slayt_arama():
    """Her panelde grubun en iyi adayı: karar skoru ve validasyon hatası (katsayı yönü doğru adaylar)."""
    uygun, tekli = ADAY[ADAY["YON"]], HAM[(HAM["GIRDI_N"] == 1) & HAM["YON"]]
    metrik = uygun["METRIK"]
    ortalama = metrik.str.endswith("3")
    sart_disi = {"1 (şart dışı)": tekli} if min(MIN_GIRDI.values()) > 1 else {}
    paneller = {
        "Bilgi ayı": {f"{k}. ay": uygun[uygun["BILGI_AY"] == k] for k in range(ILK_AY, SON_AY + 1)},
        "Girdi sayısı": {**sart_disi, **{
            str(n): uygun[uygun["GIRDI_N"] == n] for n in sorted(uygun["GIRDI_N"].unique())}},
        "Regresyon ailesi": {a: uygun[uygun["AILE"] == a] for a in CONFIG["AILELER"]},
        "Başvuru metriği": {"Yok": uygun[metrik == ""], **{
            k.replace("LIMIT", "Limit"): uygun[metrik.isin([k, f"{k}3"])] for k in METRIK_KOLON}},
        "Metriğin hâli": {"Aylık": uygun[(metrik != "") & ~ortalama], "3 ay ort.": uygun[ortalama]},
    }
    # grup → (karar skoru, hata); adayı olmayan grup gösterilmez
    en_iyi = {ad: {g: tuple(t.sort_values("SKOR").iloc[0][["SKOR", "WMAPE"]]) for g, t in gruplar.items() if len(t)}
              for ad, gruplar in paneller.items()}
    en_iyi = {ad: gruplar for ad, gruplar in en_iyi.items() if gruplar}  # adayı olmayan panel çizilmez

    fig = plt.figure(figsize=GRAFIK)
    for x, yazi, bicim in [(0, "Gruptaki en iyi aday:", {"color": RENK["YAZI"]}),
                           (0.128, "karar skoru", {"fontweight": "bold"}),
                           (0.208, "validasyon hatası (WMAPE, %)", {"fontweight": "bold", "color": MOR}),
                           (0.408, "(düşük iyi; mavi: en iyi grup)", {"color": RENK["YAZI"]})]:
        fig.text(x, 0.97, yazi, va="center", **bicim)
    en_buyuk = max(skor for gruplar in en_iyi.values() for skor, _ in gruplar.values())
    satir_n = max(5, *map(len, en_iyi.values()))
    for (ad, gruplar), x0 in zip(en_iyi.items(), (0.045, 0.262, 0.466, 0.662, 0.872)):
        ax = fig.add_axes([x0, 0.185, 0.123, 0.67])
        en_kucuk = min((skor for g, (skor, _) in gruplar.items() if g not in sart_disi), default=None)
        for i, (g, (skor, wm)) in enumerate(gruplar.items()):
            secili = skor == en_kucuk and g not in sart_disi
            ax.barh(i, skor / en_buyuk * 11, height=0.6, color=RENK["MAVI"] if secili else SOLUK)
            ax.text(16.6, i, tr(skor), ha="right", va="center", fontweight="bold")
            ax.text(22, i, tr(wm), ha="right", va="center", color=MOR)
        ax.set(xlim=(0, 22), ylim=(satir_n - 0.5, -0.6), xticks=[], yticks=range(len(gruplar)))
        ax.set_yticklabels(list(gruplar))
        ax.spines["bottom"].set_visible(False)
        kalin(ax, ad, x=-0.36, pad=10)

    k = kutu(fig, [0, 0.02, 1, 0.095], RENK["KUTU"])
    k.text(0.013, 0.5, "Karar skoru", va="center", fontweight="bold")
    k.text(0.105, 0.5, "  +  ".join(f"%{100 * v:g} {SKOR_ADI[a]}" for a, v in CONFIG["AGIRLIK"].items() if v), va="center",
           color=RENK["YAZI"])
    return fig


SKOR_ADI = {"WMAPE": "hata", "TREND_KAYBI": "kaçırılan trend", "EN_KOTU": "kötü yarının hatası",
            "MUTLAK_SAPMA": "ortalama sapma", "OYNAKLIK_FARKI": "oynaklık farkı"}
slayt(7, slayt_arama, f"{binlik(len(HAM))} regresyon denendi; seçimi kurallar yaptı")

### Slayt 8 · Model seçimi


# Slayt 8 - Model seçimi
def girdi_aciklamasi(g):
    """Girdinin formül kutusundaki açıklaması."""
    if g in TUM_METRIKLER:
        return f"{g}: {METRIK_BILGI[temel_kod(g)][1]}" + ("" if g in METRIK_KOLON else ", 3 aylık ortalama")
    return f"{g}: ilk {oncul_ay(g)} ayda {g.split('_')[0]}+ gün gecikmeye düşen tutarın oranı"


def birim_notu(model):
    """Formüldeki birimler."""
    metrik = [temel_kod(g) for g in model.girdi if g in TUM_METRIKLER]
    if not metrik:
        return "öncüller yüzde"
    return f"öncüller yüzde, {metrik[0]} {'ondalık' if metrik[0] in ('PD', 'MM') else 'kendi biriminde'}"


def slayt_huni():
    """Kuralları sırayla geçen aday sayısı ve seçilen modelin formülü."""
    fig = plt.figure(figsize=GRAFIK)
    for j, (ad, m) in enumerate(MODELLER.items()):
        ax = fig.add_axes([0.508 * j, 0.255, 0.492, 0.70])
        tur = "sabitlenmiş" if CONFIG["DONDUR"] else "seçilen"
        kapali_n = sum("(kapalı)" in kural for kural, _ in huni(ad))
        oot_acik = CONFIG["OOT_KONTROLU"] and KURAL["IYILESME_MIN"] is not None
        oot = "kapalı" if not oot_acik else "geçti" if OOT_GECTI[ad] else "KALDI"
        adimlar = [*huni(ad),
                   (f"{KURAL_SAYISI - kapali_n} kuraldan {SECIM[ad]['GECEN'] - kapali_n} tanesini geçenlerden seçilen:"
                    f" {SECIM[ad]['YAPI']}", 1),
                   (f"{tur} model: {yapi_adi(m.girdi)} ({m.aile}) · OOT kontrolü: {oot}", 1)]
        for i, (yazi, n) in enumerate(adimlar):
            en, son = 38 - 3 * i, i == len(adimlar) - 1
            ax.barh(i, en, height=0.8, color=RENK["GERCEK"] if son else RENK[ad] if n else SOLUK)
            ax.text(1.5, i, binlik(n), color="white", fontsize=14.5, fontweight="bold", va="center")
            ax.text(en + 1.4, i, yazi.replace("başvuru metriği", "metrik"), va="center", fontsize=11.7,
                    color=RENK["GERCEK"] if son else RENK["YAZI"], fontweight="bold" if son else "normal")
        ax.set(xlim=(0, 100), ylim=(len(adimlar) - 0.5, -0.5))
        ax.axis("off")
        kalin(ax, f"{ad} model", RENK[ad], fontsize=14, pad=4)

        k, sigdir = kutu(fig, [0.508 * j, 0.015, 0.492, 0.215], RENK["KUTU"]), min(1, 3 / len(m.girdi))
        k.text(0.02, 0.87, f"{ad} modelin formülü ({birim_notu(m)})", va="center", fontweight="bold", color=RENK[ad])
        k.text(0.02, 0.625, f"90_12 = {acik_formul(m)}", va="center", fontweight="bold", fontsize=15 * sigdir)
        k.text(0.02, 0.45, "\n".join(map(girdi_aciklamasi, m.girdi)), va="top", fontsize=10.5 * sigdir, color=RENK["YAZI"],
               linespacing=1.35)
    return fig


bos_kalan = [ad for ad in MODELLER if huni(ad)[-1][1] == 0]  # bütün kuralları geçen aday çıkmayan modeller
bos_yazisi = f" {' ve '.join(bos_kalan)} modelde bütün kuralları geçen aday çıkmadı; en çok kuralı geçen aday seçildi."
slayt(8, slayt_huni, f"{binlik(len(HAM))} adaydan iki sade modele",
      "Kurallar validasyonda sırayla uygulandı." + (bos_yazisi if bos_kalan else ""))


### Slayt 9 · Hata: güncel modelle kıyas


# Slayt 9 - Hata: güncel modelle kıyas
def slayt_hata():
    """Sol: validasyon ve OOT hatası. Sağ: kohort başına yüzde fark; gölgeli bant kabul sınırı."""
    fig = plt.figure(figsize=GRAFIK)
    sol, sag = fig.add_axes([0.005, 0.06, 0.31, 0.79]), fig.add_axes([0.385, 0.06, 0.61, 0.79])
    seriler = [("Güncel model", GUNCEL, RENK["GUNCEL"]), *[(f"{ad} model", p, RENK[ad]) for ad, p in WF.items()]]
    sinir = CONFIG["KABUL_SINIRI"]
    farklar = {ad: (p[VO] / Y[VO] - 1) * 100 for ad, p, _ in seriler}
    alt = min(-20, min(f.min() for f in farklar.values()) - 3)
    ust = max(34, max(f.max() for f in farklar.values()) + 3)

    for i, (ad, p, renk) in enumerate(seriler):
        for j, satirlar in enumerate((VAL, OOT)):
            x, v = j + (i - 1) * 0.29, wmape(Y[satirlar], p[satirlar])
            sol.bar(x, v, width=0.27, color=renk, label=None if j else ad)
            sol.text(x, v + 0.3, tr(v), ha="center", fontweight="bold", fontsize=13)
        sag.plot(VO, farklar[ad], color=renk, lw=2.3, marker="o", ms=4.5, ls="-" if i else KESIK, zorder=3)
    sol.set(xticks=[0, 1], yticks=[])
    sol.set_xticklabels(["Validasyon", "OOT"], fontsize=12.5)
    kalin(sol, "Hata, WMAPE (%)", pad=10)

    sag.axhspan(-sinir, sinir, color=RENK["SERIT"], lw=0)
    sag.axhline(0, color=RENK["GRI"], lw=1)
    sag.axvline(OOT[0] - 0.5, color=TURUNCU, lw=1.2, ls=":")
    sag.text(OOT[0] - 0.4, ust - 1, "OOT", color=TURUNCU, fontweight="bold", va="top")
    sag.set_ylim(alt, ust)
    ay_ekseni(sag, VO[::2], VO[::2], fontsize=11)
    sag.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{'+' if v > 0 else '−'}%{abs(v):.0f}" if v else "0"))
    kalin(sag, f"Kohort başına fark: sıfırın üstü yüksek tahmin (gölgeli: ±%{sinir:.0f})", pad=10)
    fig.legend(loc="upper left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, borderaxespad=0.2)
    return fig


yuksek = {ad: int((p[VO] > Y[VO]).sum()) for ad, p in {**WF, "Güncel model": GUNCEL}.items()}  # yüksek tahmin sayısı
oot_hatalari = [hata_yaz(p, OOT) for p in WF.values()]
hepsi_iyi = all(wmape(Y[OOT], p[OOT]) < wmape(Y[OOT], GUNCEL[OOT]) for p in WF.values())
zayif = "Zayıf yan: " if max(yuksek[ad] for ad in WF) >= 0.75 * len(VO) else ""
slayt(9, slayt_hata,
      f"Hata güncel modelden düşük: OOT'de {hata_yaz(GUNCEL, OOT)} yerine {' ve '.join(oot_hatalari)}" if hepsi_iyi
      else f"OOT hatası: güncel model {hata_yaz(GUNCEL, OOT)}, " + ", ".join(f"{ad} {h}" for ad, h in zip(WF, oot_hatalari)),
      f"Aynı {len(VO)} kohortta kıyaslandı. {zayif}" + ", ".join(f"{ad} model {yuksek[ad]}" for ad in WF)
      + f" kohortta yüksek tahmin etti (güncel model {yuksek['Güncel model']}).")


### Slayt 10 · Trend: aylık değişim

# Slayt 10 - Trend: aylık değişim
def trend_yazisi(p):
    """Grafikteki aylardan kaçında yön doğru, dönüşlerin kaçı bilindi?"""
    dogru = np.sign(np.diff(Y[VO])) == np.sign(np.diff(p[VO]))
    bilinen_donus, donus = donus_noktasi(p, VO)
    return f"{len(dogru)} aydan {dogru.sum()} tanesinde yön doğru, {donus} dönüşten {bilinen_donus} tanesi bilindi"


def slayt_trend():
    """Bir önceki aya göre değişim. Koyu çubuk: gerçekleşen; renkli çubuk: model."""
    fig, eksen = plt.subplots(1, 2, figsize=GRAFIK, sharey=True)
    fig.subplots_adjust(left=0.04, right=0.982, top=0.93, bottom=0.06, wspace=0.07)
    x = np.arange(len(VO) - 1)
    for ax, (ad, p) in zip(eksen, WF.items()):
        ax.axvspan(len(VAL) - 1.5, len(x) - 0.5, color=RENK["OOT"], lw=0, alpha=0.55)
        ax.bar(x - 0.2, np.diff(Y[VO]) * 100, width=0.38, color=RENK["GERCEK"], label="Gerçekleşen")
        ax.bar(x + 0.2, np.diff(p[VO]) * 100, width=0.38, color=RENK[ad], label=f"{ad} model")
        ax.axhline(0, color=RENK["GRI"], lw=1)
        ax.set_xlim(-0.6, len(x) - 0.5)
        ay_ekseni(ax, x[::3], VO[1:][::3])
        kalin(ax, f"{ad} model: {trend_yazisi(p)}", RENK[ad], fontsize=12.5)
        ax.text(len(VAL) - 1.35, 0.985, "OOT", transform=ax.get_xaxis_transform(), va="top", color=TURUNCU,
                fontweight="bold")
        ax.legend(frameon=False, loc="lower right", ncol=2)
    alt, ust = eksen[0].get_ylim()
    eksen[0].set_ylim(alt * 1.12, ust * 1.05)
    eksen[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1, True) if abs(v) > 1e-9 else "0"))
    return fig


slayt(10, slayt_trend, "Trend değişimi: bir önceki aya göre değişim (puan)",
      f"Yön doğru: iki çubuk aynı tarafta. Dönüş: oranın yön değiştirdiği ay. Güncel model: {trend_yazisi(GUNCEL)}.")


### Slayt 11 · Tahminler


# Slayt 11 - Tahminler
def tahmin_grafigi(ax, ad, alt, ust):
    """Gerçekleşen, model, %80 hata bandı ve güncel model."""
    p, gelecek, renk, bas = WF[ad], GELECEK[ad].dropna(), RENK[ad], VAL[0]
    gercek = OLGUN_NO[OLGUN_NO >= bas]
    guncel = np.flatnonzero(np.isfinite(GUNCEL) & (np.arange(len(GUNCEL)) >= bas))
    ax.axvspan(OOT[0] - 0.5, OOT[-1] + 0.5, color=RENK["OOT"], lw=0)
    ax.axvspan(OOT[-1] + 0.5, len(kohortlar) - 0.5, color=RENK["TAHMIN"], lw=0)
    ax.plot(gercek, Y[gercek] * 100, color=RENK["GERCEK"], lw=2.6, marker="o", ms=4.5, label="Gerçekleşen", zorder=2.2)
    ax.plot(VO, p[VO] * 100, color=renk, lw=2.3, marker="o", ms=3.8, label="Model", zorder=2.3)
    ax.fill_between(gelecek.index, gelecek * BANT[ad][0], gelecek * BANT[ad][1], color=renk, alpha=0.15, lw=0,
                    label="%80 hata bandı")
    ax.plot(guncel, GUNCEL[guncel] * 100, color=RENK["GUNCEL"], lw=1.9, ls=KESIK, label="Güncel model", zorder=2.1)
    ax.plot(np.r_[VO[-1], gelecek.index], np.r_[p[VO[-1]] * 100, gelecek], color=renk, lw=2.3, marker="o", ms=4.8,
            mfc="white", mew=1.8, zorder=2.4)
    # İlk tahmin, ilk aylardaki en düşük tahmin ve son tahmin grafiğe yazılır
    ilk_iki, son = {0, int(gelecek.to_numpy()[:5].argmin())}, len(gelecek) - 1
    for i in ilk_iki | {son}:
        kayma = (0, -18) if i in ilk_iki else (0, 9) if ad == ERKEN else (-23, -3)
        ax.annotate(tr(gelecek.iloc[i], 2), (gelecek.index[i], gelecek.iloc[i]), textcoords="offset points", xytext=kayma,
                    ha="center", color=renk, fontweight="bold", fontsize=11,
                    path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
    ax.set(xlim=(bas - 0.5, TAHMIN_NO[-1] + 0.6), ylim=(alt, ust))
    ax.tick_params(axis="x", pad=8)
    yer = np.arange(bas, TAHMIN_NO[-1], 4)  # en sağdaki aya yazı konmaz, kenarda kesilir
    ay_ekseni(ax, yer, yer, fontsize=11)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"%{tr(v)}"))
    ax.grid(axis="y", color=RENK["IZGARA"], lw=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    ax.text(OOT[0] - 0.35, ust - 0.03, "OOT", va="top", fontweight="bold", color=TURUNCU)
    ax.text(OOT[-1] + 0.65, ust - 0.03, "Tahmin", va="top", fontweight="bold", color=RENK["YESIL"])
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 0.985), ncol=4, frameon=False, fontsize=10.5, columnspacing=1.1,
              handlelength=1.6, borderaxespad=0.1)
    ax.text(0, 1.035, f"{ad} model", transform=ax.transAxes, fontweight="bold", fontsize=13.5, color=renk)


def tahmin_tablosu(ax):
    """Her kohortun tahmini, hata bandı ve güncel modelin tahmini."""
    yaz = lambda v: tr(v, 2) if np.isfinite(v) else "–"
    bant = lambda ad, v: f"{yaz(v * BANT[ad][0])} – {yaz(v * BANT[ad][1])}" if np.isfinite(v * BANT[ad][0]) else "–"
    satirlar = [("Tahmin (%)", map(ay_adi, TAHMIN_NO), "baslik", None)]  # (adı, değerler, türü, rengi)
    for ad in MODELLER:
        satirlar += [(f"{ad} model", map(yaz, GELECEK[ad]), "model", RENK[ad]),
                     ("%80 hata bandı", [bant(ad, v) for v in GELECEK[ad]], "bant", RENK[ad])]
    satirlar.append(("Güncel model", map(yaz, GUNCEL[TAHMIN_NO] * 100), "guncel", RENK["GUNCEL"]))
    ilk = 0.15  # ilk kolonun genişliği
    en = (1 - ilk) / len(TAHMIN_NO)
    for y, (ad, degerler, tur, renk) in enumerate(satirlar):
        if tur in ("model", "bant"):
            ax.axhspan(y - 0.5, y + 0.5, color=renk, alpha=0.09, lw=0)
        if tur != "model":
            ax.axhline(y + 0.5, color=RENK["GRI"] if tur == "baslik" else RENK["IZGARA"], lw=1)
        bicim = {"va": "center", "fontsize": 10.5 if tur == "bant" else 12,
                 "fontweight": "bold" if tur in ("baslik", "model") else "normal",
                 "color": renk if tur in ("model", "guncel") else RENK["YAZI"]}
        ax.text(0.008, y, ad, **bicim)
        for i, deger in enumerate(degerler):
            ax.text(ilk + (i + 0.5) * en, y, deger, ha="center", **bicim)
    ax.set(xlim=(0, 1), ylim=(len(satirlar) - 0.5, -0.5))
    ax.axis("off")


def slayt_tahminler():
    """Üstte iki modelin grafiği, altta tahmin tablosu."""
    fig, bas = plt.figure(figsize=GRAFIK), VAL[0]
    bantlar = np.concatenate([GELECEK[ad].to_numpy() * k for ad in MODELLER for k in (*BANT[ad], 1)])
    tumu = np.concatenate([Y[bas:] * 100, GUNCEL[bas:] * 100, bantlar, *[p[VO] * 100 for p in WF.values()]])
    alt, ust = np.floor(np.nanmin(tumu) * 2) / 2, np.nanmax(tumu) + 0.15
    for j, ad in enumerate(MODELLER):
        tahmin_grafigi(fig.add_axes([0.035 + 0.503 * j, 0.37, 0.455, 0.55]), ad, alt, ust)
    tahmin_tablosu(fig.add_axes([0.005, 0.005, 0.99, 0.29]))
    return fig


def tahmin_dipnotu():
    """Biriken 90+ tahmini geçtiyse ve öncüller eğitimde görülenden yüksekse uyarır."""
    gecen = {}  # tahmini aşılan model(ler) → aylar
    for j, i in enumerate(TAHMIN_NO):
        asilan = [ad for ad in MODELLER if BIRIKEN[i] > GELECEK[ad].iloc[j]]
        if asilan:
            kim = "iki tahminin de" if len(asilan) == 2 else f"{asilan[0]} tahminin"
            gecen.setdefault(kim, []).append(f"{ay_adi(i)} (%{tr(BIRIKEN[i], 2)})")
    onculler = {kolon_adi(g) for m in MODELLER.values() for g in m.girdi if g not in TUM_METRIKLER}
    yuksek_no = [i for i in TAHMIN_NO if any(kohortlar[k].iloc[i] > kohortlar[k].iloc[OLGUN_NO].max() for k in onculler)]
    sona_kadar = len(yuksek_no) > 1 and yuksek_no == list(TAHMIN_NO[-len(yuksek_no):])
    aylar = f"{ay_adi(yuksek_no[0])} ve sonrası" if sona_kadar else ", ".join(map(ay_adi, yuksek_no))
    notlar = []
    if gecen:
        notlar.append("Biriken 90+ şimdiden " + "; ".join(f"{k} üstünde: {', '.join(v)}" for k, v in gecen.items()) + ".")
    if yuksek_no:
        notlar.append(f"Öncüller eğitimdekinden yüksek: {aylar}.")
    return " ".join(notlar)


slayt(11, slayt_tahminler, "Tahminler", "Hata (WMAPE), validasyon / OOT: " + "  ·  ".join(
    f"{ad} {hata_yaz(p, VAL)} / {hata_yaz(p, OOT)}" for ad, p in {**WF, "güncel model": GUNCEL}.items()), tahmin_dipnotu())


### Sunumu PDF olarak kaydet

11 slayt, `SUNUM_PDF` ayarındaki dosyaya sırasıyla yazılır. Aynı adlı dosya varsa üzerine yazılır.


# 18.1 SUNUMU PDF OLARAK KAYDET
def sunumu_kaydet(dosya):
    """Bütün slaytları sırasıyla tek PDF dosyasına yazar."""
    with plt.rc_context({**STIL, "pdf.fonttype": 42}), PdfPages(dosya) as pdf:
        for no in sorted(SLAYTLAR):
            sayfa = sayfa_ciz(no)
            pdf.savefig(sayfa, dpi=200, facecolor="white")
            plt.close(sayfa)


sart(len(SLAYTLAR) == SLAYT_SAYISI, f"{SLAYT_SAYISI} slayttan {len(SLAYTLAR)} tanesi çizildi; defteri baştan çalıştırın.")
if CONFIG["SUNUM_PDF"]:
    try:
        sunumu_kaydet(CONFIG["SUNUM_PDF"])
        print(f"{len(SLAYTLAR)} slayt kaydedildi: {CONFIG['SUNUM_PDF']}")
    except OSError as hata:  # dosya açık ya da klasöre yazma izni yok
        print(f"PDF kaydedilemedi ({hata}). Dosya açıksa kapatın ya da SUNUM_PDF'te başka bir ad verin.")
else:
    print("PDF kapalı (SUNUM_PDF = None).")
