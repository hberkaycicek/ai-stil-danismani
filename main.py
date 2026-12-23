
## 19. Sunum Görselleri

fig, ax = plt.subplots(figsize=(16, 6.5))
gel_x = xk(TAHMIN["KOHORT"])
ax.axvspan(*xk([OOT_K[0], 202512]), color=ARKA["OOT"])
ax.axvspan(xk([202512])[0], gel_x[-1], color=ARKA["TAHMIN"])
ax.plot(xk(OLGUN["DONEM_1"]), OLGUN[HEDEF] * 100, color=RENK["GERCEK"], lw=2.6, marker="o", ms=4, label="Gerçekleşen 90_12")
for rol, p in WF.items():
    ax.plot(xk(p.index), p * 100, color=MRENK[rol], lw=1.6, label=f"v16 {rol}")
    ax.plot(gel_x, TAHMIN[rol], color=MRENK[rol], lw=1.8, ls="--", marker="o", ms=4)
ax.plot(gel_x, TAHMIN["2. ay ön bakış"], ls="", marker="o", ms=7, mfc="white", color=MRENK["Erken"], label="2. ay ön bakış (resmî model değil)")
ax.set_ylim(0, None)
for ad, k in [("OOT", OOT_K[0]), ("Tahmin", 202512)]:
    ax.text(xk([k])[0], ax.get_ylim()[1] * 0.98, f" {ad}", va="top", fontweight="bold")
ax.yaxis.set_major_formatter(PCT_AX)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.set_title("L12M90 v16: gerçekleşen, walk-forward ve gelecek tahminleri", loc="left", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper left", frameon=False)
plt.tight_layout()
plt.show()

print("Öncül eğilimi (%)")
son = d[d["DONEM_1"].between(202510, 202609)].set_index("DONEM_1")[[oncul_kolon(k) for k in ("20_2", "30_2", "20_3", "45_3", "30_4", "60_6")]] * 100
son.columns = ["20_2", "30_2", "20_3", "45_3", "30_4", "60_6"]
son["ΔFaiz (4. ay)"] = faiz_degisimi(d.set_index("DONEM_1").loc[son.index, "AY"], 4)
display(son.style.format("{:.2f}", decimal=",", na_rep="-"))


## 20. v22 Sunumundaki Grafikler

Bu bölüm, **L12M90 Erken Uyarı Modeli v22** sunumundaki grafikleri çizer. Yukarıdaki hücreleri değiştirmez; önce defterin tamamı çalışmış olmalı.

* **Sayılar** yukarıdaki hücrelerden gelir (`d`, `ADAY`, `WF`, `TAHMIN`, `MODELLER`).
* **Dışarıdan eklenen iki veri** ilk hücrede yazılıdır: faiz dışındaki makro seriler ve bugün kullanılan güncel modelin değerleri. İkisi de modele girmez.
* 1. slayt yazı, 9. slayt tablo olduğu için burada yok (9. slaydın sayıları Bölüm 12, 13 ve 15'te).


# Ortak ayarlar, dış veriler ve yardımcılar
from matplotlib import font_manager
from matplotlib.lines import Line2D

MAVI, TURUNCU, YESIL, MOR, LACIVERT, GRI, KIRMIZI = "#2F6DB5", "#B4581A", "#22805F", "#6E4BA8", "#14213D", "#A3ACBA", "#C8102E"
YAZI, IZGARA, SOFT_TURUNCU, SOLUK = "#4A5568", "#C6CCD7", "#F6E3D3", "#AEB8C8"
_yazi_tipleri = {f.name for f in font_manager.fontManager.ttflist}
V22_STIL = {
    "font.family": next((f for f in ("Inter", "Arial") if f in _yazi_tipleri), "DejaVu Sans"), "font.size": 12,
    "text.color": LACIVERT, "axes.labelcolor": YAZI, "xtick.color": YAZI, "ytick.color": YAZI,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": IZGARA,
    "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white", "axes.facecolor": "none",
}


def slayt_stili(ciz):
    """Slayt stilini yalnız o grafiğe uygular; yukarıdaki grafiklerin ayarları değişmez."""
    def sarili():
        with plt.rc_context(V22_STIL):
            ciz()
            plt.show()
    return sarili


def tr(v, basamak=2, isaret=False):
    return (f"{v:+.{basamak}f}" if isaret else f"{v:.{basamak}f}").replace("-", "−").replace(".", ",")


binlik = lambda v: f"{v:,.0f}".replace(",", ".")
baslik = lambda fig, yazi, y=0.99: fig.text(0.01, y, yazi, fontsize=20, fontweight="bold", va="top")


def aylik_seri(yillar):
    degerler = [v for yil in yillar.values() for v in yil]
    return pd.Series(degerler, pd.period_range(f"{min(yillar)}-01", periods=len(degerler), freq="M"), dtype=float)


# Makro seriler. Politika faizi yukarıda (FAIZ). Bunlar denendi, modele girmedi.
KART_FAIZI = aylik_seri({      # TCMB, aylık azami akdi kart faizi (%); Kasım 2024'ten sonra orta kademe
    2020: [1.4, 1.4, 1.4, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25, 1.46, 1.59],
    2021: [1.79, 1.89, 1.89, 1.89, 1.98, 1.98, 1.98, 1.98, 1.98, 1.98, 1.98, 1.8],
    2022: [1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.73, 1.63, 1.5, 1.36],
    2023: [1.36, 1.36, 1.36, 1.36, 1.36, 1.36, 1.91, 2.13, 2.81, 3.26, 3.66, 3.66],
    2024: [3.66, 3.66, 3.66, 4.25, 4.25, 4.25, 4.25, 4.25, 4.25, 4.25, 4.25, 4.25],
    2025: [4.25, 4.25, 4.25, 4.25, 4.25, 4.25, 4.25, 4.0, 4.0, 4.0, 4.0, 4.0],
    2026: [3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75]})
USD_TL = aylik_seri({          # TCMB, ay sonu dolar satış kuru
    2020: [5.9833, 6.2371, 6.5815, 6.9845, 6.826, 6.8555, 6.9497, 7.3393, 7.7662, 8.3232, 7.8032, 7.4327],
    2021: [7.3348, 7.3841, 8.3408, 8.2459, 8.5143, 8.6959, 8.429, 8.3192, 8.8945, 9.4984, 12.962, 13.353],
    2022: [13.4257, 13.8535, 14.6635, 14.8118, 16.4171, 16.6914, 17.9261, 18.2031, 18.5521, 18.625, 18.653, 18.732],
    2023: [18.8216, 18.8986, 19.1878, 19.4618, 20.7005, 25.8696, 26.9808, 26.7138, 27.426, 28.2874, 28.8728, 29.4913],
    2024: [30.3497, 31.2159, 32.3436, 32.3673, 32.1918, 32.8853, 33.1431, 33.9844, 34.1825, 34.2403, 34.6417, 35.3438],
    2025: [35.8274, 36.4467, 37.8337, 38.4375, 39.1329, 39.8124, 40.5858, 41.0178, 41.5816, 41.9677, 42.431, 42.9229],
    2026: [43.4195, 43.8789, 44.4761, 45.0502, 45.7134, 46.6586, 47.4305, 48.2613, 49.0184, 49.8644, 50.8109]})
TUFE = aylik_seri({            # TÜİK, yıllık TÜFE (%)
    2020: [12.15, 12.37, 11.86, 10.94, 11.39, 12.62, 11.76, 11.77, 11.75, 11.89, 14.03, 14.6],
    2021: [14.97, 15.61, 16.19, 17.14, 16.59, 17.53, 18.95, 19.25, 19.58, 19.89, 21.31, 36.08],
    2022: [48.69, 54.44, 61.14, 69.97, 73.5, 78.62, 79.6, 80.21, 83.45, 85.51, 84.39, 64.27],
    2023: [57.68, 55.18, 50.51, 43.68, 39.59, 38.21, 47.83, 58.94, 61.53, 61.36, 61.98, 64.77],
    2024: [64.86, 67.07, 68.5, 69.8, 75.45, 71.6, 61.78, 51.97, 49.38, 48.58, 47.09, 44.38],
    2025: [42.12, 39.05, 38.1, 37.86, 35.41, 35.05, 33.52, 32.95, 33.29, 32.87, 31.07, 30.89],
    2026: [30.65, 31.53, 30.87, 32.37, 32.61, 32.11, 31.75, 31.51, 29.73, 29.77, 30.08]})
ISSIZLIK = aylik_seri({        # TÜİK, işsizlik oranı (%); son değer Ekim 2026
    2020: [12.7, 12.6, 13.0, 13.5, 13.9, 14.0, 13.7, 13.2, 12.8, 12.7, 12.9, 12.6],
    2021: [13.0, 13.3, 13.1, 13.9, 13.2, 11.0, 12.0, 11.8, 11.5, 11.3, 11.2, 11.3],
    2022: [11.2, 11.1, 11.5, 11.3, 10.9, 10.7, 10.1, 9.8, 10.1, 10.2, 10.3, 9.8],
    2023: [10.2, 10.0, 10.0, 9.9, 9.5, 9.6, 9.4, 9.2, 9.1, 8.6, 9.0, 8.8],
    2024: [9.1, 8.8, 8.9, 8.4, 8.4, 9.2, 8.8, 8.6, 8.7, 8.8, 8.5, 8.5],
    2025: [8.5, 8.2, 8.0, 8.7, 8.4, 8.7, 8.1, 8.6, 8.5, 8.4, 8.6, 7.7],
    2026: [8.1, 8.4, 8.1, 8.2, 8.1, 7.7, 8.2, 7.8, 8.4, 8.3]})
BUYUME = pd.Series(            # OECD/FRED, yıllık büyüme (%), 2019-Ç4 – 2026-Ç3; her değer çeyreğin son ayına yazılır
    [5.922, 4.175, -8.636, 5.659, 5.353, 7.797, 22.21, 9.358, 9.969, 6.783, 6.865, 4.172, 3.29, 2.787, 5.889, 5.76, 5.444,
     7.36, 2.283, 2.062, 3.001, 2.901, 4.299, 4.59, 3.222, 2.526, 2.424, 2.186],
    pd.period_range("2019-12", periods=28, freq="3M").asfreq("M", how="S")).reindex(pd.period_range("2019-12", BILGI - 1, freq="M")).ffill()

# Bugün kullanılan güncel model (%): kendi grafiğindeki etiketlerden okundu, 2023-01 – 2026-07
GUNCEL_MODEL = aylik_seri({
    2023: [1.54, 1.86, 1.95, 1.71, 1.83, 1.87, 2.25, 2.23, 2.06, 2.08, 2.08, 2.03],
    2024: [1.9, 1.8, 1.8, 1.58, 2.13, 2.35, 2.48, 2.3, 2.01, 2.26, 2.24, 1.78],
    2025: [1.59, 1.54, 1.76, 1.91, 1.76, 1.78, 1.93, 2.09, 2.05, 2.13, 1.87, 1.81],
    2026: [1.83, 1.65, 1.69, 1.77, 1.92, 2.09, 2.84]})

HEDEF_YUZDE = d[HEDEF].where(d["HEDEF_KULLANILABILIR"]).to_numpy(float) * 100       # yalnız sonucu belli 59 kohort
CEYREK = pd.PeriodIndex(d["AY"], freq="M").asfreq("Q")
ceyreklik = lambda deger: pd.Series(np.asarray(deger, float), CEYREK).groupby(level=0).mean().to_numpy()
kor_hedef = lambda deger: np.corrcoef(np.asarray(deger, float)[OLGUN_NO], HEDEF_YUZDE[OLGUN_NO])[0, 1]




### Slayt 2 · Batık, hızlı büyüme ve faiz artışıyla zirve yaptı


@slayt_stili
def slayt2_tarihce():
    fig = plt.figure(figsize=(16, 8.4))
    baslik(fig, "Batık, hızlı büyüme ve faiz artışıyla zirve yaptı")
    fig.text(0.01, 0.935, "Çeyreklik ortalama. Eksen başvuru çeyreği: her kohort sonraki 12 ayın ekonomisini yaşar.", color=YAZI)
    izgara = fig.add_gridspec(5, 1, height_ratios=[4.2, 1.3, 1.1, 1.1, 1.1], left=0.08, right=0.99, top=0.87, bottom=0.11, hspace=0.18)

    # Arka plan: olaylar (x = 2021-01'den beri geçen ay)
    zemin = fig.add_subplot(izgara[:])
    zemin.set(xlim=(0, 60), ylim=(0, 1))
    zemin.axis("off")
    zemin.axvspan(29.7, 38.7, color=SOFT_TURUNCU, lw=0)
    for x, renk in [(9, "#6B7484"), (11.7, MOR), (45, MAVI), (54.3, MAVI)]:
        zemin.axvline(x, color=renk, lw=1.6, ls=(0, (4, 3)))
    for x, yazi, renk, hiza in [(8.8, "Covid esnekliği biter", "#5A6373", "right"), (11.9, "Kur krizi: Aralık 2021", MOR, "left"),
                                (34.2, "Faiz %8,5 → %50", "#9A4510", "center"), (45.2, "Borç yapılandırma", MAVI, "left")]:
        zemin.text(x, 1.005, yazi, color=renk, ha=hiza, va="bottom", fontweight="bold")

    def satir(no, ad):
        ax = fig.add_subplot(izgara[no])
        ax.set(xlim=(0, 60), xticks=[], yticks=[])
        ax.spines["bottom"].set_visible(False)
        ax.text(-0.012, 0.5, ad, transform=ax.transAxes, ha="right", va="center", fontweight="bold")
        return ax

    x = np.arange(20) * 3 + 1.5
    batik, basvuru = ceyreklik(HEDEF_YUZDE)[:20], ceyreklik(d["BASVURU_ADEDI"] / 1000)[:20]
    ax = satir(0, "12M90\n(%)")
    ax.bar(x, batik, width=2.4, color=[TURUNCU if v == batik.max() else YESIL if v == batik.min() else MAVI for v in batik])
    for xi, v in zip(x, batik):
        ax.text(xi, v + 0.04, tr(v), ha="center", va="bottom")
    ax.set_ylim(0, batik.max() * 1.12)

    ax = satir(1, "Başvuru\nbin / ay")
    ax.bar(x, basvuru, width=2.4, color=SOLUK)
    for i in (0, int(basvuru.argmax()), 19):
        ax.annotate(binlik(basvuru[i]), (x[i], basvuru[i]), (0, 3 if i == 0 else -5), textcoords="offset points",
                    ha="center", va="bottom" if i == 0 else "top", fontweight="bold")

    aylar = pd.period_range("2021-01", "2025-12", freq="M")
    ay_x = np.arange(60)
    for no, ad, seri, renk, kayma, isaretler, basamak in [
            (2, "Politika\nfaizi %", FAIZ, TURUNCU, 0.7, (0, 28, 45, 59), 1), (3, "Kart faizi\naylık %", KART_FAIZI, "#8A6A12", 0, (28, 45, 59), 2),
            (4, "USD / TL", USD_TL, MOR, None, (0, 59), 1)]:
        ax, v = satir(no, ad), seri[aylar].to_numpy()
        if kayma is None:
            ax.plot(ay_x + 0.5, v, color=renk, lw=2.4)
        else:                                                       # faiz, karar tarihinde basamak yapar
            ax.step(np.r_[0, ay_x + kayma, 60], np.r_[v[0], v, v[-1]], where="post", color=renk, lw=2.4)
        pay = v.max() - v.min()
        ax.set_ylim(v.min() - pay * 0.25, v.max() + pay * 0.45)
        for i in isaretler:
            yazi = tr(v[i], basamak).removesuffix(",0") if no == 2 else tr(v[i], basamak)
            ax.text(min(i + 0.4, 59.8), v[i] + pay * 0.08, yazi, color=renk, fontweight="bold", va="bottom", ha="right" if i == 59 else "left")

    donemler = ["Covid sonrası", "Ucuz kredi", "Büyüme + faiz şoku", "Uzun yüksek faiz", "Kısmi sakinleşme"]
    for i, ad in enumerate(donemler):
        ort = np.nanmean(HEDEF_YUZDE[(d["AY"].dt.year == 2021 + i).to_numpy()])
        zemin.text(i * 12 + 6, -0.02, f"{2021 + i}", ha="center", va="top", color=YAZI)
        zemin.text(i * 12 + 6, -0.065, f"{ad}\nOrt. %{tr(ort)}", ha="center", va="top", fontweight="bold")


slayt2_tarihce()



### Slayt 3 · Öncüller 12M90 ile birlikte hareket ediyor



def egilim_paneli(ax, ad, kor, deger, renk, bicim, notu, eksik=False):
    """Çeyreklik eğilim. Gri çizgi 12M90'ın kendisi, panelin ölçeğine yayılmış: yalnız yön karşılaştırılır."""
    v, h = np.asarray(deger, float)[:23], ceyreklik(HEDEF_YUZDE)[:23]
    alt, ust, son = np.nanmin(v), np.nanmax(v), int(np.flatnonzero(np.isfinite(v))[-1])
    ax.axvspan(9.4, 12.4, color=SOFT_TURUNCU, lw=0)
    ax.plot((h - np.nanmin(h)) / (np.nanmax(h) - np.nanmin(h)) * (ust - alt) + alt, color=GRI, lw=1.6)
    dolu = son if eksik else son + 1
    ax.plot(np.arange(dolu), v[:dolu], color=renk, lw=2.6)
    if eksik:                                                       # çeyreğin bütün ayları henüz dolmadı
        ax.plot([son - 1, son], v[son - 1:son + 1], color=renk, lw=2, ls=(0, (3, 2)))
    ax.plot(son, v[son], "o", ms=7, mew=2.2, mec=renk, mfc="white" if eksik else renk, clip_on=False)
    ax.set(xlim=(-0.4, 22.4), ylim=(alt - (ust - alt) * 0.08, ust + (ust - alt) * 0.1), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    yaz = lambda x, y, yazi, **ek: ax.text(x, y, yazi, transform=ax.transAxes, **ek)
    yaz(0, 1.06, ad, fontweight="bold", fontsize=13)
    yaz(1, 1.06, f"kor. {tr(kor, 2, True)}", ha="right")
    yaz(0, -0.04, bicim(v[0]), va="top", color=YAZI)
    yaz(1, -0.04, f"{21 + son // 4}-Ç{son % 4 + 1}: {bicim(v[son])}", va="top", ha="right", color=renk, fontweight="bold")
    yaz(0, -0.19, notu, va="top", color=YAZI, fontsize=11, linespacing=1.35)


def egilim_lejanti(fig, cizgiler):
    ogeler = [Line2D([], [], color=r, lw=2.6, label=y) for r, y in cizgiler] + [
        Line2D([], [], color=GRI, lw=1.6, label="12M90 (ayrı ölçek)"), Patch(color=SOFT_TURUNCU, label="Faiz artışı 2023–24"),
        Line2D([], [], ls="", marker="o", ms=7, mew=2.2, mec="#6B7484", mfc="white", label="Çeyrek henüz eksik")]
    fig.legend(handles=ogeler, loc="upper left", bbox_to_anchor=(0.003, 0.94), ncol=len(ogeler), frameon=False, columnspacing=1.8)


@slayt_stili
def slayt3_onculler():
    notlar = {
        "30_2": "Ana, Makrosuz. En erken\ngüçlü sinyal", "20_3": "Erken. 3. ayda faizle\nbirlikte", "45_3": "Erken. Yeni öncül,\n3. ayda",
        "30_4": "Ana. Faizle dönüşen\ngecikme", "60_6": "Makrosuz. En geç, en ağır\nbilgi", "20_4": "Yeni. Faizli hâli bir\ndönemde %22 yanılıyor",
        "45_4": "Yeni. Ana’ya eklenince\nskor iyileşmedi", "60_4": "Korelasyonu 30_4’ten\ndüşük", "75_4": "Yeni. Ek fayda sağlamadı",
        "45_6": "Yeni. OOT’de %12,2 hata\nverip elendi"}
    giren = {g for parcalar in MODELLER.values() for _, girdiler, _ in parcalar for g in girdiler}
    fig, eksen = plt.subplots(2, 5, figsize=(16, 8))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.79, bottom=0.1, hspace=0.85, wspace=0.1)
    baslik(fig, "Öncüller 12M90 ile birlikte hareket ediyor")
    egilim_lejanti(fig, [(MAVI, "Modele giren"), (MOR, "Modele girmeyen")])
    fig.text(0.01, 0.85, "Modele giren 5 öncül · soldaki değer 2021-Ç1", fontweight="bold")
    fig.text(0.01, 0.415, "Diğer 4. ay öncülleri ve korelasyonu en yüksek öncül", fontweight="bold")
    for ax, (kod, notu) in zip(eksen.flat, notlar.items()):
        v = d[oncul_kolon(kod)].to_numpy(float) * 100
        c = ceyreklik(v)[:23]
        son_ceyrek = pd.unique(CEYREK)[np.flatnonzero(np.isfinite(c))[-1]]
        eksik = np.isnan(v[CEYREK == son_ceyrek]).any()
        egilim_paneli(ax, kod, kor_hedef(v), c, MAVI if kod in giren else MOR, lambda x: f"%{tr(x)}", notu, eksik)


slayt3_onculler()

### Slayt 4 · Başvuru metrikleri ve makro: tek belirgin katkı faizden

@slayt_stili
def slayt4_makro():
    dorduncu_ay = lambda seri, geri=0: np.array([seri.get(ay + 4 - geri, np.nan) for ay in d["AY"]], float)
    donusum = d[HEDEF].to_numpy(float)[OLGUN_NO] / d[oncul_kolon("30_4")].to_numpy(float)[OLGUN_NO]

    def degisim_kor(seri):                                          # son 9 ve 12 aylık değişim ile 30_4 → 12M90 dönüşümü
        degisim = dorduncu_ay(seri) - (dorduncu_ay(seri, 9) + dorduncu_ay(seri, 12)) / 2
        return np.corrcoef(degisim[OLGUN_NO], donusum)[0, 1]

    fig, eksen = plt.subplots(2, 5, figsize=(16, 8))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.79, bottom=0.1, hspace=0.85, wspace=0.1)
    baslik(fig, "Başvuru metrikleri ve makro: tek belirgin katkı faizden")
    egilim_lejanti(fig, [(YESIL, "Başvuru anı metriği"), (TURUNCU, "Makro (kohortun 4. ayındaki değer)")])
    fig.text(0.01, 0.85, "Başvuru anı metrikleri · soldaki değer 2021-Ç1", fontweight="bold")
    fig.text(0.01, 0.415, "Makro göstergeler · Δ: son 9–12 aylık değişimin, 30_4 → 12M90 dönüşümüyle korelasyonu", fontweight="bold")

    basvuru = [
        ("KKB skoru", KKB_KOL, 1, binlik, "Ters yönlü; şu an en düşük\nçeyrek"),
        ("MM skoru", "MM_SKOR", 100, lambda x: f"%{tr(x, 1)}", "Yükselince batık artıyor,\norta güçte"),
        ("Kalibre PD", "KALIBRE_PD_AGIRLIKLI", 100, lambda x: f"%{tr(x)}", "Batık artarken düştü;\nyanıltıyor"),
        ("Ort. limit", "ORTALAMA_LIMIT", 1, lambda x: f"\\${binlik(x)}", "2022’den beri 2 katından\nfazla")]
    for ax, (ad, kolon, carpan, bicim, notu) in zip(eksen[0], basvuru):
        v = d[kolon].to_numpy(float) * carpan
        egilim_paneli(ax, ad, kor_hedef(v), ceyreklik(v), YESIL, bicim, notu)
    eksen[0, 4].axis("off")

    makro = [
        ("Politika faizi", FAIZ, FAIZ, lambda x: f"%{tr(x, 0)}", "Modelde. {}: en güçlü\nmakro sinyal"),
        ("Kart faizi", KART_FAIZI, KART_FAIZI, lambda x: f"%{tr(x)}", "{}. Politika faiziyle\naynı bilgi"),
        ("USD / TL", USD_TL, np.log(USD_TL) * 100, lambda x: tr(x, 1), "{}. Hatayı düşürmedi"),
        ("TÜFE (yıllık)", TUFE, TUFE, lambda x: f"%{tr(x, 0)}", "{}. İlişki yok denecek\nkadar az"),
        ("İşsizlik", ISSIZLIK, ISSIZLIK, lambda x: f"%{tr(x, 1)}", "{}. Hatayı düşürmedi")]
    for ax, (ad, seri, degisim_seri, bicim, notu) in zip(eksen[1], makro):
        v = dorduncu_ay(seri)
        c = ceyreklik(v)[:23]
        notu = notu.format("Δ " + tr(degisim_kor(degisim_seri), 2, True))
        egilim_paneli(ax, ad, kor_hedef(v), c, TURUNCU, bicim, notu, eksik=np.isfinite(c[22]))


slayt4_makro()


### Slayt 5 · Faiz hızla artınca aynı gecikme daha çok batığa dönüşüyor

@slayt_stili
def slayt5_faiz():
    donusum = d[HEDEF].to_numpy(float)[OLGUN_NO] / d[oncul_kolon("30_4")].to_numpy(float)[OLGUN_NO] * 100
    degisim = faiz_degisimi(d["AY"].iloc[OLGUN_NO], 4)
    faizsiz = olc(walk_forward([(("oran" if tur == "faizli" else tur), g, c) for tur, g, c in MODELLER["Ana"]]))["WMAPE"]
    faizli = olc(WF["Ana"])["WMAPE"]

    fig, (ust, alt) = plt.subplots(2, 1, figsize=(16, 7.6), sharex=True)
    fig.subplots_adjust(left=0.035, right=0.76, top=0.87, bottom=0.06, hspace=0.28)
    baslik(fig, "Faiz hızla artınca aynı gecikme daha çok batığa dönüşüyor")
    x = np.arange(len(donusum))
    ust.plot(x, donusum, color=LACIVERT, lw=2.6)
    ust.set(ylim=(55, 125), yticks=[60, 80, 100, 120])
    ust.grid(axis="y", color=IZGARA, lw=0.8)
    ust.spines["bottom"].set_visible(False)
    ust.set_title("Dönüşüm: 100 birim 30_4 gecikmesine karşılık 12. aydaki 90+", loc="left", fontweight="bold", fontsize=13)
    alt.bar(x, degisim, width=0.75, color=np.where(degisim >= 0, TURUNCU, MAVI))
    alt.axhline(0, color="#6B7484", lw=1)
    alt.set(yticks=[0, 20, 40], yticklabels=["0", "+20", "+40"], xticks=np.arange(5) * 12, xticklabels=range(2021, 2026), xlim=(-1, len(x)))
    alt.spines["bottom"].set_visible(False)
    alt.set_title("Politika faizinin son 9–12 aylık değişimi (puan, kohortun 4. ayında)", loc="left", fontweight="bold", fontsize=13)
    for y, buyuk, kucuk in [(0.8, tr(np.corrcoef(donusum, degisim)[0, 1]), f"İki serinin korelasyonu\n({len(x)} kohort)"),
                            (0.6, f"%{tr(faizsiz, 1)} → %{tr(faizli, 1)}", "Ana modelin validasyon hatası,\nfaiz eklenince")]:
        fig.text(0.785, y, buyuk, fontsize=20, fontweight="bold")
        fig.text(0.785, y - 0.02, kucuk, color=YAZI, va="top", linespacing=1.4)


slayt5_faiz()


### Slayt 6 · Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı

@slayt_stili
def slayt6_walk_forward():
    renkler = {"Eğitim": "#B9CBEA", "7 ay boşluk": "#E6D5BA", "Validasyon": TURUNCU, "OOT": MOR, "Tahmin": YESIL}
    sira = {donem: i for i, donem in enumerate(d["DONEM_1"])}
    fig, ax = plt.subplots(figsize=(16, 6.4))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.91, bottom=0.17)
    baslik(fig, "Her tahmin, o tarihte gerçekten bilinen veriyle yapıldı")

    def cubuk(satir, bas, n, tur, yazi=None):
        ax.barh(satir, n, left=bas, height=0.68, color=renkler[tur], edgecolor="white", lw=1.2)
        if yazi:
            ax.text(bas + n / 2, satir, yazi, ha="center", va="center", fontweight="bold", color=LACIVERT if tur == "Eğitim" else "white")

    # 1. satır: dönemlerin bölünmesi
    etiketler, ilk_val = ["Bölme"], sira[VAL_BAS]
    n_olgun, n_tahmin = len(OLGUN_NO), int((d["DONEM_1"] <= 202609).sum()) - len(OLGUN_NO)
    cubuk(0, 0, ilk_val, "Eğitim", f"İlk eğitim · {ilk_val}")
    for ad, (a, b) in CONFIG["PENCERELER"].items():
        cubuk(0, sira[a], sira[b] - sira[a] + 1, "Validasyon", f"{ad} · {sira[b] - sira[a] + 1}")
    cubuk(0, sira[OOT_K[0]], len(OOT_K), "OOT", "OOT")
    cubuk(0, n_olgun, n_tahmin, "Tahmin", "Tahmin")

    # Örnek adımlar: o gün 12 ayı dolmuş kohortlarla eğit, tek bir kohortu tahmin et (4. ay bilgisi)
    for satir, donem in enumerate([202210, 202306, 202401, 202410, 202505, 202506, 202511], 1):
        i, n_egitim = sira[donem], len(egitim_satirlari(d, d["AY"].iloc[sira[donem]], 4))
        cubuk(satir, 0, n_egitim, "Eğitim")
        cubuk(satir, n_egitim, i - n_egitim, "7 ay boşluk")
        cubuk(satir, i, 1, "OOT" if donem in OOT_K else "Validasyon")
        etiketler.append(f"{'OOT ' if donem in OOT_K else ''}{donem // 100}-{donem % 100:02d} · {n_egitim}")
    cubuk(8, 0, n_olgun, "Eğitim")
    cubuk(8, n_olgun, n_tahmin, "Tahmin")
    etiketler.append(f"Üretim · {n_olgun}")

    ax.set(yticks=range(9), yticklabels=etiketler, xticks=np.arange(6) * 12, xticklabels=range(2021, 2027), xlim=(0, n_olgun + n_tahmin))
    ax.invert_yaxis()
    ax.spines["bottom"].set_visible(False)
    fig.legend(handles=[Patch(color=r, label=ad) for ad, r in renkler.items()], loc="lower left", bbox_to_anchor=(0.095, 0.055), ncol=5, frameon=False)
    fig.text(0.1, 0.025, f"{len(KOHORTLAR)} adımdan 7’si örnek olarak çizildi ({len(val_kohort)} validasyon + {len(OOT_K)} OOT). "
             "Etiketteki sayı, o gün eğitimde kullanılan kohort sayısı.", color=YAZI)


slayt6_walk_forward()


### Slayt 7 · 9.549 aday denendi; en büyük kazancı faiz değişimi getirdi

İlk üç panel `ADAY` tablosundan, sınırları geçen adaylar içinde her grubun en iyi skorudur. Son panelde Ana model aynı kalır, yalnız makro girdi değişir; geç açıklanan veriler (TÜFE 1, işsizlik 2, büyüme 3 ay) o gün bilinen son değerle kullanılır.

GECERLI = ADAY[(ADAY["EN_KOTU"] <= CONFIG["EN_KOTU_MAX"]) & (ADAY["PARCA_KOTU"] <= CONFIG["PARCA_KOTU_MAX"])]
en_iyi = lambda grup: tuple(grup.sort_values("SKOR").iloc[0][["SKOR", "WMAPE"]])
geciktir = lambda seri, ay: pd.Series(seri.to_numpy(), seri.index + ay)         # açıklanma gecikmesi


def makro_dene(seri=None):
    """Ana model aynı kalır; faizin yerine verilen seri konur. seri=None: makro yok."""
    if seri is None:
        sonuc = olc(walk_forward([(("oran" if tur == "faizli" else tur), g, c) for tur, g, c in MODELLER["Ana"]]))
    else:
        sonuc = olc(walk_forward(MODELLER["Ana"], faiz=seri))
    return sonuc["SKOR"], sonuc["WMAPE"]


yapi = np.where(GECERLI["PARCA_N"] == 1, GECERLI["ADAY"].str[0], np.where(GECERLI["FAIZLI"], "RF", "RO"))
metrikli = GECERLI["ADAY"].str.contains("KKB|MM|PD|LIMIT")
ARAMA = {
    "Bilgi ayı": {f"{k}. ay": en_iyi(GECERLI[GECERLI["BILGI_AY"] == k]) for k in range(2, 7)},
    "Model yapısı": {ad: en_iyi(GECERLI[yapi == k]) for ad, k in [("Ridge (R)", "R"), ("Dönüşüm (D)", "O"), ("Faizli (F)", "F"), ("½R + ½D", "RO"), ("½R + ½F", "RF")]},
    "Başvuru metriği eklemek": {"Yok": en_iyi(GECERLI[~metrikli]), **{ad: en_iyi(GECERLI[GECERLI["ADAY"].str.contains(k)]) for ad, k in [("MM", "MM"), ("KKB", "KKB"), ("Limit", "LIMIT"), ("PD", "PD")]}},
    "Ana modelde makro girdi": {
        "Yok": makro_dene(), "Politika faizi": makro_dene(FAIZ), "Kart faizi": makro_dene(KART_FAIZI), "TÜFE": makro_dene(geciktir(TUFE, 1)),
        "İşsizlik": makro_dene(geciktir(ISSIZLIK, 2)), "USD / TL": makro_dene(np.log(USD_TL) * 100), "Büyüme": makro_dene(geciktir(BUYUME, 3))},
}


@slayt_stili
def slayt7_arama():
    ana_grubu = {"4. ay", "½R + ½F", "Politika faizi"}
    n_tekil = int((ADAY["PARCA_N"] == 1).sum())
    fig, eksen = plt.subplots(1, 4, figsize=(16, 5.6))
    fig.subplots_adjust(left=0.076, right=0.985, top=0.73, bottom=0.03, wspace=0.62)
    baslik(fig, f"{binlik(len(ADAY))} aday denendi; en büyük kazancı faiz değişimi getirdi")
    fig.text(0.01, 0.9, f"{len(ONCU_KODLARI) + len(EK) + 1} girdi · 3 yapı · {n_tekil} tekil model + {binlik(len(ADAY) - n_tekil)} ikili ortalama = "
             f"{binlik(len(ADAY))} aday, {len(val_kohort)} kohortluk walk-forward", color=YAZI)
    fig.text(0.01, 0.845, "Grubun en iyi skorlu adayı:", color=YAZI)
    fig.text(0.147, 0.845, "karar skoru", fontweight="bold")
    fig.text(0.215, 0.845, "WMAPE’si", fontweight="bold", color=MOR)
    fig.text(0.272, 0.845, "(düşük iyi; mavi çubuk = Ana modelin grubu)", color=YAZI)
    for ax, (ad, satirlar) in zip(eksen, ARAMA.items()):
        for i, (etiket, (skor, hata)) in enumerate(satirlar.items()):
            mavi = etiket in ana_grubu or (ad.startswith("Başvuru") and etiket == "Yok")
            ax.barh(i, skor, height=0.6, color=MAVI if mavi else TURUNCU if skor > 10 else SOLUK)
            ax.text(18.3, i, tr(skor), ha="right", va="center", fontweight="bold")
            ax.text(23, i, tr(hata), ha="right", va="center", color=MOR)
        ax.set(xlim=(0, 23), ylim=(6.6, -0.6), xticks=[], yticks=range(len(satirlar)), yticklabels=list(satirlar))
        ax.spines["bottom"].set_visible(False)
        ax.set_title(ad, loc="left", fontweight="bold", fontsize=13, x=-0.38)


slayt7_arama()


### Slayt 8 · 9.549 adaydan tek bir sade modele

@slayt_stili
def slayt8_huni():
    dayanikli = ADAY[ADAY["EN_KOTU"] <= CONFIG["EN_KOTU_MAX"]]
    yakin = GECERLI[GECERLI["SKOR"] <= GECERLI["SKOR"].min() + 1]
    sade = yakin[yakin["GIRDI_N"] == yakin["GIRDI_N"].min()]
    secilen_aday = sade.sort_values("SKOR").iloc[0]["ADAY"]
    assert secilen_aday == SECIM["Ana"]                             # Bölüm 11'deki seçimle aynı olmalı
    adimlar = [
        (len(ADAY), "aday model"), (len(dayanikli), f"en kötü pencere hatası ≤ %{CONFIG['EN_KOTU_MAX']:.0f}"),
        (len(GECERLI), f"her parçanın en kötü penceresi ≤ %{CONFIG['PARCA_KOTU_MAX']:.0f}"), (len(yakin), "en iyi skorun 1 puan yakınında"),
        (len(sade), "en az girdili: 2 öncül + faiz"), (1, "Ana model: dördün en düşük skoru")]
    fig, ax = plt.subplots(figsize=(16, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.02)
    baslik(fig, f"{binlik(len(ADAY))} adaydan tek bir sade modele")
    for i, (sayi_, yazi) in enumerate(adimlar):                     # çubuk boyu adım sırasını gösterir, sayıyla orantılı değildir
        genislik = 62 - 8 * i
        ax.barh(i, genislik, height=0.8, color=LACIVERT if i == 5 else MAVI)
        ax.text(1.2, i, binlik(sayi_), color="white", fontsize=18, fontweight="bold", va="center")
        ax.text(genislik + 1.2, i, yazi, va="center", color=YAZI, fontsize=13)
    ax.set(xlim=(0, 100), ylim=(5.5, -0.5))
    ax.axis("off")


slayt8_huni()

### Slayt 10 · Tahminler: Haziran’a kadar yatay, Temmuz’da sıçrama


@slayt_stili
def slayt10_tahminler():
    kohort = d.loc[d["DONEM_1"].between(VAL_BAS, 202609), "DONEM_1"].tolist()
    yer = {k: i for i, k in enumerate(kohort)}
    ciz = lambda seri, **ek: ax.plot([yer[k] for k in seri.index], seri.to_numpy(), **ek)
    gercek = OLGUN.set_index("DONEM_1")[HEDEF].loc[VAL_BAS:] * 100
    ana = WF["Ana"] * 100
    gelecek = TAHMIN.set_index("KOHORT")["Ana"].dropna()
    alt_oran, ust_oran = (GERCEK[WF["Ana"].index] / WF["Ana"]).quantile([0.1, 0.9])
    guncel = pd.Series(GUNCEL_MODEL.to_numpy(), GUNCEL_MODEL.index.strftime("%Y%m").astype(int))

    fig, ax = plt.subplots(figsize=(16, 6.6))
    fig.subplots_adjust(left=0.035, right=0.99, top=0.83, bottom=0.07)
    baslik(fig, "Tahminler: Haziran’a kadar yatay, Temmuz’da sıçrama")
    oot, tahmin, son = yer[OOT_K[0]] - 0.5, yer[202512] - 0.5, len(kohort) - 0.5
    for a, b, renk, ad in [(-0.5, oot, "#ECEEF3", "VALİDASYON"), (oot, tahmin, "#DADFE8", "OOT"), (tahmin, son, "#FAF9F6", "TAHMİN")]:
        ax.axvspan(a, b, color=renk, lw=0)
        ax.text((a + b) / 2, 3.1, ad, ha="center", va="center", fontweight="bold", color=YAZI)
    ax.fill_between([yer[k] for k in gelecek.index], gelecek * alt_oran, gelecek * ust_oran, color="#BFD3EE", alpha=0.75, lw=0, label="%10–90 hata bandı")
    ciz(gercek, color=LACIVERT, lw=3, label="Gerçekleşen")
    ciz(ana, color=MAVI, lw=2.2, label="Ana model")
    ciz(pd.concat([ana.tail(1), gelecek]), color=MAVI, lw=2.2, ls=(0, (3, 2)), label="Ana tahmin")
    ciz(guncel, color=KIRMIZI, lw=2.2, ls=(0, (4, 2.5)), label="Güncel model")
    ax.text(son - 0.2, 0.62, "Temmuz+: öncüller rekor", ha="right", color=YAZI)
    ax.set(xlim=(-0.5, son), ylim=(0.5, 3.2), yticks=[1, 1.5, 2, 2.5, 3], yticklabels=["1,0", "1,5", "2,0", "2,5", "3,0"],
           xticks=[yer[y * 100 + 1] for y in range(2023, 2027)], xticklabels=range(2023, 2027))
    ax.grid(axis="y", color=IZGARA, lw=0.8)
    ogeler = dict(zip(*reversed(ax.get_legend_handles_labels())))
    sirali = ["Gerçekleşen", "Ana model", "Ana tahmin", "%10–90 hata bandı", "Güncel model"]
    fig.legend([ogeler[k] for k in sirali], sirali, loc="upper left", bbox_to_anchor=(0.003, 0.93), ncol=5, frameon=False, columnspacing=1.8)


slayt10_tahminler()

