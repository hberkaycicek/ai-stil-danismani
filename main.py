# V26 · Slayt 8 ve Slayt 11-12 kodları
# Bu iki bölüm, V26'daki Kod 38 (slayt 8) ve Kod 41 (slayt 11-12) yerine geçer.
# Önce V26'nın önceki kodları çalışmış olmalı; sonra yalnız bu iki bölümü çalıştırmak yeterli.
# Slayt 8 · Binlerce adaydan iki sade modele
import textwrap
 
TERIM = {"KKB": "ortalama KKB skoru", "MM": "ortalama MM skoru", "PD": "kalibre PD", "LIMIT": "ortalama limit"}
 
 
def fonksiyon_yaz(model):
   """Modelin açık fonksiyonu, öğrenilen katsayılarla. Oranlar yüzde olarak girilir ve çıkar."""
   yapi, g, c = model
   ussel = formul(model).split(" = ", 1)[1].replace("(+", "(").replace(" −", " − ").replace(" +", " + ").replace("  ", " ")       # Bölüm 12'deki formül
   if yapi == "F":
       return f"90_12 = {ussel}"
   A = girdi_hazirla(model, d)[2][0]                                  # ridge: doğrusal toplam
   ort, std, cozum = ridge(A, OLGUN_NO, c)
   k = cozum @ Y[OLGUN_NO] / std[0]
   adlar = [*dict.fromkeys(g)] + (["ΔFaiz"] if yapi == "R" else [])
   dogrusal = tr((Y[OLGUN_NO].mean() - ort[0] @ k) * 100, 3)
   for ad, v in zip(adlar, k):
       v = v if ad in ONCU_KODLARI else v * 100
       dogrusal += f" {'+' if v >= 0 else '−'} {tr(abs(v), 3 if ad in ONCU_KODLARI else 5)}·{ad}"
   return f"90_12 = {dogrusal}" if yapi == "R" else f"90_12 = ½ × [{ussel}] + ½ × [{dogrusal}]"
 
 
def terim_yaz(model):
   """Fonksiyondaki her terimin anlamı."""
   pencere = " ve ".join(str(w) for w in CONFIG["FAIZ_PENCERE"])
   return [f"{k}: {GIRDI_AYI[k]}. ayda {k.split('_')[0]}+ gün gecikmedeki tutarın oranı (%)" for k in dict.fromkeys(onculler(model[1]))] + [
       f"{k}: {TERIM[k]}" for k in metrikler(model[1])] + [f"ΔFaiz: {bilgi_ayi(model)}. aydaki politika faizi − {pencere} ay önceki faizlerin ortalaması (puan)"]
 
 
@slayt_stili
def slayt8_huni():
   fig, eksen = plt.subplots(2, 2, figsize=(16, 7.6), gridspec_kw={"height_ratios": [4.3, 1.75]})
   fig.subplots_adjust(left=0.012, right=0.988, top=0.86, bottom=0.015, wspace=0.03, hspace=0.06)
   baslik(fig, f"{binlik(len(ADAY) + len(ELENEN))} adaydan iki sade modele")
   for ax, kutu, (ad, b) in zip(*eksen, CONFIG["SURUMLER"].items()):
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
       # Altta: modelin açık fonksiyonu ve terimlerin anlamı
       kutu.set(facecolor="#F1F4F8", xticks=[], yticks=[])
       kutu.spines[:].set_visible(False)
       kutu.text(0.02, 0.91, f"{ad} modelin fonksiyonu", transform=kutu.transAxes, va="top", fontsize=12, fontweight="bold", color=RENK[ad])
       kutu.text(0.02, 0.72, textwrap.fill(fonksiyon_yaz(MODELLER[ad]), 74), transform=kutu.transAxes, va="top", fontsize=14, fontweight="bold")
       kutu.text(0.02, 0.07, "\n".join(terim_yaz(MODELLER[ad])), transform=kutu.transAxes, va="bottom", fontsize=11.5, color=RENK["YAZI"], linespacing=1.4)
 
 
slayt8_huni()
# Slayt 11-12 · Tahminler
def tahmin_tablosu(ax, ad):
   """Grafiğin altındaki tablo: bütün modellerin aylık tahminleri (%). Grafikteki model koyu yazılır ve bandı eklenir."""
   yaz = lambda v: tr(v, 2) if np.isfinite(v) else "–"
   satirlar = [("Tahmin (%)", [ay_adi(i) for i in TAHMIN_NO], "baslik")]
   for m in MODELLER:
       satirlar.append((f"V26 {m} model", [yaz(v) for v in GELECEK[m]], "secili" if m == ad else ""))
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
   tahmin_tablosu(alt, ad)
 
 
for ad in MODELLER:
   slayt11_tahmin(ad)
V26 slayt 8 ve 11-12 · /