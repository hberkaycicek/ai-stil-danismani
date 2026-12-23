## 13. Performans Tablosu ve Grafik

Bütün tahminler walk-forward: her kohort, yalnız o gün bilinen veriyle tahmin edildi.


WF = {rol: walk_forward(p) for rol, p in MODELLER.items()}
OOT_K = [k for k in KOHORTLAR if k > val_kohort[-1]]


def performans(p, don):
    y, t = GERCEK[don].to_numpy(), p.reindex(don).to_numpy()
    yon, kor = trend_olc(y, t) if len(don) > 12 else (np.nan, np.nan)       # 6 kohortluk OOT'de trend ölçümü anlamlı değil
    return {"N": len(don), "WMAPE": wmape(y, t), "MAE_yp": np.abs(t - y).mean() * 100, "SAPMA_yp": (t - y).mean() * 100,
            "YUKSEK_TAHMIN": f"{int((t > y).sum())}/{len(don)}", "YON3": yon, "KOR3": kor, "SEVIYE_KOR": np.corrcoef(y, t)[0, 1] * 100}


satirlar = []
for rol, p in WF.items():
    ic = pd.Series(tahmin_et(hazirla(MODELLER[rol], d, bilgi_ayi(MODELLER[rol])), Y, OLGUN_NO, OLGUN_NO), index=OLGUN["DONEM_1"])
    satirlar.append({"MODEL": rol, "DÖNEM": "Eğitim içi uyum", **performans(ic, OLGUN["DONEM_1"].tolist())})
    satirlar.append({"MODEL": rol, "DÖNEM": "Validasyon 202210-202505", **performans(p, val_kohort)})
    satirlar.append({"MODEL": rol, "DÖNEM": "OOT 202506-202511", **performans(p, OOT_K)})
PERF = pd.DataFrame(satirlar)
PERF_FMT = {"WMAPE": "{:.1f}", "MAE_yp": "{:.2f}", "SAPMA_yp": "{:+.2f}", "YON3": "{:.0f}", "KOR3": "{:.0f}", "SEVIYE_KOR": "{:.0f}"}
display(PERF.style.format(PERF_FMT, decimal=",", na_rep="-").hide(axis="index"))

xk = lambda don: [pd.Period(str(k), "M").to_timestamp() for k in don]
fig, ax = plt.subplots(figsize=(16, 6))
ax.axvspan(*xk([OOT_K[0], 202512]), color=ARKA["OOT"])
ax.plot(xk(OLGUN["DONEM_1"]), OLGUN[HEDEF] * 100, color=RENK["GERCEK"], lw=2.6, marker="o", ms=4, label="Gerçekleşen 90_12")
for rol, p in WF.items():
    ax.plot(xk(p.index), p * 100, color=MRENK[rol], lw=1.8, marker="o", ms=3, label=f"{rol} (OOT WMAPE %{wmape(GERCEK[OOT_K].to_numpy(), p[OOT_K].to_numpy()):.1f})".replace(".", ","))
ax.yaxis.set_major_formatter(PCT_AX)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.text(xk([OOT_K[0]])[0], ax.get_ylim()[1] * 0.98, " OOT", va="top", fontweight="bold")
ax.set_title("Gerçekleşen ve walk-forward tahminler", loc="left", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper left", frameon=False)
plt.tight_layout()
plt.show()

detay = pd.DataFrame({"KOHORT": OOT_K, "GERCEK": GERCEK[OOT_K].to_numpy() * 100, **{rol: p[OOT_K].to_numpy() * 100 for rol, p in WF.items()}})
print("OOT kohort kohort (%)")
display(detay.style.format({k: "{:.2f}" for k in detay.columns[1:]}, decimal=",").hide(axis="index"))


## 14. Önceki Sürümlerle Kıyas

Hepsi aynı walk-forward kuralıyla. v15 modelleri geç başladığı için ancak ortak kohortlarda kıyaslanabilir.


    RAKIP = {
    "v21 (30_2 + KKB)": ([("ridge", ["30_2", KKB_KOL], 0.0)], 202101),
    "v15 Champion (30_4)": ([("ridge", ["30_4"], 0.5)], 202207),
    "v15 Challenger (60_4 + PD)": ([("ridge", ["60_4", "KALIBRE_PD_AGIRLIKLI"], 0.0)], 202307),
}
RAKIP["Eski Erken (20_2, 2. ay)"] = (ON_BAKIS, 202101)
RWF = {ad: walk_forward(p, bas) for ad, (p, bas) in RAKIP.items()}
ay_no = d.set_index("DONEM_1")["AY"]
RWF["Naif (son 6 olgun kohort ort.)"] = pd.Series({k: Y[egitim_satirlari(d, ay_no[k], 4)[-6:]].mean() for k in KOHORTLAR})
RWF["Naif (bütün geçmiş ort.)"] = pd.Series({k: Y[egitim_satirlari(d, ay_no[k], 4)].mean() for k in KOHORTLAR})

kiyas = []
for ad, p in {**{f"v16 {r}": q for r, q in WF.items()}, **RWF}.items():
    satir = {"MODEL": ad}
    for baslik, don in {"32 validasyon": val_kohort, "Son 25 (202311+)": [k for k in KOHORTLAR if k >= 202311], "Son 13 (202411+)": [k for k in KOHORTLAR if k >= 202411], "OOT 6": OOT_K}.items():
        tam = p.reindex(don).notna().all()
        satir[baslik] = wmape(GERCEK[don].to_numpy(), p[don].to_numpy()) if tam else np.nan
    satir["OOT sapma (yp)"] = (p[OOT_K] - GERCEK[OOT_K]).mean() * 100
    kiyas.append(satir)
KIYAS = pd.DataFrame(kiyas)
display(KIYAS.style.format({k: "{:.1f}" for k in KIYAS.columns[1:5]} | {"OOT sapma (yp)": "{:+.2f}"}, decimal=",", na_rep="-").hide(axis="index"))




## 15. İstatistiksel Testler

* **Diebold-Mariano (küçük örneklem düzeltmeli, HLN):** modelin hatası rakipten anlamlı küçük mü? p < 0,05 → evet.
* **Faiz katsayısı (HAC):** faiz etkisi sıfırdan farklı mı? Bir de yalnız 2023 faiz şokundan **önceki** kohortlarla bakılır.
* **Sapma ve Ljung-Box:** tahminler sistematik yüksek/düşük mü, hatalar birbirini izliyor mu?



from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

hac = lambda y, X, L=6: sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L})

def hln_dm(fark, h):
    """Diebold-Mariano + Harvey-Leybourne-Newbold küçük örneklem düzeltmesi; h = tahmin ufku (ay)."""
    n = len(fark)
    t = hac(fark, np.ones(n), L=h - 1).tvalues[0] * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return 2 * stats.t.sf(abs(t), n - 1)


RAKIP_B = {ad: bilgi_ayi(p) for ad, (p, _) in RAKIP.items()}
dm = []
for rol, p in WF.items():
    for ad, q in RWF.items():
        h = 12 - min(bilgi_ayi(MODELLER[rol]), RAKIP_B.get(ad, 4))
        don = [k for k in KOHORTLAR if np.isfinite(q.get(k, np.nan))]
        fark = (np.abs(q[don] - GERCEK[don]) - np.abs(p[don] - GERCEK[don])).to_numpy() * 100
        dm.append({"MODEL": rol, "RAKİP": ad, "N": len(don), "Hata kazancı (yp)": fark.mean(), "DM p": hln_dm(fark, h)})
DM = pd.DataFrame(dm).pivot(index="RAKİP", columns="MODEL", values=["Hata kazancı (yp)", "DM p"])
display(DM.style.format("{:.3f}", decimal=","))

faiz_test = []
for rol, parcalar in MODELLER.items():
    for tur, girdiler, c in parcalar:
        if tur == "faizli":
            for ad, veri in {"Tüm olgun kohortlar": OLGUN, "Yalnız 202306'ya kadar": OLGUN[OLGUN["DONEM_1"] <= 202306]}.items():
                b = bilgi_ayi(parcalar)
                m = hac(np.log(veri[HEDEF] / veri[ON(girdiler[0])]).to_numpy(), sm.add_constant(faiz_degisimi(veri["AY"], b)))
                faiz_test.append({"MODEL": rol, "ÖRNEKLEM": ad, "N": len(veri), "g (1 puan → % değişim)": m.params[1] * 100, "HAC p": m.pvalues[1], "R²": m.rsquared})
display(pd.DataFrame(faiz_test).style.format({"g (1 puan → % değişim)": "{:+.2f}", "HAC p": "{:.4f}", "R²": "{:.2f}"}, decimal=",").hide(axis="index"))

artik = []
for rol, p in WF.items():
    e = (p - GERCEK[p.index]).to_numpy() * 100
    artik.append({"MODEL": rol, "Ort. sapma (yp)": e.mean(), "Sapma p (HAC)": hac(e, np.ones(len(e))).pvalues[0], "Ljung-Box p (6)": acorr_ljungbox(e, lags=[6])["lb_pvalue"].iloc[0]})
display(pd.DataFrame(artik).style.format({"Ort. sapma (yp)": "{:+.3f}", "Sapma p (HAC)": "{:.3f}", "Ljung-Box p (6)": "{:.3f}"}, decimal=",").hide(axis="index"))



## 16. Veri Sızıntısı ve Aşırı Uyum Testleri

1. **Geleceği bozma:** Her tahminde o gün bilinmeyen her şey (olgunlaşmamış hedefler, henüz görülmemiş öncüller, sonraki faiz kararları) rastgele sayıyla değiştirilir. Tahmin değişirse sızıntı var demektir. Testin çalıştığını görmek için **bilerek sızıntılı** bir model de denenir.
2. **Hedef karıştırma:** Hedefler kohortlar arasında karıştırılır; model hâlâ iyi görünüyorsa ölçüm düzeni hatalıdır.
3. **Plasebo faiz:** Gerçek faiz yerine, aylık değişimleri karıştırılmış 200 sahte seri konur. Gerçek seri bunların çoğundan iyi değilse bulgu tesadüftür.
4. **Sahte öncül:** Yeni öncüllerin yerine, eski öncüllerden türetilmiş ve kendine özgü kısmı zamanda kaydırılmış sahteleri konur. Sahtelerle de aynı skor çıkıyorsa kazanç yalnız daha çok aday denemekten geliyordur.
5. **Zamanında seçim (nested):** Model seçimini de geçmişte yapsaydık ne olurdu? Her kohortta, yalnız o gün hatası bilinen kohortlara bakıp 4. ay adaylarının en iyisi seçilir.
6. **Duyarlılık:** Faiz penceresi, ceza ve eğitim başlangıcı değişince sonuç ne kadar oynuyor?


def gelecek_boz(veri, faiz, T, rng):
    veri, faiz = veri.copy(), faiz.copy()
    gec = (veri["HEDEF_ERISIM"] >= T).to_numpy()
    veri.loc[gec, HEDEF] = rng.uniform(0.001, 0.2, gec.sum())
    for kolon, m in KOLON_AYI.items():
        gec = (veri["AY"] + m >= T).to_numpy()
        veri.loc[gec, kolon] = rng.uniform(0.001, 0.2, gec.sum())
    faiz[faiz.index >= T] = rng.uniform(5, 90, (faiz.index >= T).sum())
    return veri, faiz


def sizinti_testi(parcalar, tekrar=10, **secenek):
    b, rng, fark = bilgi_ayi(parcalar), np.random.default_rng(16), []
    for k in KOHORTLAR:
        temiz = walk_forward(parcalar, kohortlar=[k], **secenek).iloc[0]
        for _ in range(tekrar):
            veri, faiz = gelecek_boz(d, FAIZ, ay_no[k] + b + 1, rng)
            fark.append(abs(temiz - walk_forward(parcalar, kohortlar=[k], veri=veri, faiz=faiz, **secenek).iloc[0]))
    return max(fark)


def sizintili_egitim(veri, kohort_ay, b, bas):
    """Bilerek yanlış: hedefi o gün henüz bilinmeyen kohortları da eğitime alır."""
    return np.flatnonzero(veri["HEDEF_KULLANILABILIR"] & (veri["AY"] < kohort_ay))


for rol, p in MODELLER.items():
    fark = sizinti_testi(p)
    print(f"{rol:9s} en büyük tahmin farkı: {fark:.1e} → {'TEMİZ' if fark < 1e-12 else 'SIZINTI'}")
print(f"Kontrol (bilerek sızıntılı Ana): {sizinti_testi(MODELLER['Ana'], egitim_sec=sizintili_egitim):.1e} → test sızıntıyı yakalıyor")

# Hedef karıştırma: hedefler kohortlar arasında karıştırılınca başarı kaybolmalı
def karisik(tohum, parcalar):
    veri = d.copy()
    veri.loc[olgun, HEDEF] = np.random.default_rng(tohum).permutation(veri.loc[olgun, HEDEF].to_numpy())
    return olc(walk_forward(parcalar, kohortlar=val_kohort, veri=veri))["WMAPE"]


for rol, p in MODELLER.items():
    k = [karisik(t, p) for t in range(100)]
    print(f"{rol:9s} hedef karıştırılınca WMAPE medyan %{np.median(k):.0f}, en iyi %{min(k):.0f} (gerçek veride %{olc(WF[rol])['WMAPE']:.1f})")


# Plasebo faiz
def sahte_faiz(tohum):
    rng, degisim = np.random.default_rng(tohum), np.diff(FAIZ.to_numpy())
    bloklar = [degisim[j:j + 12] for j in rng.integers(0, len(degisim) - 12, size=8)]
    seri = FAIZ.iloc[0] + np.cumsum(np.concatenate(bloklar)[:len(degisim)] * rng.choice([-1, 1]))
    return pd.Series(np.r_[FAIZ.iloc[0], seri], index=FAIZ.index)


def plasebo(tohum, parcalar):
    return olc(walk_forward(parcalar, kohortlar=val_kohort, faiz=sahte_faiz(tohum)))["WMAPE"]


for rol in ("Ana", "Erken"):
    sahte = np.array(Parallel(n_jobs=4)(delayed(plasebo)(t, MODELLER[rol]) for t in range(200)))
    gercek_w = olc(WF[rol])["WMAPE"]
    print(f"{rol:6s} gerçek faiz WMAPE %{gercek_w:.1f} | sahte seriler: medyan %{np.median(sahte):.1f}, en iyi %5 sınırı %{np.quantile(sahte, .05):.1f} | gerçekten iyi olan sahte seri: {int((sahte <= gercek_w).sum())}/200")

# Sahte öncül: 3. ayın yeni öncülleri (45_2, 20_3, 45_3) sahteyken tek girdili R + tek girdili F çiftlerinin en iyi SKOR'u
KOMSU = {"45_2": ["20_2", "30_2"], "20_3": ["20_2", "30_3"], "45_3": ["30_3", "60_3"]}
AY3 = [k for k in ONCU_KODLARI if oncul_ay(k) <= 3]


def en_iyi_3ay(tohum=None):
    veri, rng = d.copy(), np.random.default_rng(tohum)
    for kod, komsu in (KOMSU if tohum is not None else {}).items():
        L = np.log(d[[ON(kod), *map(ON, komsu)]].dropna())
        X = sm.add_constant(L.iloc[:, 1:])
        beklenen = X @ np.linalg.lstsq(X, L.iloc[:, 0], rcond=None)[0]
        kendine_ozgu = np.roll(L.iloc[:, 0] - beklenen, rng.integers(5, len(L) - 5)) * rng.choice([-1, 1])
        veri.loc[L.index, ON(kod)] = np.exp(beklenen + kendine_ozgu)
    R, F = ({k: walk_forward([(tur, [k], 0.3)], b=3, veri=veri, kohortlar=val_kohort) for k in AY3} for tur in ("ridge", "faizli"))
    return min(olc((R[i] + F[j]) / 2)["SKOR"] for i in AY3 for j in AY3 if 3 in (oncul_ay(i), oncul_ay(j)))


sahte = np.array(Parallel(n_jobs=4)(delayed(en_iyi_3ay)(t) for t in range(100)))
print(f"\nSahte öncül (3. ay): gerçek SKOR {en_iyi_3ay():.2f} | sahteler: medyan {np.median(sahte):.2f}, en iyi {sahte.min():.2f} | gerçeğe ulaşan: {int((sahte <= en_iyi_3ay()).sum())}/100")

# Zamanında seçim: 4. ay bilgisine kadar olan adaylar arasından, her kohortta o gün hatası bilinen geçmişe göre en iyisi
def zamaninda_sec(havuz):
    aday = havuz["ADAY"].tolist()
    hata = pd.DataFrame({a: ADAY_TAHMIN[a] for a in aday}).sub(GERCEK[KOHORTLAR], axis=0).abs()
    sira_bilgi, kayit = havuz.set_index("ADAY")[["GIRDI_N", "PARCA_N"]], {"en düşük hata": {}, "sadelik kuralı": {}}
    for sira, k in enumerate(KOHORTLAR):
        bilinen = KOHORTLAR[:max(sira - 7, 0)]                    # hedefi T = kohort + 5 anında bilinen kohortlar
        if len(bilinen) >= 9:
            w = hata.loc[bilinen].sum() / GERCEK[bilinen].sum() * 100
            yakin = sira_bilgi.assign(W=w)[w <= w.min() + 1].sort_values(["GIRDI_N", "PARCA_N", "W"])
            for kural, secilen_aday in zip(kayit, (w.idxmin(), yakin.index[0])):
                kayit[kural][k] = ADAY_TAHMIN[secilen_aday][k]
    return kayit


ay4 = ADAY[ADAY["BILGI_AY"] <= 4]
zaman = {f"{ad}, {kural}": pd.Series(v) for ad, havuz in {"Eski 10 öncül": ay4[ay4["YENI"] == 0], "Bütün 18 öncül": ay4}.items() for kural, v in zamaninda_sec(havuz).items()}
don = list(next(iter(zaman.values())).index)
kisa = lambda p, z: f"%{wmape(GERCEK[z].to_numpy(), p.reindex(z).to_numpy()):.1f}"
print(f"\nZamanında seçim ({don[0]}-{don[-1]}, {len(don)} kohort)")
for ad, p in {**zaman, "Ana (sabit)": WF["Ana"], "Erken (sabit)": WF["Erken"], "v21": RWF["v21 (30_2 + KKB)"], "Naif (son 6)": RWF["Naif (son 6 olgun kohort ort.)"]}.items():
    print(f"  {ad:32s} WMAPE {kisa(p, don)} | OOT {kisa(p, OOT_K)}")

# Duyarlılık
def ozet_satir(ad, p):
    s = olc(p)
    return {"DENEME": ad, "WMAPE": s["WMAPE"], "EN_KOTU": s["EN_KOTU"], "YON3": s["YON3"], "KOR3": s["KOR3"], "OOT": s["OOT"]}


duyarli = []
for rol, parcalar in MODELLER.items():
    duyarli.append(ozet_satir(f"{rol}: seçilen", WF[rol]))
    for carpan in (0.5, 2):
        duyarli.append(ozet_satir(f"{rol}: ceza x{carpan}", walk_forward([(t, g, c * carpan) for t, g, c in parcalar])))
    if rol != "Makrosuz":
        for pencere in ((6,), (9,), (12,), (6, 12)):
            CONFIG["FAIZ_PENCERE"] = pencere
            duyarli.append(ozet_satir(f"{rol}: faiz penceresi {pencere}", walk_forward(parcalar)))
        CONFIG["FAIZ_PENCERE"] = (9, 12)
    p = walk_forward(parcalar, bas=202103)
    duyarli.append(ozet_satir(f"{rol}: eğitim 2021-03'ten", p))
display(pd.DataFrame(duyarli).style.format({k: "{:.1f}" for k in ["WMAPE", "EN_KOTU", "YON3", "KOR3", "OOT"]}, decimal=",").hide(axis="index"))

# Parça dengesi: iki parça ne kadar zıt yanılıyor? (ortalama sapma, %)
denge = []
for rol in ("Ana", "Erken"):
    b = bilgi_ayi(MODELLER[rol])
    for ad, p in {**{f"{tur} {g[0]}": walk_forward([(tur, g, c)], b=b) for tur, g, c in MODELLER[rol]}, "model": WF[rol]}.items():
        goreli = (p / GERCEK[p.index] - 1) * 100
        denge.append({"MODEL": rol, "PARÇA": ad, **{pen: goreli.loc[a:z].mean() for pen, (a, z) in {**CONFIG["PENCERELER"], "OOT": CONFIG["OOT_ARALIK"]}.items()}})
print("Parçaların ortalama sapması (%)")
display(pd.DataFrame(denge).style.format({k: "{:+.0f}" for k in [*CONFIG["PENCERELER"], "OOT"]}).hide(axis="index"))


**Testlerin okunması**

* **Sızıntı yok.** Faiz bulgusu tesadüf görünmüyor: 200 sahte faiz serisinin hiçbiri gerçeği geçemedi.
* **Yeni öncüller gerçek bilgi taşıyor** (3. ayda): sahteleriyle aynı arama yapılınca Erken'in skoruna ulaşılamıyor.
* **Zamanında seçim uyarısı:** Seçimi 2024 başında, elde yalnız 9-15 kohort varken yapsaydık yeni öncüllerle hata artardı (%6,7 yerine %12,2). Sebep: 45+ öncüllerin 90+'ya dönüşümü 2024'te düştü. Bu yüzden model her ay yeniden seçilmemeli; seçilen model sabit kalmalı, yalnız katsayıları güncellenmeli.
* **Beklenen canlı hata:** Validasyondaki %4,7-4,8 iyimserdir. Olağan dönemde **%6-8**, ani sıçramada veya aralık dışı öncüllerde daha yüksek hata beklenmeli.
* **Erken'in zayıf yanı:** 2024 sonundan beri 45_3 parçası yüksek, 20_3 parçası düşük kalıyor; ortalama doğru çıkıyor. İki parçanın sapması aynı yöne dönerse hata hızla büyür; aylık izlenmeli.
* **DM testi:** Ana ve Erken'in v21'e üstünlüğü kanıtlı (p = 0,003 ve 0,005). Yeni Erken'in eski Erken'e üstünlüğü de kanıtlı (p = 0,007), ama kazancın bir kısmı 1 ay fazla beklemekten geliyor. Son 6 kohort ortalamasına karşı sınırda (p = 0,07-0,08). v15 modellerine üstünlük kanıtlı değil; ortak dönem kısa. Modeller aynı dönemde seçildiği için bu p değerleri iyimserdir.
* **Makrosuz:** hataları birbirini izliyor (Ljung-Box p < 0,01): 2023'te düşük, 2024'te yüksek kaldı. Faizi görmemenin bedeli budur.


## 17. Makro Yorum

* **Faizin seviyesi değil, değişimi önemli.** Olası açıklama: faiz hızla artınca kart borcunu çevirmek pahalılaşıyor, geciken müşteri zor toparlanıyor; faiz yüksek ama sabitse müşteri zamanla uyum sağlıyor.
* **Bugün:** Politika faizi iniyor, dönüşüm oranı bu yüzden düşük (30_4'ün yaklaşık %80'i). İniş yavaşladığı için bu destek azalıyor.
* **Denenip alınmayanlar** (defter dışında): TÜFE, dolar kuru, işsizlik, büyüme ve faiz seviyesi. Walk-forward'da hatayı düşürmediler.
* **Kart faizi de denendi** (TCMB azami akdi faiz, defter dışında): Hatayı düşürüyor, ama politika faiziyle neredeyse aynı bilgiyi taşıyor (değişimlerin korelasyonu 0,97) ve iki modelde de daha zayıf. Validasyon / OOT WMAPE: Ana'da %6,2 / %5,0 (politika faiziyle %4,7 / %4,7), Erken'de %5,7 / %4,5 (politika faiziyle %4,8 / %4,0). Kart faizi Kasım 2024'ten beri üç kademeli; denemede orta kademe kullanıldı. İki faizin 2025-12 ve sonrası tahminleri en fazla 0,02 puan ayrışıyor. Bu seri yasal tavandır, bankanın uyguladığı faiz değildir.
* **Gecikme merdiveni** (45+/30+ gibi oranlar): faizle birlikte yükselip iniyor, yani faiz etkisi müşteri verisinde de görünüyor. Ama faizin yerini tutmadı: bu oranlarla skoru görevdeki Makrosuz'u geçen adayların hepsi OOT vetosuna takıldı (en iyisi %7,8, görevdeki %6,4).
* **Yapılandırma kararı (BDDK, 17.12.2026, no. 11619):** 48 aya kadar yapılandırma, 3 aylık başvuru süresi ([kaynak](https://www.alomaliye.com/2026/12/18/kredi-karti-ve-ihtiyac-kredisi-borclarina-48-aya-kadar-yapilandirma/)). 2026 ortası kohortların 90+'ya geçişini azaltabilir; modelde yoktur, tahminler bu yönde yüksek kalabilir.
* Politika faizi bir göstergedir; ilişki **neden-sonuç kanıtı değildir**. 2021-2025'te yalnız iki faiz artış dönemi var.



## 18. Gelecek Tahmini

Final modeller bugün bilinen 59 olgun kohortla eğitildi. **Bant**, walk-forward'daki göreli hataların %10-%90 aralığıdır: geçmişte 5 kohorttan 4'ü bu aralıkta kaldı, canlıda daha fazlası dışarı çıkabilir. Bant geçmişte de zamanında kurulsaydı Ana ve Erken'de kohortların %80-90'ını, Makrosuz'da yalnız %55-65'ini kapsardı; **Makrosuz'un bandı gerçekte daha geniş düşünülmeli**. **Biriken**, henüz 12 ayı dolmamış kohortta bugüne kadar oluşan 90+ oranıdır; **90_6 teşhisi** = 90_6 / son 13 olgun kohortun ortalama 90_6/90_12 oranı. İkisi de modele ve seçime girmez, yalnız kontrol içindir. **Aralık dışı**: öncül, eğitimde hiç görülmemiş kadar yüksek; o tahmin daha belirsizdir. **2. ay ön bakış**: 3. ayı dolmamış en yeni kohort için eski Erken modelinin (`½R(20_2) + ½F(20_2)`) tahmini; resmî üç modelden biri değildir.


GELECEK_NO = np.flatnonzero((d["HEDEF_ERISIM"] >= BILGI) & (d["AY"] < BILGI))
GELECEK = d.iloc[GELECEK_NO]
biriken = tum.set_index(tum["DONEM_1"].astype(int))[HEDEF].astype(float)
TAHMIN = pd.DataFrame({"KOHORT": GELECEK["DONEM_1"], "GOZLENEN_AY": GELECEK["GOZLENEN_AY"], "BIRIKEN": biriken.reindex(GELECEK["DONEM_1"]).to_numpy() * 100})
k90_6 = next(k for k in K90 if kisa_ad(k) == "90_6")
son13 = OLGUN.tail(13)
TAHMIN["90_6 TESHISI"] = GELECEK[k90_6].to_numpy() / (son13[k90_6] / son13[HEDEF]).mean() * 100
for rol, parcalar in MODELLER.items():
    p = tahmin_et(hazirla(parcalar, d, bilgi_ayi(parcalar)), Y, OLGUN_NO, GELECEK_NO)
    oran_ = (GERCEK[WF[rol].index] / WF[rol]).quantile([0.1, 0.9]).to_numpy()
    TAHMIN[rol] = p * 100
    TAHMIN[f"{rol} bant"] = [f"{v * oran_[0]:.2f}-{v * oran_[1]:.2f}".replace(".", ",") if np.isfinite(v) else "-" for v in p * 100]
    ust = OLGUN[[ON(g) for _, gs, _ in parcalar for g in gs]].max()
    disi = (GELECEK[ust.index] > ust).any(axis=1).to_numpy() & np.isfinite(p)
    TAHMIN[f"{rol} aralık dışı"] = np.where(disi, "evet", "")
on_bakis = tahmin_et(hazirla(ON_BAKIS, d, 2), Y, OLGUN_NO, GELECEK_NO) * 100
TAHMIN["2. ay ön bakış"] = np.where(TAHMIN["Erken"].isna(), on_bakis, np.nan)
TAHMIN = TAHMIN.dropna(subset=[*MODELLER, "2. ay ön bakış"], how="all")
display(TAHMIN.style.format({k: "{:.2f}" for k in ["BIRIKEN", "90_6 TESHISI", *MODELLER, "2. ay ön bakış"]}, decimal=",", na_rep="-").hide(axis="index"))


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

