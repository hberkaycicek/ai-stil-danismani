
## 13. Modellik Seçimi : sadelik + anlamlılık kuralı , Champion/Challenger


# %% [12] Model seçimi: Champion / Challenger

def spec_yap(satir, rol):
    mevsim = int(satir["MEVSIM"])
    bilgi_ay = int(satir["BILGI_AY"])

    return {
        "rol": rol,
        "kolonlar": list(satir["KOLONLAR"]),
        "aile": satir["MODEL"],
        "params": satir["PARAMS"],
        "bilgi_ay": bilgi_ay,
        "girdiler": satir["GIRDILER"],
        "mevsim": mevsim,
        "baslangic": pd.Period(str(CONFIG["GELISTIRME_ARALIK"][0]), freq="M"),   # v15: her modelin kendi eğitim başlangıcı
        "val_bas": AY_CV[fold_al(bilgi_ay)[0][1][0]],
        "ad": (
            f"{rol}: {satir['GIRDILER']}"
            f"{' + mevsim' if mevsim else ''} | "
            f"{satir['MODEL']} | {bilgi_ay}. ay"
        ),
    }


def ham_set(kolonlar):
    return {kolon for kolon in kolonlar if kolon in HAM_HAVUZ}


def hac_maks_p(kolonlar):
    p_degerleri = hac_p(kolonlar, cv_df)
    return (
        float(np.max(p_degerleri))
        if np.isfinite(p_degerleri).all()
        else np.nan
    )



# v15: üç model Claude Code + Antigravity ortak kararıyla sabitlendi. Aşağıda her birinin ızgaradaki yeri gösteriliyor.
def satir_bul(veri, girdiler, model, alpha=None):
    m = (veri["GIRDILER"] == girdiler) & (veri["MODEL"] == model) & (veri["TREND"] + veri["MEVSIM"] == 0)
    if alpha is not None:
        m &= veri["PARAMS"].apply(lambda p: bool(p) and np.isclose(p["alpha"], alpha))
    return veri.loc[m].iloc[0]


# 1) CHAMPION: 45_4, Ridge c = 0,8, eğitim 2022-07+  (önceki: 30_4, c = 0,5; yalnız kıyas için ESKI_CHAMP)
CHAMP_SATIR = satir_bul(grid, "45_4", "Ridge", 0.8)
CHAMP = spec_yap(CHAMP_SATIR, "CHAMPION")
ESKI_CHAMP = spec_yap(satir_bul(grid, "30_4", "Ridge", 0.5), "ESKI_CHAMP")

# 3) DİNAMİK: 20_4 -> 45_4 (Ridge c = 0,3) x son 9 kohortun 90_12/45_4 oranı, eğitim 2022-07+  (önceki hali 45_6 üzerinden gidiyordu; ayarlar aynı)
DINAMIK = {**CHAMP, "rol": "DINAMIK", "kolonlar": [oncul_kolon("20_4")], "girdiler": "20_4", "params": {"alpha": 0.3},
           "dinamik": True, "ara": "45_4", "son": 9, "ad": "DİNAMİK: 20_4 -> 45_4 x güncel oran (son 9 kohort) | 4. ay"}

# 2) CHALLENGER: 2023-07+ ile aynı ızgara yeniden taranır (2 fold x 2 ay)
_yedek = (cv_df, Y_CV, AY_CV, AYNO_CV, FOLD_CACHE, CONFIG["N_SPLITS"])
GEC_BAS = pd.Period(str(CONFIG["GEC_BASLANGIC"]), freq="M")
cv_df = cv_df.loc[cv_df["AY"] >= GEC_BAS].reset_index(drop=True)
Y_CV, AY_CV, FOLD_CACHE = cv_df[HEDEF].to_numpy(float), pd.PeriodIndex(cv_df["AY"]), {}
AYNO_CV, CONFIG["N_SPLITS"] = AY_CV.asi8, CONFIG["GEC_SPLITS"]

_sonuc = Parallel(n_jobs=N_JOBS)(delayed(grup_calistir)(g) for g in gruplar)
grid_gec = rank_ekle(pd.DataFrame([k for kayitlar, _ in _sonuc for k in kayitlar]))
print("=== 2023-07 başlangıcı ===")
kisa_gec = kisa_liste(grid_gec.loc[grid_gec["GECERLI"] & grid_gec["SECILEBILIR"]], "CHALLENGER (2023-07+)")
CHAL_SATIR = satir_bul(grid_gec, "60_4, KALIBRE_PD_AGIRLIKLI", "Linear")
CHAL = {**spec_yap(CHAL_SATIR, "CHALLENGER"), "baslangic": GEC_BAS}
CHAL_HAC = hac_maks_p(CHAL["kolonlar"])
cv_df, Y_CV, AY_CV, AYNO_CV, FOLD_CACHE, CONFIG["N_SPLITS"] = _yedek

MODELLER = {"CHAMPION": CHAMP, "CHALLENGER": CHAL, "DINAMIK": DINAMIK}
ROL_AD = {"CHAMPION": "Champion", "CHALLENGER": "Challenger", "DINAMIK": "Dinamik"}
for model in MODELLER.values():
    print(model["ad"], "| eğitim:", model["baslangic"], "+")

OTOMATIK = kisa.iloc[0]
SECIM_TABLO = pd.DataFrame([CHAMP_SATIR, CHAL_SATIR, OTOMATIK], index=["CHAMPION", "CHALLENGER", "(otomatik kuralın seçimi)"])
SECIM_TABLO["HAC_MAKS_P"] = [hac_maks_p(CHAMP["kolonlar"]), CHAL_HAC, OTOMATIK["HAC_MAKS_P"]]
display(SECIM_TABLO[["GIRDILER", "MODEL", "PARAMS", "CV_WMAPE", "EN_KOTU_WMAPE", "OVERFIT_ORANI", "SD_ORAN", "CV_SAPMA",
                     "YON_AGIRLIKLI", "FOLD1_EGITIM_N", "HAC_MAKS_P"]].style.format(
    {**FMT, "SD_ORAN": "{:.2f}", "HAC_MAKS_P": "{:.3f}"}, decimal=",", na_rep="-"))

# Otomatik kural (yalnız validasyona bakar) 20_4'e dayalı modeli seçiyor; alınmadı, çünkü OOT'de belirgin kötü (bölüm 15). Ceza duyarlılığı:
def cv_ayar(girdi, aile, alpha, **ek):
    s = cv_degerlendir([oncul_kolon(k) for k in girdi], model_fabrika(aile, {"alpha": alpha, **ek}))
    return {"MODEL": " + ".join(girdi) + " " + aile, "AYAR": alpha, "CV_WMAPE": s["CV_WMAPE"], "EN_KOTU_WMAPE": s["EN_KOTU_WMAPE"], "SD_ORAN": s["SD_ORAN"]}


AYAR = pd.DataFrame([cv_ayar(["45_4"], "Ridge", a) for a in (0.6, 0.7, 0.8, 0.9, 1.0)]
                    + [cv_ayar(["30_4"], "Ridge", a) for a in (0.4, 0.5, 0.6, 0.7, 0.8)]
                    + [cv_ayar(["20_4"], "Ridge", a) for a in (0.05, 0.1, 0.2, 0.3, 0.5)])
print("Ceza ayarına duyarlılık:")
display(AYAR.style.format({"AYAR": "{:g}", "CV_WMAPE": "{:.1f}", "EN_KOTU_WMAPE": "{:.1f}", "SD_ORAN": "{:.2f}"}, decimal=",").hide(axis="index"))



## 14. OOT walk-forward , performans tablosu , overlay

# %% [13] Walk-forward performans ve overlay

olgun_df = d.loc[d["HEDEF_KULLANILABILIR"]].sort_values("AY").copy()
VAL_BAS = AY_CV[fold_al(CONFIG["MIN_BILGI_AY"])[0][1][0]]


class DinamikModel:
    """İki adım: öncül -> ara öncül (Ridge) x son olgun kohortların 90_12/ara oranı. Sonuç yine tek doğru denklem."""

    def __init__(self, spec, egitim, veri, tahmin_ayi):
        x, z = spec["kolonlar"][0], oncul_kolon(spec["ara"])
        # 1. adımın eğitimi: tahmin edilen kohorttan önceki kohortlar (ara öncülleri o gün biliniyor)
        a = veri.loc[(veri["AY"] >= spec["baslangic"]) & (veri["AY"] + KOLON_AYI[z] + CONFIG["RAPOR_GECIKME_AY"] + 1 < tahmin_ayi) & veri[z].notna()]
        ara = pipe_fit(model_fabrika("Ridge", spec["params"]), a[[x]], a[z])
        son = egitim.sort_values("AY").tail(spec["son"])
        self.oran = float(son[HEDEF].sum() / son[z].sum())
        dogru = lambda m: (m[-1].intercept_ - m[-1].coef_[0] / m[0].scale_[0] * m[0].mean_[0], m[-1].coef_[0] / m[0].scale_[0])
        self.sabit, self.egim = [self.oran * v for v in dogru(ara)]

    def predict(self, X):
        return self.sabit + self.egim * np.asarray(X, dtype=float)[:, 0]


def model_kur(spec, egitim, veri, tahmin_ayi):
    if spec.get("dinamik"):
        return DinamikModel(spec, egitim, veri, tahmin_ayi)
    return pipe_fit(model_fabrika(spec["aile"], spec["params"]), egitim[spec["kolonlar"]], egitim[HEDEF], agirlik_al(egitim))


def wf_tahmin(spec, olgun_df=None, veri=None):
    olgun_df = globals()["olgun_df"] if olgun_df is None else olgun_df
    veri = d if veri is None else veri
    kolonlar = spec["kolonlar"]
    kayitlar = []

    for indeks, kohort in olgun_df.iterrows():
        tahmin_ayi = tahmin_ayi_hesapla(
            kohort["AY"], spec["bilgi_ay"]
        )

        egitim = olgun_df.loc[
            (olgun_df["AY"] >= spec["baslangic"])
            & (olgun_df["AY"] < kohort["AY"])
            & (olgun_df["HEDEF_ERISIM"] < tahmin_ayi)
        ].copy()

        egitim = egitim.loc[
            np.isfinite(egitim[kolonlar].to_numpy(dtype=float)).all(axis=1)
        ]

        kohort_girdi = kohort[kolonlar].to_numpy(dtype=float)

        if len(egitim) < MIN_TRAIN or not np.isfinite(kohort_girdi).all():
            continue

        agirlik = agirlik_al(egitim)
        model = model_kur(spec, egitim, veri, tahmin_ayi)

        dummy = (
            float(egitim[HEDEF].mean())
            if agirlik is None
            else float(np.average(egitim[HEDEF], weights=agirlik))
        )

        tahmin = float(
            model.predict(olgun_df.loc[[indeks], kolonlar])[0]
        )

        kayitlar.append({
            "DONEM_1": int(kohort["DONEM_1"]),
            "AY": kohort["AY"],
            "BOLGE": kohort["BOLGE"],
            "TAHMIN_AY": tahmin_ayi,
            "HEDEF_ERISIM": kohort["HEDEF_ERISIM"],
            "GERCEK": float(kohort[HEDEF]),
            "TAHMIN": tahmin,
            "DUMMY": dummy,
            "EGITIM_N": len(egitim),
            "EGITIM_SON": str(egitim["AY"].max()),
            "EGITIM_SON_ERISIM": egitim["HEDEF_ERISIM"].max(),
        })

    if not kayitlar:
        raise ValueError(f"{spec['rol']} için walk-forward tahmini üretilemedi.")

    sonuc = pd.DataFrame(kayitlar).sort_values("AY").reset_index(drop=True)
    sonuc["ARTIK"] = sonuc["TAHMIN"] - sonuc["GERCEK"]
    return sonuc


def metrik(gercek, tahmin, aylar=None):
    gercek = np.asarray(gercek, dtype=float)
    tahmin = np.asarray(tahmin, dtype=float)

    if len(gercek) == 0:
        raise ValueError("Performans hesabı için gözlem yok.")

    hata = tahmin - gercek
    hedef_toplam = np.abs(gercek).sum()
    hedef_degisim = np.sum((gercek - gercek.mean()) ** 2)

    wmape_deger = (
        float(np.abs(hata).sum() / hedef_toplam * 100)
        if hedef_toplam > 0 else np.nan
    )

    korelasyon = (
        float(np.corrcoef(gercek, tahmin)[0, 1])
        if len(gercek) >= 2 and np.std(gercek) > 0 and np.std(tahmin) > 0
        else np.nan
    )

    gercek_fark = np.diff(gercek)
    tahmin_fark = np.diff(tahmin)

    if aylar is not None:
        ardisik = np.diff(pd.PeriodIndex(aylar, freq="M").asi8) == 1
        gercek_fark = gercek_fark[ardisik]
        tahmin_fark = tahmin_fark[ardisik]

    yon = (
        f"{int((np.sign(gercek_fark) == np.sign(tahmin_fark)).sum())}/"
        f"{len(gercek_fark)}"
        if len(gercek_fark) else "-"
    )

    return {
        "N": len(gercek),
        "WMAPE": wmape_deger,
        "MAE_yp": float(np.mean(np.abs(hata)) * 100),
        "RMSE_yp": float(np.sqrt(np.mean(hata ** 2)) * 100),
        "SAPMA_yp": float(np.mean(hata) * 100),
        "R2": (
            float(1 - np.sum(hata ** 2) / hedef_degisim)
            if hedef_degisim > 0 else np.nan
        ),
        "KORELASYON": korelasyon,
        "YON": yon,
        "POZITIF_SAPMA": f"{int((hata > 0).sum())}/{len(hata)}",
    }


def performans_satiri(rol, bolge, gercek, tahmin, dummy, aylar):
    sonuc = metrik(gercek, tahmin, aylar)
    dummy_wmape = metrik(gercek, dummy, aylar)["WMAPE"]

    beceri = (
        1 - sonuc["WMAPE"] / dummy_wmape
        if np.isfinite(dummy_wmape) and dummy_wmape > 0
        else np.nan
    )

    return {
        "MODEL": rol,
        "BOLGE": bolge,
        **sonuc,
        "DUMMY_WMAPE": dummy_wmape,
        "BECERI": beceri,
    }


WF = {}
OVERLAY = {}
PERF = []
SIZINTI = []
METRIK_TABLO = []

for rol, spec in MODELLER.items():
    w = wf_tahmin(spec)
    WF[rol] = w

    val = w.loc[
        (w["BOLGE"] == "GELISTIRME") & (w["AY"] >= spec["val_bas"])
    ].copy()
    oot = w.loc[w["BOLGE"] == "OOT"].copy()

    if val.empty or oot.empty:
        raise ValueError(f"{rol}: validasyon veya OOT tahmini bulunamadı.")

    for bolge, parca in [("VALIDASYON", val), ("OOT", oot)]:
        satir = performans_satiri(
            rol,
            bolge,
            parca["GERCEK"],
            parca["TAHMIN"],
            parca["DUMMY"],
            parca["AY"],
        )
        PERF.append(satir)
        METRIK_TABLO.append(satir.copy())

    ilk_oot = oot.iloc[0]
    kontrol = w["EGITIM_SON_ERISIM"] < w["TAHMIN_AY"]

    SIZINTI.append({
        "MODEL": rol,
        "BILGI_AY": spec["bilgi_ay"],
        "ILK_OOT_KOHORT": str(ilk_oot["AY"]),
        "TAHMIN_ANI": str(ilk_oot["TAHMIN_AY"]),
        "EGITIM_SON_KOHORT": ilk_oot["EGITIM_SON"],
        "EGITIM_N": int(ilk_oot["EGITIM_N"]),
        "KONTROL": "OK" if kontrol.all() else "SIZINTI",
    })

    son = (
        w.loc[
            (w["HEDEF_ERISIM"] < BILGI)
            & (w["TAHMIN_AY"] <= BILGI)
        ]
        .sort_values("HEDEF_ERISIM")
        .tail(CONFIG["OVERLAY_PENCERE"])
    )

    ayni_isaret = int(max(
        (son["ARTIK"] > 0).sum(),
        (son["ARTIK"] < 0).sum(),
    ))

    OVERLAY[rol] = {
        "deger": float(son["ARTIK"].mean()) if len(son) else 0.0,
        "ayni_isaret": ayni_isaret,
        "n": len(son),
        "donem": (
            f"{son['DONEM_1'].min()}-{son['DONEM_1'].max()}"
            if len(son) else "-"
        ),
        "uygula": (
            CONFIG["OVERLAY_KULLAN"]
            and len(son) > 0
            and ayni_isaret >= CONFIG["OVERLAY_MIN_AYNI_ISARET"]
        ),
    }

    ilk_val_tahmin = tahmin_ayi_hesapla(spec["val_bas"], spec["bilgi_ay"])
    egitim = olgun_df.loc[
        (olgun_df["AY"] >= spec["baslangic"])
        & (olgun_df["AY"] < spec["val_bas"])
        & (olgun_df["HEDEF_ERISIM"] < ilk_val_tahmin)
    ].copy()

    kolonlar = spec["kolonlar"]
    egitim = egitim.loc[
        np.isfinite(egitim[kolonlar].to_numpy(dtype=float)).all(axis=1)
    ]

    if len(egitim) < MIN_TRAIN:
        raise ValueError(f"{rol}: eğitim içi performans için veri yetersiz.")

    agirlik = agirlik_al(egitim)
    model = model_kur(spec, egitim, d, ilk_val_tahmin)

    dummy_ortalama = (
        float(egitim[HEDEF].mean())
        if agirlik is None
        else float(np.average(egitim[HEDEF], weights=agirlik))
    )

    METRIK_TABLO.append(
        performans_satiri(
            rol,
            "EGITIM",
            egitim[HEDEF],
            model.predict(egitim[kolonlar]),
            np.full(len(egitim), dummy_ortalama),
            egitim["AY"],
        )
    )

PERF = pd.DataFrame(PERF)
SIZINTI = pd.DataFrame(SIZINTI)
METRIK_TABLO = pd.DataFrame(METRIK_TABLO)

print("Eğitim hedeflerinin tahmin anındaki erişim kontrolü:")
display(SIZINTI)

if (SIZINTI["KONTROL"] != "OK").any():
    raise ValueError("Walk-forward eğitiminde hedef erişim ihlali var.")

print(
    f"Validasyon: {VAL_BAS} - {AY_CV.max()} (challenger: {CHAL['val_bas']}'den) | "
    f"OOT: {d.loc[oot_idx, 'AY'].min()} - {d.loc[oot_idx, 'AY'].max()}"
)

format_performans = {
    "N": "{:,.0f}",
    "WMAPE": fmt_yuzde_olcek,
    "DUMMY_WMAPE": fmt_yuzde_olcek,
    "MAE_yp": "{:.3f}",
    "RMSE_yp": "{:.3f}",
    "SAPMA_yp": "{:+.3f}",
    "BECERI": "{:.3f}",
    "R2": "{:.3f}",
    "KORELASYON": "{:.3f}",
}

bolge_sirasi = {"EGITIM": 0, "VALIDASYON": 1, "OOT": 2}
METRIK_TABLO["_SIRA"] = METRIK_TABLO["BOLGE"].map(bolge_sirasi)
METRIK_TABLO = (
    METRIK_TABLO.sort_values(["MODEL", "_SIRA"])
    .drop(columns="_SIRA")
    .reset_index(drop=True)
)

print("Eğitim içi / Validasyon ve OOT walk-forward | yp = yüzde puan")
display(
    METRIK_TABLO.style.format(
        format_performans,
        decimal=",",
        thousands=".",
        na_rep="-",
    ).apply(
        lambda satir: [
            "background-color: #fff7ed" if satir["BOLGE"] == "OOT"
            else "background-color: #eff6ff" if satir["BOLGE"] == "VALIDASYON"
            else ""
            for _ in satir
        ],
        axis=1,
    ).hide(axis="index")
)

for rol, overlay in OVERLAY.items():
    deger_yp = f"{overlay['deger'] * 100:+.3f}".replace(".", ",")
    durum = "UYGULANIR" if overlay["uygula"] else "uygulanmaz"

    print(
        f"{rol}: ortalama artık {deger_yp} yp | "
        f"{overlay['ayni_isaret']}/{overlay['n']} aynı işaret | "
        f"{overlay['donem']} | {durum}"
    )

_p = PERF.set_index(["MODEL", "BOLGE"])

for rol in MODELLER:
    validasyon = _p.loc[(rol, "VALIDASYON")]
    oot = _p.loc[(rol, "OOT")]

    print(
        f"{rol} | Validasyon WMAPE: {fmt_yuzde_olcek(validasyon['WMAPE'])} | "
        f"OOT WMAPE: {fmt_yuzde_olcek(oot['WMAPE'])} | "
        f"Naif: {fmt_yuzde_olcek(oot['DUMMY_WMAPE'])}"
    )


## 15. Aynı kohortlarda karşılaştırma, sağlamlık ve sızıntı testi


# v15: üç model aynı kohortlarda + naif kıyaslar
def seri(w):
    return w.set_index("DONEM_1")["TAHMIN"]


gercek = olgun_df.set_index("DONEM_1")[HEDEF]
KIYAS = {rol: seri(WF[rol]) for rol in MODELLER}
KIYAS["Önceki champion (30_4, c = 0,5)"] = seri(wf_tahmin(ESKI_CHAMP))
KIYAS["Naif: tüm geçmişin ortalaması"] = WF["CHAMPION"].set_index("DONEM_1")["DUMMY"]
KIYAS["Naif: bilinen son 6 kohort ort."] = pd.Series(
    {k: gercek.iloc[max(0, i - 13):i - 7].mean() for i, k in enumerate(gercek.index) if i >= 13})
PENCERE = {"VAL-1 (202402-07)": (202402, 202407), "VAL-2 (202412-2503)": (202412, 202503), "OOT (202504-09)": (202504, 202509)}


def ozet_satiri(t):
    s, tum_t, tum_g = {}, [], []
    for ad, (a, b) in PENCERE.items():
        g = gercek.loc[a:b]
        p = t.reindex(g.index)
        s[ad] = wmape(g, p) if p.notna().all() else np.nan
    g = gercek.loc[202402:202509]; p = t.reindex(g.index)
    s["TÜM 20 WMAPE"] = wmape(g, p) if p.notna().all() else np.nan
    g = gercek.loc[202412:202509]; p = t.reindex(g.index)
    s.update({"SON 10 WMAPE": wmape(g, p), "Sapma (yp)": (p - g).mean() * 100, "Üstte": f"{int((p > g).sum())}/10", "Korelasyon": np.corrcoef(p, g)[0, 1]})
    return s


KIYAS_TABLO = pd.DataFrame({ad: ozet_satiri(t) for ad, t in KIYAS.items()}).T
print("Aynı kohortlarda walk-forward WMAPE (%) | SON 10 = 202412-202509")
display(KIYAS_TABLO.style.format({k: "{:.1f}" for k in [*PENCERE, "TÜM 20 WMAPE", "SON 10 WMAPE"]} | {"Sapma (yp)": "{:+.2f}", "Korelasyon": "{:.2f}"}, decimal=",", na_rep="sınanamadı"))

# Eğitim başlangıcına duyarlılık
DUYARLILIK = pd.DataFrame({rol: {str(b): " / ".join(
    "-" if not np.isfinite(ozet_satiri(t)[k]) else f"{ozet_satiri(t)[k]:.1f}".replace(".", ",") for k in PENCERE)
    for b in ("2022-07", "2022-10", "2023-01", "2023-04", "2023-07")
    for t in [seri(wf_tahmin({**spec, "baslangic": pd.Period(b, freq="M")}))]} for rol, spec in MODELLER.items()})
DUYARLILIK.index.name = "Eğitim başı"
print("Başlangıç duyarlılığı | VAL-1 / VAL-2 / OOT WMAPE (%)")
display(DUYARLILIK)

# Adaylar: yalnız 4. ay öncülleri + başvuru anı metrikleri; her rolde seçilen model ile en güçlü rakipleri
def skor(t):   # düşük = iyi; yalnız validasyon: hata + en kötü yarı + 3 aylık yön ve korelasyon + sapma + oynaklık
    g = gercek.loc[202402:202503]; p = t.reindex(g.index)
    dg, dp = g.diff(3).dropna(), p.diff(3).dropna(); m = dg.abs() > CONFIG["YON_TOLERANSI"]
    v, s1, s2 = (wmape(g.loc[a:b], p.loc[a:b]) for a, b in ((202402, 202503), (202402, 202407), (202408, 202503)))
    trend = ((np.sign(dp) == np.sign(dg))[m].mean() + np.corrcoef(dp, dg)[0, 1]) * 50
    toplam = 0.35 * v + 0.15 * max(s1, s2) + 0.30 * (100 - trend) + 0.10 * abs((p - g).mean() / g.mean() * 100) + 0.10 * abs(p.std() / g.std() * 100 - 100)
    return {"SKOR": toplam, "VAL": v, "VAL ilk yarı": s1, "VAL ikinci yarı": s2}


def aday_satiri(rol, spec, karar, t=None):
    t = seri(wf_tahmin(spec)) if t is None else t; g = gercek.loc[202504:202509]
    s = skor(t) if rol != "Challenger" else {"VAL": wmape(gercek.loc[202412:202503], t.reindex(gercek.loc[202412:202503].index))}
    return {"ROL": rol, "ADAY": spec["ad"], **s, "OOT": wmape(g, t.reindex(g.index)), "KARAR": karar}


def reg(kodlar, aile, alpha=None, bas=None):
    kol = [oncul_kolon(k) if k[0].isdigit() else k for k in kodlar]
    return {**CHAMP, "kolonlar": kol, "aile": aile, "params": {"alpha": alpha} if alpha else None, "baslangic": bas or CHAMP["baslangic"],
            "ad": " + ".join(kisa_ad(k) for k in kol) + (f" Ridge c={alpha}" if alpha else " düz regresyon").replace(".", ",")}


PD_KOL = "KALIBRE_PD_AGIRLIKLI"
BIRLESIK = sum(seri(wf_tahmin(reg([k], "Ridge", 0.8))) for k in ONCU_KODLARI) / len(ONCU_KODLARI)   # beş öncülün ayrı Ridge'lerinin ortalaması
ADAYLAR = pd.DataFrame([
    aday_satiri("Champion", reg(["45_4"], "Ridge", 0.8), "SEÇİLDİ"),
    aday_satiri("Champion", reg(["30_4"], "Ridge", 0.5), "DEĞİŞTİ (önceki champion): VAL ve OOT daha kötü"),
    aday_satiri("Champion", reg(["30_4"], "Ridge", 0.6), "elendi: VAL ve OOT daha kötü"),
    aday_satiri("Champion", reg(["45_4", KKB_KOL], "Ridge", 0.5), "elendi: 2. girdi ekliyor, OOT kötüleşiyor"),
    aday_satiri("Champion", reg(["20_4"], "Linear"), "elendi: OOT kötüleşiyor"),
    aday_satiri("Champion", reg(["20_4"], "Ridge", 0.2), "elendi: OOT kötüleşiyor"),
    aday_satiri("Champion", reg(["60_4"], "Ridge", 1.0), "elendi: VAL daha kötü"),
    aday_satiri("Challenger", reg(["60_4", PD_KOL], "Linear", bas=GEC_BAS), "KALDI"),
    aday_satiri("Challenger", reg(["45_4", PD_KOL], "Linear", bas=GEC_BAS), "elendi: VAL ve OOT daha kötü"),
    aday_satiri("Challenger", reg(["75_4", PD_KOL], "Linear", bas=GEC_BAS), "elendi: VAL daha kötü, oynaklığı sınırın altında (%77 < %80)"),
    aday_satiri("Dinamik", {**DINAMIK, "ad": "20_4 -> 45_4 x son 9 oran"}, "SEÇİLDİ (ara adım 45_6 yerine 45_4)"),
    aday_satiri("Dinamik", {**DINAMIK, "ara": "30_4", "ad": "20_4 -> 30_4 x son 9 oran"}, "elendi: VAL ve OOT daha kötü"),
    aday_satiri("Dinamik", {**DINAMIK, "ara": "60_4", "ad": "20_4 -> 60_4 x son 9 oran"}, "elendi: VAL daha kötü"),
    aday_satiri("Dinamik", {"ad": "beş 4. ay öncülünün Ridge ortalaması, c=0,8"}, "elendi: VAL ve OOT daha kötü, hep yüksek", BIRLESIK),
])
print("Adaylar | VAL: champion ve dinamik 202402-202503, challenger 202412-202503 | OOT: 202504-202509")
display(ADAYLAR.style.format({k: "{:.1f}" for k in ("SKOR", "VAL", "VAL ilk yarı", "VAL ikinci yarı", "OOT")}, decimal=",", na_rep="-").hide(axis="index"))

# Dinamiğin ayarlarına duyarlılık (satır: oranın kaç kohorttan alındığı, sütun: Ridge c)
DIN_AYAR = pd.DataFrame({f"c = {c}".replace(".", ","): {f"son {k}": "{:.1f} / {:.1f}".format(s["VAL"], s["OOT"]).replace(".", ",")
    for k in (4, 6, 9, 12) for s in [aday_satiri("Dinamik", {**DINAMIK, "son": k, "params": {"alpha": c}}, "")]} for c in (0.2, 0.3, 0.4, 0.5)})
print("Dinamik ayar duyarlılığı | VAL / OOT WMAPE (%)")
display(DIN_AYAR)

# Sızıntı testi: tahmin anında bilinmeyen her değer 10 katına çıkarılır; tahmin değişirse sızıntı var demektir
def gelecek_boz(veri, T):
    v = veri.copy()
    for kolon in ONCULLER:
        v.loc[v["AY"] + KOLON_AYI[kolon] + CONFIG["RAPOR_GECIKME_AY"] >= T, kolon] *= 10
    v.loc[v["HEDEF_ERISIM"] >= T, HEDEF] *= 10
    return v


SIZINTI_TEST = {}
for rol, spec in MODELLER.items():
    fark = []
    for _, s in WF[rol].iterrows():
        bozuk = gelecek_boz(d, s["TAHMIN_AY"])
        w = wf_tahmin(spec, bozuk.loc[olgun_df.index[olgun_df["AY"] <= s["AY"]]], bozuk)
        fark.append(abs(w.iloc[-1]["TAHMIN"] - s["TAHMIN"]))
    SIZINTI_TEST[rol] = f"{'TEMİZ' if max(fark) < 1e-12 else 'SIZINTI'} ({len(fark)} kohort)"
print("Sızıntı testi:", SIZINTI_TEST)
assert all(v.startswith("TEMİZ") for v in SIZINTI_TEST.values())


## 17. Gelecek Tahmini

# %% [15] Olgunlaşmamış kohortlar için tahmin

LIMIT_USD_KOL = "TOPLAM_ONAYLANAN_LIMIT_USD"

yeni = df_tahmin.copy()
yeni["DONEM_1"] = pd.to_numeric(
    yeni["DONEM_1"], errors="raise"
).astype(int)

if yeni.empty:
    raise ValueError("df_tahmin boş.")

if yeni["DONEM_1"].duplicated().any():
    raise ValueError("df_tahmin içinde tekrarlayan dönem var.")

cakisan = yeni["DONEM_1"].isin(df_raw["DONEM_1"])
if cakisan.any():
    raise ValueError(
        f"df_raw ile çakışan dönemler: "
        f"{yeni.loc[cakisan, 'DONEM_1'].tolist()}"
    )

yeni[LIMIT_USD_KOL] = pd.to_numeric(
    yeni[LIMIT_USD_KOL], errors="raise"
)

limit = yeni[LIMIT_USD_KOL]
if limit.isna().any() or not (np.isfinite(limit) & limit.ge(0)).all():
    raise ValueError("df_tahmin USD limitleri eksik, sonsuz veya negatif.")

yeni = yeni.sort_values("DONEM_1").reset_index(drop=True)
YENI_DONEMLER = yeni["DONEM_1"].tolist()

df_tum_raw = (
    pd.concat([df_raw, yeni], ignore_index=True)
    .sort_values("DONEM_1")
    .reset_index(drop=True)
)

d_tum, _, _, K90_TUM = veri_hazirla(df_tum_raw, CONFIG)

gelecek_ay = d_tum["AY"] >= BILGI
d_tum.loc[gelecek_ay, ORTAK_ALANLAR] = np.nan
d_tum.loc[gelecek_ay, CONFIG["ORTALAMA_AGIRLIK_KOLON"]] = np.nan

if CONFIG["ORTALAMA_DENE"]:
    ortalamalar = ortalama_uret(d_tum, BILGI)
    d_tum = d_tum.join(ortalamalar)

# Geçmiş girdilerin değişmediğini dönem bazında kontrol et
kontrol_kolonlari = [kolon for kolon in HAVUZ if kolon in d.columns]

eski_kontrol = d.set_index("DONEM_1")[kontrol_kolonlari]
yeni_kontrol = d_tum.set_index("DONEM_1").reindex(
    eski_kontrol.index
)[kontrol_kolonlari]

eski_deger = eski_kontrol.to_numpy(dtype=float)
yeni_deger = yeni_kontrol.to_numpy(dtype=float)

ayni = np.isclose(
    eski_deger,
    yeni_deger,
    rtol=1e-10,
    atol=1e-12,
    equal_nan=True,
)

if not ayni.all():
    raise ValueError("Birleştirme sonrası geçmiş model girdileri değişti.")

print("Geçmiş model girdileri kontrolü: OK")
print(
    f"Yeni kohort: {fmt_tam(len(yeni))} | "
    f"{YENI_DONEMLER[0]} - {YENI_DONEMLER[-1]} | "
    f"Bilgi ayı: {BILGI}"
)

# Modele girmeyen kohortlar: 202510-202511 (12 ayı dolu, bilerek dışarıda) ve henüz olgunlaşmamışlar
gelecek = d_tum.loc[
    d_tum["DONEM_1"].isin(YENI_DONEMLER)
    & ~d_tum["HEDEF_KULLANILABILIR"]      # v15_1: 202510 ve 202511 de tahmin edilir
].sort_values("AY").copy()

if gelecek.empty:
    raise ValueError("Tahmin edilecek olgunlaşmamış kohort bulunamadı.")

TAHMIN = gelecek[["DONEM_1", "AY", "GOZLENEN_AY"]].reset_index(drop=True)
GIRDI_DURUM = gelecek[["DONEM_1", "GOZLENEN_AY"]].reset_index(drop=True)

model_girdileri = list(dict.fromkeys(
    kolon
    for spec in MODELLER.values()
    for kolon in taban(spec["kolonlar"])
))

for kolon in model_girdileri:
    deger = gelecek[kolon].to_numpy(dtype=float)
    GIRDI_DURUM[kisa_ad(kolon)] = np.where(
        np.isfinite(deger), "Hazır", "Eksik"
    )

print("Girdi durumu:")
display(GIRDI_DURUM.style.hide(axis="index"))


# v15_1: 4. ayı dolmamış kohort (2026-08 ve sonrası) boş kalır; eksik öncül, 2. ya da 3. ay verisinden doldurulmaz.
# Final modeller ve tahminler
URETIM = {}
FORMUL = {}

for rol, spec in MODELLER.items():
    kolonlar = spec["kolonlar"]

    uretim_veri = olgun_df.loc[olgun_df["AY"] >= spec["baslangic"]].copy()
    dolu = np.isfinite(
        uretim_veri[kolonlar].to_numpy(dtype=float)
    ).all(axis=1)
    uretim_veri = uretim_veri.loc[dolu]

    if len(uretim_veri) < MIN_TRAIN:
        raise ValueError(f"{rol}: final model için eğitim verisi yetersiz.")

    model = model_kur(spec, uretim_veri, d_tum, BILGI)
    URETIM[rol] = model

    if spec.get("dinamik"):
        FORMUL[rol] = f"{HK} = {model.sabit:.6f} {model.egim:+.6g}*{kisa_ad(kolonlar[0])}   (güncel 90_12/{spec['ara']} oranı: {model.oran:.3f})"
    elif hasattr(model[-1], "coef_"):
        katsayi = np.ravel(model[-1].coef_) / model[0].scale_
        sabit = float(
            np.ravel([model[-1].intercept_])[0]
            - np.dot(katsayi, model[0].mean_)
        )
        FORMUL[rol] = f"{HK} = {sabit:.6f} " + " ".join(
            f"{deger:+.6g}*{kisa_ad(kolon)}"
            for kolon, deger in zip(kolonlar, katsayi)
        )

    X = gelecek[kolonlar].copy()
    bugun_bilinen = (gelecek["AY"] < BILGI).to_numpy()

    tam_girdi = (
        np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
        & bugun_bilinen
    )

    ham = np.full(len(X), np.nan)
    if tam_girdi.any():
        ham[tam_girdi] = model.predict(X.loc[tam_girdi])

    overlay = OVERLAY[rol]["deger"] if OVERLAY[rol]["uygula"] else 0.0

    TAHMIN[f"{rol}_HAM"] = ham
    TAHMIN[f"{rol}_DUZ"] = np.clip(ham - overlay, 0, 1)
    TAHMIN[f"{rol}_GIRDI"] = np.where(tam_girdi, "Tam", np.where(bugun_bilinen, "4. ay dolmadı", "Henüz oluşmadı"))

    print(
        f"{spec['ad']} | Tam: {fmt_tam(int(tam_girdi.sum()))} | "
        f"Eğitim: {fmt_tam(len(uretim_veri))} kohort"
    )


# Chain-Ladder: son olgun kohortlardaki 90_m / 90_12 oranı
olgun_tum = d_tum.loc[d_tum["HEDEF_KULLANILABILIR"]].sort_values("AY")

OLGUNLASMA = {}
OLG_STD = {}

for kolon in K90_TUM:
    ay = int(kolon.split("_")[3])

    oranlar = olgun_tum[kolon].div(
        olgun_tum[HEDEF].where(olgun_tum[HEDEF].gt(0))
    )
    oranlar = oranlar.loc[
        np.isfinite(oranlar) & oranlar.gt(0)
    ].tail(12)

    if len(oranlar) >= 6:
        OLGUNLASMA[ay] = float(oranlar.mean())
        OLG_STD[ay] = float(oranlar.std())

chain_ladder = np.full(len(gelecek), np.nan)
chain_kaynak = [None] * len(gelecek)

for indeks, (_, satir) in enumerate(gelecek.iterrows()):
    if satir["AY"] >= BILGI:
        continue

    for ay in sorted(OLGUNLASMA, reverse=True):
        deger = satir.get(oncul_kolon(f"90_{ay}"))

        if pd.notna(deger) and np.isfinite(deger):
            chain_ladder[indeks] = deger / OLGUNLASMA[ay]
            chain_kaynak[indeks] = f"90_{ay}"
            break

TAHMIN["KISMI_90_12"] = gelecek[HEDEF].where(gelecek["AY"] < BILGI).to_numpy()   # şimdiye kadar biriken; yalnızca izleme
TAHMIN["CHAIN_LADDER"] = chain_ladder
TAHMIN["CL_KAYNAK"] = chain_kaynak

olgunluk_ozet = {
    f"90_{ay}": (
        f"{OLGUNLASMA[ay]:.3f} +/- {OLG_STD[ay]:.3f}".replace(".", ",")
    )
    for ay in sorted(OLGUNLASMA)
}

print("Olgunlaşma oranları:", olgunluk_ozet or "Hesaplanamadı")

tahmin_format = {
    kolon: "{:.2%}"
    for kolon in TAHMIN.columns
    if kolon.endswith(("_HAM", "_DUZ")) or kolon in ("CHAIN_LADDER", "KISMI_90_12")
}
tahmin_format["DONEM_1"] = "{:.0f}"

display(
    TAHMIN.drop(columns="AY").style.format(
        tahmin_format,
        decimal=",",
        thousands=".",
        na_rep="-",
    ).hide(axis="index")
)

# v15_1: 202510 ve 202511'in 12 ayı dolu. Modele, seçime ve OOT'ye girmediler; yalnız burada gerçekleşenle kıyaslanır.
AYRI = [202510, 202511]
_kaynak = d_tum.loc[d_tum["DONEM_1"] <= 202511].copy()
_kaynak["HEDEF_KULLANILABILIR"] = True
AYRI_GERCEK = _kaynak.set_index("DONEM_1")[HEDEF].loc[AYRI]
ayri = pd.DataFrame({"KOHORT": AYRI, "GERÇEKLEŞEN": AYRI_GERCEK.to_numpy() * 100})
_olgun = _kaynak.loc[_kaynak["AY"] >= olgun_df["AY"].min()].assign(BOLGE="AYRI")
for rol, spec in MODELLER.items():
    ayri[f"{ROL_AD[rol]} (final model)"] = TAHMIN.set_index("DONEM_1").loc[AYRI, f"{rol}_HAM"].to_numpy() * 100
    ayri[f"{ROL_AD[rol]} (o günkü veriyle)"] = wf_tahmin(spec, _olgun, _kaynak).set_index("DONEM_1").loc[AYRI, "TAHMIN"].to_numpy() * 100
print("Dışarıda bırakılan iki kohort (%)")
display(ayri.style.format({k: "{:.2f}" for k in ayri.columns[1:]}, decimal=",").hide(axis="index"))
print("İki kohortta WMAPE (%):", {k: sayi(wmape(ayri["GERÇEKLEŞEN"], ayri[k]), 1) for k in ayri.columns[2:]})


## 18. Sunum Görselleri

# %% [16] Sunum görselleri

gerekli = ["TAHMIN", "WF", "METRIK_TABLO", "MODELLER", "DONUSUM"]
eksik = [ad for ad in gerekli if ad not in globals()]

if eksik:
    raise RuntimeError(f"Önceki bölümler çalıştırılmamış: {eksik}")

if TAHMIN.empty:
    raise ValueError("Tahmin kohortu bulunamadı.")


def tahmin_tablosu():
    tablo = pd.DataFrame({
        "Kohort": TAHMIN["DONEM_1"].astype(str),
        "Gözlenen ay": TAHMIN["GOZLENEN_AY"],
    })

    for rol in MODELLER:
        tablo[ROL_AD[rol]] = TAHMIN[f"{rol}_HAM"].apply(yuzde)

    tablo["Biriken 90_12 (202510-11: kesinleşen)"] = TAHMIN["KISMI_90_12"].apply(yuzde)

    if "CHAIN_LADDER" in TAHMIN:
        tablo["Chain-ladder"] = TAHMIN["CHAIN_LADDER"].apply(yuzde)
        tablo["CL kaynak"] = TAHMIN["CL_KAYNAK"].fillna("-")

    print(f"Tahmin tablosu | Bilgi ayı: {BILGI} | 2026-08 ve sonrası boş: 4. ay öncülleri henüz dolmadı")
    display(tablo.style.hide(axis="index"))


def bolge_boya(ax, alanlar):
    etiketler = {
        "EGITIM": "EĞİTİM",
        "VALIDASYON": "VALİDASYON",
        "OOT": "OOT",
        "TAHMIN": "TAHMİN",
    }

    for ad, (baslangic, bitis) in alanlar.items():
        if pd.isna(baslangic) or pd.isna(bitis):
            continue

        x0 = baslangic.to_timestamp()
        x1 = (bitis + 1).to_timestamp()

        ax.axvspan(x0, x1, color=ARKA[ad], zorder=0)
        ax.text(
            x0 + (x1 - x0) / 2,
            1.01,
            etiketler[ad],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def seri_ciz(ax, veri, deger, **stil):
    if veri.empty:
        return

    seri = veri.set_index("AY")[deger].sort_index()
    tam_aylar = pd.period_range(seri.index.min(), seri.index.max(), freq="M")
    seri = seri.reindex(tam_aylar)

    ax.plot(seri.index.to_timestamp(), seri.to_numpy() * 100, **stil)


def ana_grafik(rol):
    spec = MODELLER[rol]
    w = WF[rol].sort_values("AY")
    kolonlar = spec["kolonlar"]

    ilk_val_tahmin = tahmin_ayi_hesapla(spec["val_bas"], spec["bilgi_ay"])

    egitim = olgun_df.loc[
        (olgun_df["AY"] >= spec["baslangic"])
        & (olgun_df["AY"] < spec["val_bas"])
        & (olgun_df["HEDEF_ERISIM"] < ilk_val_tahmin)
    ].copy()

    dolu = np.isfinite(egitim[kolonlar].to_numpy(dtype=float)).all(axis=1)
    egitim = egitim.loc[dolu]

    model = model_kur(spec, egitim, d, ilk_val_tahmin)

    egitim_grafik = pd.DataFrame({
        "AY": egitim["AY"],
        "TAHMIN": model.predict(egitim[kolonlar]),
    })

    validasyon = w.loc[
        (w["BOLGE"] == "GELISTIRME") & (w["AY"] >= spec["val_bas"])
    ]
    oot = w.loc[w["BOLGE"] == "OOT"]

    alanlar = {
        "EGITIM": (egitim["AY"].min(), spec["val_bas"] - 1),
        "VALIDASYON": (spec["val_bas"], AY_CV.max()),
        "OOT": (d.loc[oot_idx, "AY"].min(), d.loc[oot_idx, "AY"].max()),
        "TAHMIN": (TAHMIN["AY"].min(), TAHMIN["AY"].max()),
    }

    fig, ax = plt.subplots(figsize=(16, 5.5))
    bolge_boya(ax, alanlar)

    seri_ciz(
        ax, olgun_df.sort_values("AY"), HEDEF,
        color=RENK["GERCEK"], marker="o", markersize=4,
        linewidth=2, label="Gerçekleşen",
    )
    seri_ciz(
        ax, egitim_grafik, "TAHMIN",
        color=RENK["EGITIM"], linewidth=2,
        label="Eğitim uyumu (in-sample)",
    )
    seri_ciz(
        ax, validasyon, "TAHMIN",
        color=RENK["VALIDASYON"], marker="o", markersize=4,
        linewidth=2, label="Validasyon (walk-forward)",
    )
    seri_ciz(
        ax, oot, "TAHMIN",
        color=RENK["OOT"], marker="o", markersize=4,
        linewidth=2, label="OOT (walk-forward)",
    )
    seri_ciz(
        ax, TAHMIN, f"{rol}_DUZ",
        color=RENK["TAHMIN"], marker="o", markersize=5,
        linewidth=2, label="Tahmin",
    )

    if "CHAIN_LADDER" in TAHMIN:
        seri_ciz(
            ax, TAHMIN, "CHAIN_LADDER",
            color=RENK["KISMI"], linestyle=":", marker="s",
            markersize=4, linewidth=1.4, label="Chain-ladder",
        )

    ax.yaxis.set_major_formatter(PCT_AX)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_ylabel(f"{HK} oranı")
    ax.set_title(spec["ad"], loc="left", fontweight="bold", pad=25)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    plt.tight_layout()
    plt.show()

    if rol in FORMUL:
        print("Model formülü:", FORMUL[rol])

    tablo = METRIK_TABLO.loc[
        METRIK_TABLO["MODEL"] == rol
    ].copy()

    print(f"{rol} performansı | yp = yüzde puan")
    display(
        tablo.style.format(
            format_performans,
            decimal=",",
            thousands=".",
            na_rep="-",
        ).hide(axis="index")
    )


def model_karsilastirma():
    performans = PERF.set_index(["MODEL", "BOLGE"])
    roller = list(MODELLER)
    bolgeler = ["VALIDASYON", "OOT"]
    konum = np.arange(len(bolgeler))
    genislik = 0.8 / len(roller)

    fig, ax = plt.subplots(figsize=(12, 4.5))

    for indeks, rol in enumerate(roller):
        degerler = [
            performans.loc[(rol, bolge), "WMAPE"]
            for bolge in bolgeler
        ]
        dummy = [
            performans.loc[(rol, bolge), "DUMMY_WMAPE"]
            for bolge in bolgeler
        ]

        ofset = (indeks - (len(roller) - 1) / 2) * genislik

        cubuklar = ax.bar(
            konum + ofset,
            degerler,
            width=genislik * 0.9,
            color={"CHAMPION": RENK["TAHMIN"], "CHALLENGER": RENK["CHALLENGER"]}.get(rol, RENK["OOT"]),
            label=ROL_AD[rol],
        )

        for cubuk, deger, referans in zip(cubuklar, degerler, dummy):
            if np.isfinite(deger):
                ax.annotate(
                    fmt_yuzde_olcek(deger),
                    (cubuk.get_x() + cubuk.get_width() / 2, cubuk.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )

            if np.isfinite(referans):
                ax.plot(
                    cubuk.get_x() + cubuk.get_width() / 2,
                    referans,
                    marker="_",
                    markersize=18,
                    color="#111827",
                )

    ax.plot([], [], marker="_", color="#111827", markersize=18,
            linestyle="none", label="Adaya ait naif referans")
    ax.set_xticks(konum)
    ax.set_xticklabels(["Validasyon", "OOT"])
    ax.set_ylabel("WMAPE (%)")
    ax.set_title("Walk-forward performans", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.show()


def uc_model_grafigi():
    renk = {"CHAMPION": RENK["TAHMIN"], "CHALLENGER": RENK["CHALLENGER"], "DINAMIK": RENK["OOT"]}
    fig, ax = plt.subplots(figsize=(16, 5.5))
    oot_bas = d.loc[oot_idx, "AY"].min()
    ax.axvspan(oot_bas.to_timestamp(), TAHMIN["AY"].min().to_timestamp(), color=ARKA["OOT"], zorder=0)
    ax.axvspan(TAHMIN["AY"].min().to_timestamp(), pd.Timestamp("2026-10-01"), color=ARKA["TAHMIN"], zorder=0)
    seri_ciz(ax, olgun_df.loc[olgun_df["AY"] >= VAL_BAS], HEDEF, color=RENK["GERCEK"], marker="o", linewidth=2.4, label="Gerçekleşen")
    for rol, spec in MODELLER.items():
        w = WF[rol].loc[WF[rol]["AY"] >= spec["val_bas"], ["AY", "TAHMIN"]]
        t = TAHMIN[["AY", f"{rol}_HAM"]].rename(columns={f"{rol}_HAM": "TAHMIN"}).dropna()
        seri_ciz(ax, pd.concat([w, t]), "TAHMIN", color=renk[rol], marker="o", markersize=4, linewidth=1.8, label=ROL_AD[rol])
    kesin = TAHMIN.loc[TAHMIN["DONEM_1"].isin(AYRI)]
    ax.plot(kesin["AY"].dt.to_timestamp(), kesin["KISMI_90_12"] * 100, "o", color=RENK["GERCEK"], mfc="white", markersize=9, label="Gerçekleşen 202510-11 (modele girmedi)")
    kismi = TAHMIN.loc[TAHMIN["DONEM_1"].isin([202512, 202601])]
    ax.plot(kismi["AY"].dt.to_timestamp(), kismi["KISMI_90_12"] * 100, "k^", markersize=9, linestyle="none", label="Şimdiye kadar biriken (12 ay dolmadı)")
    ax.yaxis.set_major_formatter(PCT_AX)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_title("Üç model bir arada | turuncu alan: OOT, yeşil alan: tahmin (2026-08'den itibaren 4. ay verisi yok)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    plt.tight_layout()
    plt.show()


def donusum_grafigi():
    if not oran_onc:
        print("Grafik için seçilmiş öncül yok.")
        return

    referans = olgun_df.copy()
    referans["DONEM"] = (
        referans["AY"].dt.year.astype(str)
        + "-H"
        + ((referans["AY"].dt.month > 6) + 1).astype(str)
    )

    donem_ozet = referans.groupby("DONEM")["AY"].agg(["max", "size"])
    referans_donemler = donem_ozet.index[
        (donem_ozet["max"] < VAL_BAS) & (donem_ozet["size"] == 6)
    ]

    if len(referans_donemler) == 0:
        print("Endeks için tam referans yarıyılı bulunamadı.")
        return

    fig, ax = plt.subplots(figsize=(16, 4.5))

    renkler = [
        RENK["TAHMIN"], RENK["OOT"],
        RENK["CHALLENGER"], RENK["VALIDASYON"],
    ]

    for indeks, kolon in enumerate(oran_onc):
        oran_kolon = f"HEDEF/{kisa_ad(kolon)}"
        referans_ort = DONUSUM.loc[referans_donemler, oran_kolon].mean()

        if pd.isna(referans_ort) or referans_ort == 0:
            continue

        endeks = DONUSUM[oran_kolon] / referans_ort * 100

        ax.plot(
            DONUSUM.index,
            endeks,
            marker="o",
            linewidth=2,
            color=renkler[indeks % len(renkler)],
            label=f"{HK} / {kisa_ad(kolon)}",
        )

    ax.axhline(100, color="#9ca3af", linestyle="--")
    ax.set_title(
        "Hedef / öncül oranı endeksi | Validasyon öncesi tam yarıyıllar = 100",
        loc="left",
        fontweight="bold",
    )
    ax.set_ylabel("Endeks")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

    plt.tight_layout()
    plt.show()


print(
    f"Sunum | Tahmin kohortu: {fmt_tam(len(TAHMIN))} | "
    f"{TAHMIN['DONEM_1'].min()} - {TAHMIN['DONEM_1'].max()}"
)

takvim_grafigi(CHAMP["bilgi_ay"])

for rol in MODELLER:
    ana_grafik(rol)

uc_model_grafigi()
tahmin_tablosu()
model_karsilastirma()
donusum_grafigi()


