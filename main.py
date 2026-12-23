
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
