# 2.5 KARAR AYARLARININ TABLOSU
AGIRLIK_ANLAMI = {
    "WMAPE": "Validasyon hatası",
    "TREND_KAYBI": "Kaçırılan trend: 1 ve 3 aylık değişimin yönü ve büyüklüğü",
    "EN_KOTU": "Validasyonun kötü yarısındaki hata",
    "MUTLAK_SAPMA": "Sürekli yüksek ya da sürekli düşük tahmin",
    "OYNAKLIK_FARKI": "Gerçekten fazla ya da az oynama",
}
KURAL_ANLAMI = {  # ayar → (açıklama, sınırın yazılışı)
    "ASIRI_UYUM_MAX": ("Fold hatası ÷ eğitim hatası", "en çok {} kat"),
    "ARALIK_KATI_MAX": ("Tahmin ÷ eğitimde görülen en yüksek değer", "en çok {} kat"),
    "TEK_GIRDI_PAYI_MAX": ("En etkili girdinin tahmindeki payı (her fold'da)", "en çok %{}"),
    "NAIFTEN_IYI": ("Geçmiş ortalamasını tekrarlamaktan iyi", "aranır"),
    "YON_MIN": ("Aylık yön isabeti", "en az %{}"),
    "KOR_MIN": ("Aylık değişim korelasyonu", "en az %{}"),
    "KOTU_YARI_MAX": ("Validasyonun kötü yarısındaki hata", "en çok %{}"),
    "SINIR_ICI_MIN": ("Kabul sınırının içinde kalan kohortların payı", "en az %{}"),
    "IYILESME_MIN": ("Güncel modele göre daha düşük hata", "en az %{}"),
}


def karar_tablolari():
    """Karar skorunun ağırlıkları, karar kuralları ve kararı etkileyen öteki ayarlar."""
    agirliklar = [{"AYAR": k, "NEYİ ÖLÇER?": AGIRLIK_ANLAMI[k], "AĞIRLIK": f"%{v * 100:g}"}
                  for k, v in CONFIG["AGIRLIK"].items()]
    sinirlar = [{"AYAR": k, "KURAL": KURAL_ANLAMI[k][0],
                 "SINIR": "kapalı" if v is None or v is False else KURAL_ANLAMI[k][1].format(f"{v:g}")}
                for k, v in KURAL.items()]
    sabit = ["Katsayıların yönü her fold'da beklendiği gibi",
             "Başvuru metriği validasyonun iki yarısında da hatayı düşürür"]
    sinirlar += [{"AYAR": "(sabit)", "KURAL": k, "SINIR": "kapatılamaz"} for k in sabit]
    oteki = [
        ("MIN_GIRDI", "En az farklı girdi; katsayıları her fold'da sıfırdan farklı", girdi_siniri_yaz(MIN_GIRDI)),
        ("MAX_GIRDI", "En çok girdi", girdi_siniri_yaz(MAX_GIRDI)),
        ("ORTALAMA_3AY", "Metriklerin 3 aylık ortalamaları da aday", "açık" if CONFIG["ORTALAMA_3AY"] else "kapalı"),
        ("KABUL_SINIRI", "Bir kohortta kabul edilen en büyük fark", f"±%{CONFIG['KABUL_SINIRI']:g}"),
        ("KOMSU_PAYI", "Skorda komşu düzenlerin payı", f"%{CONFIG['KOMSU_PAYI'] * 100:g}"),
        ("YAKINLIK", "En iyi skora bu kadar yakın adayların en sadesi seçilir", f"{tr(CONFIG['YAKINLIK'])} puan"),
        ("OOT_KONTROLU", "Seçilen model OOT'de bir kez sınanır", "açık" if CONFIG["OOT_KONTROLU"] else "kapalı"),
        ("GECME_NOTU", "Puan kartında geçme notu; seçimi etkilemez", f"{CONFIG['GECME_NOTU']} / 100"),
    ]
    return agirliklar, sinirlar, [dict(zip(("AYAR", "ANLAMI", "DEĞER"), s)) for s in oteki]


for baslik_yazisi, satirlar in zip(("Karar skorunun ağırlıkları", "Karar kuralları", "Kararı etkileyen öteki ayarlar"),
                                   karar_tablolari()):
    print(baslik_yazisi)
    tablo(pd.DataFrame(satirlar))
