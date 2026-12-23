
# L12M90 – Model v15_1 (yalnız 4. ay öncülleri)

**Öncül havuzunda yalnız 4. ay metrikleri var:** 20_4, 30_4, 45_4, 60_4, 75_4. 2., 3., 5. ve 6. ay öncüllerinin hiçbiri kullanılmıyor. Başvuru anı metrikleri (KKB, MM, kalibre PD, limit) aday olarak kaldı. Dönemler, skor, seçim kuralı ve testler önceki v15_1 ile aynı. Önceki hali: `degerlendirme/L12M90_MODEL_v15_1_onceki_18_onculle.ipynb`.

| Dönem | Kohortlar |
|---|---|
| Geliştirme (eğitim + validasyon) | 2022-07 – 2025-03 (33) |
| Validasyon (7 fold × 2 ay) | 2024-02 – 2025-03 (14) |
| Challenger validasyonu (2 fold × 2 ay) | 2024-12 – 2025-03 (4) |
| OOT | 2025-04 – 2025-09 (6) |
| Modele girmeyen, sonucu belli | 2025-10 – 2025-11 (2) |
| Tahmin | 2025-12 – 2026-07 (8) |

2026-08 ve sonrası boş: 4. ayları henüz dolmadı. Önceden 2. ve 3. ay verisinden dolduruluyordu, artık doldurulmuyor.

## Sonuç

| | Model | Eğitim başı | Validasyon | OOT | OOT sapma | Önceki v15_1 (val. / OOT) |
|---|---|---|---|---|---|---|
| **Champion** (değişti) | 45_4 · Ridge (c = 0,8) | 2022-07 | **%4,5** | **%9,0** | +0,15 puan | 30_4 · Ridge (c = 0,5): %5,7 / %10,7 |
| **Challenger** (aynı) | 60_4 + Kalibre PD · düz regresyon | 2023-07 | **%1,8** (4 kohort) | **%5,9** | +0,09 puan | aynı |
| **Dinamik** (ara adımı değişti) | 20_4 → 45_4 × son 9 kohortun 90_12/45_4 oranı | 2022-07 | **%3,7** | **%4,2** | +0,02 puan | 20_4 → 45_6: %2,6 / %6,0 |

OOT'de tahmin, champion'da 6 kohortun 6'sında, challenger'da 5'inde, dinamikte 2'sinde gerçekleşenin üstünde.

**Formüller (yüzde birimiyle)**
- Champion: 90+ = 0,881 + 0,803 · 45_4
- Challenger: 90+ = −0,155 + 1,147 · 60_4 + 0,606 · PD
- Dinamik: 45_4 = −0,149 + 0,341 · 20_4, sonra 90+ = 1,579 · 45_4 (tek satırda: 90+ = −0,236 + 0,539 · 20_4)

## Modele girmeyen iki kohort

| Kohort | Gerçekleşen | Champion | Challenger | Dinamik |
|---|---:|---:|---:|---:|
| 2025-10 | %1,69 | %1,77 | %1,74 | %1,64 |
| 2025-11 | %1,71 | %1,72 | %1,69 | %1,49 |
| **WMAPE** | | **%2,6** | **%2,4** | **%8,1** |

Yalnız iki kohort; sıralama için yeterli değil. Bu iki ay daha önce görülmüştü, tam kör test sayılmaz.

## Neden bu modeller
- **Champion:** 45_4, aynı seçim kuralıyla 30_4'ten hem validasyonda hem OOT'de iyi. 45_4 önceki havuzda da vardı ama önceki turda gözden kaçmış, aday tablosuna alınmamıştı. 20_4'lü modeller ve 45_4 + KKB validasyonda iyi ama OOT'de belirgin kötü (%12-17), elendiler.
- **Challenger:** 45_4 + PD iki dönemde de daha kötü. 75_4 + PD validasyonda daha kötü, oynaklığı da %80 sınırının altında.
- **Dinamik:** Ara adım 45_6 (6. ay) kurala uymuyordu, yerine 45_4 geldi. Ayarları (c = 0,3, son 9 kohort) aynı bırakıldı. Beş öncülün hepsini kullanan ortalama model de denendi (%5,0 / %7,7, altı ayda da yüksek), elendi.
- Sahte öncül testinde 120 denemenin hiçbiri Champion'a da Dinamik'e de ulaşamadı. Bu test defter dışında, ayrı kodla yapıldı.
- 90_4, 90_5, 90_6 ve biriken 90_12 hiçbir modelde girdi değildir.

## Bilinmesi gerekenler
1. **Champion fazla tahmin ediyor:** OOT'de altı kohortun altısı da yüksek. Sebep: aynı gecikme artık daha az batığa dönüyor (90+ / 45_4 oranı 2023-2. yarı 2,08, 2025-2. yarı 1,48).
2. **Dinamik son aylarda düşük kalıyor:** 2025-11'de %1,49 dedi, %1,71 gerçekleşti. 2025-12 ve 2026-01'de %1,50 ve %1,47 diyor; biriken şimdiden %1,96 ve %1,73.
3. **2025-12'de üç model de düşük kalacak:** 11. ayda biriken %1,96; modeller %1,50-1,73 diyor.
4. **Challenger çok az veriyle sınandı:** Validasyonda yalnız 4 kohort var. Eğitim daha erken başlarsa validasyon hatası %7-8'e, OOT %7-9'a çıkıyor.
5. **Naif ortalama OOT'de %6,1:** Bu altı ay neredeyse yatay; Champion düz ortalamayı geçemiyor, Challenger başa baş, Dinamik geçiyor. 2024-02 – 07 dönüşünde ise naif %30,3, Champion %3,5, Dinamik %4,2.
6. **Daha geç başlamak Champion'ı kötüleştiriyor:** 2022-10 başlangıcında OOT %12,3, 2023'te %15-19. Dinamik daha az etkileniyor (%4,9 ve %6-9).
7. **Dinamik ayarları seçilmiş ayarlardır:** Komşu ayarlarda validasyon %2,9-6,4, OOT %4,2-7,5 arasında (bölüm 15).
8. **2026-07 tahmini daha belirsiz:** Beş 4. ay öncülünün beşi de eğitimde görülen en yüksek değerin üstünde (ör. 45_4 %1,74; eğitimde en çok %1,38). Modeller %2,28 ile %2,77 arasında ayrışıyor.
9. OOT dönemi model karşılaştırmalarında görüldü, tam bağımsız sınav değildir. Champion artıkları ardışık ilişkili (0,90), p değerleri olduğundan iyi görünebilir.



## 4. Konfigürasyon


CONFIG = {
    # Hedef
    "HEDEF_TUR": "TUTARSAL",
    "HEDEF_SON": "90_12",

    # Zaman bazlı bölme
    "GELISTIRME_ARALIK": (202207, 202503),
    "OOT_ARALIK": (202504, 202509),

    # Olgunlaşma ve raporlama
    "BILGI_AYI": "2026-12",
    "HEDEF_OLGUNLASMA_AY": 12,
    "RAPOR_GECIKME_AY": 0,

    # Walk-forward CV
    "N_SPLITS": 7,            # v15_1: 7 fold x 2 ay, 2 ay geri kaydı (202402-202503)
    "TEST_SIZE": 2,
    "MIN_TRAIN": 9,

    # Aday havuzu
    "CHAMPION_MAX_AY": 4,     # v15: 4. ay metrikleri
    "CHALLENGER_MAX_AY": 4,
    "MIN_BILGI_AY": 4,        # v15: her adayda en az bir 4. ay öncülü (20_4 / 30_4 / 45_4 / 60_4 / 75_4) olmalı
    "GEC_BASLANGIC": 202307,  # v15: challenger eğitiminin başlangıcı (2023 ortası)
    "GEC_SPLITS": 2,          # v15_1: 2 ay geri kayınca 2023-07 başlangıcında veri ancak 2 fold x 2 aya yetiyor (v15: 3)
    "MAX_K": 2,
    "AYNI_AYDAN_TEK_ONCUL": True,
    "MODEL_AILELERI": ["Linear", "Ridge", "Lasso", "ElasticNet"],

    "ALPHA_RIDGE": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]),   # v15: c katsayısı; alfa = c x eğitim kohort sayısı
    "ALPHA_LASSO": np.logspace(-6, -2.5, 8),
    "L1_ORANLARI": [0.2, 0.5, 0.8],
    "MAX_ITER": 100000,
    "MODEL_TOL": 1e-8,

    # Takvim
    "TREND_DENE": True,
    "TREND_SECILEBILIR": False,
    "TREND_ORIJIN": "2022-07",
    "MEVSIM_DENE": True,
    "YON_TOLERANSI": 0.0005,

    # Geçmiş kohort ortalamaları
    "ORTALAMA_DENE": True,
    "ORTALAMA_PENCERELERI": [3, 6],
    "MAX_ORTALAMA": 1,
    "ORTALAMA_TAM_PENCERE": True,
    "ORTALAMA_GECIKME": 1,
    "ORTALAMA_AGIRLIK_KOLON": LIMIT_USD,
    "LIMIT_KOLON": LIMIT_USD,
    "LIMIT_PAYDA_KOLON": "BASVURU_ADEDI",
    "TUFE_KOLON": None,
    "SAMPLE_WEIGHT_KOLON": None,
    "EK_BASVURU_ALANLARI": [],

    # Sıralama ve geçerlilik
    "AGIRLIK": {
        "CV_WMAPE": 0.30,
        "EN_KOTU_WMAPE": 0.12,
        "FOLD_WMAPE_STD": 0.12,
        "OVERFIT_ORANI": 0.15,
        "DELTA_MAE": 0.12,
        "MUTLAK_FOLD_SAPMA": 0.19,
    },
    "GECERLI": {
        "CV_WMAPE_DUMMY_ORAN": 0.50,
        "EN_KOTU_DUMMY_ORAN": 0.75,
        "OVERFIT_ORANI_MAX": 2.0,
        "SAPMA_DUMMY_ORAN": 0.35,
        "SD_ORAN_MIN": 0.80,      # v15 underfit sınırı: tahminin oynaklığı gerçeğin en az %80'i
    },

    # Model seçimi
    "HAC_P_ESIK": 0.10,
    "HAC_ILK_N": 1000,
    "CHALLENGER_FARKLI_GIRDI": True,

    # Optuna
    "OPTUNA_CALISTIR": False,
    "OPTUNA_TRIALS": 60,
    "OPTUNA_SET_SAYISI": 20,
    "FORMUL_AILELERI": [
        "Linear", "Ridge", "Lasso", "ElasticNet",
        "Ridge*", "Lasso*", "ElasticNet*", "Huber",
    ],

    # Seviye düzeltmesi
    "OVERLAY_KULLAN": False,  # v15: tahminler elle düzeltilmez, ham bırakılır
    "OVERLAY_PENCERE": 12,
    "OVERLAY_MIN_AYNI_ISARET": 10,
}

KKB_KOL = "KKB_SKOR_O0120"

ORTAK_ALANLAR = [
    KKB_KOL,
    "MM_SKOR",
    "KALIBRE_PD_AGIRLIKLI",
    "ORTALAMA_LIMIT",
] + list(CONFIG["EK_BASVURU_ALANLARI"])

ONCU_KODLARI = ["20_4", "30_4", "45_4", "60_4", "75_4"]   # v15_1: yalnız 4. ay öncülleri (2., 3., 5. ve 6. ay öncülleri havuzdan çıkarıldı)

MEVSIM_KOL = ["SIN_AY", "COS_AY"]
TREND_KOL = "TREND_IDX"
TAKVIM_KOL = MEVSIM_KOL + [TREND_KOL]

oncul_kolon = lambda kod, tur=None: f"KK_TAKIP_{kod}_{tur or CONFIG['HEDEF_TUR']}"
oncul_ay = lambda kod: int(kod.split("_")[1])
kisa_ad = lambda kolon: kolon.replace("KK_TAKIP_", "").replace(
    f"_{CONFIG['HEDEF_TUR']}", ""
)
taban = lambda kolonlar: [kolon for kolon in kolonlar if kolon not in TAKVIM_KOL]


def tahmin_ayi_hesapla(kohort_ayi, bilgi_ayi):
    return kohort_ayi + int(bilgi_ayi) + CONFIG["RAPOR_GECIKME_AY"] + 1


if not np.isclose(sum(CONFIG["AGIRLIK"].values()), 1):
    raise ValueError("Sıralama ağırlıkları toplamı 1 olmalı.")

ozet = pd.DataFrame([
    {
        "Başlık": "Geliştirme",
        "Değer": (
            f"{CONFIG['GELISTIRME_ARALIK'][0]} - "
            f"{CONFIG['GELISTIRME_ARALIK'][1]}"
        ),
    },
    {
        "Başlık": "Bağımsız OOT",
        "Değer": f"{CONFIG['OOT_ARALIK'][0]} - {CONFIG['OOT_ARALIK'][1]}",
    },
    {"Başlık": "Bilgi ayı", "Değer": CONFIG["BILGI_AYI"]},
    {
        "Başlık": "Walk-forward CV",
        "Değer": (
            f"{CONFIG['N_SPLITS']} x {CONFIG['TEST_SIZE']} ay | "
            "bilgi ayına göre olgunlaşma boşluklu"
        ),
    },
    {
        "Başlık": "Champion / Challenger",
        "Değer": (
            f"En fazla {CONFIG['CHAMPION_MAX_AY']} / "
            f"{CONFIG['CHALLENGER_MAX_AY']} aylık öncül"
        ),
    },
    {
        "Başlık": "Aday yapısı",
        "Değer": (
            f"1 - {CONFIG['MAX_K']} ham girdi + "
            f"en fazla {CONFIG['MAX_ORTALAMA']} geçmiş ortalama + takvim"
        ),
    },
    {
        "Başlık": "Seçim",
        "Değer": f"HAC p <= {CONFIG['HAC_P_ESIK']} + 1-SE + sadelik; trend seçilemez",
    },
    {"Başlık": "KKB kolonu", "Değer": KKB_KOL},
    {
        "Başlık": "Limit / ağırlık",
        "Değer": f"{LIMIT_USD} | ortalama ağırlığı ve ORTALAMA_LIMIT",
    },
])

display(ozet.style.hide(axis="index"))
