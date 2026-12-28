## 2 - Ayarlar

**Elle değiştirilecek her şey bu bölümdedir.**

### 2.1 Ayarlar

`None` yazılan sınır kapalıdır. Eğitim ile tahmin arasındaki boşluk burada yoktur; Bölüm 5'te modelin ayından hesaplanır.


# 2.1 AYARLAR
CONFIG = {
    # --- Veri ---
    "VERI_DOSYASI": "df_raw.xlsx",   # Dataiku dışında okunan dosya
    "BILGI_AYI": "2026-12",          # içinde bulunulan ay; bu ay ve sonrası bilinmiyor sayılır. Yeni ayda bir ilerletin

    # --- Eğitim, validasyon ve OOT ---
    "BASLANGIC": 202306,             # eğitimin başladığı kohort (yyyyaa)
    "MIN_TRAIN": 7,                  # her fold'da en az bu kadar sonucu belli kohortla eğitim
    "MIN_TRAIN_ALT": 4,              # validasyona yeterli kohort kalmazsa MIN_TRAIN en çok buraya kadar kısalır
    "VAL_AY": None,                  # validasyondaki kohort sayısı; None → eğitimden OOT'ye kadar olanların hepsi
    "FOLD_AY": 3,                    # bir validasyon fold'unda tahmin edilen ay sayısı
    "MIN_FOLD": 3,                   # validasyonda en az fold sayısı; az kalırsa FOLD_AY kendiliğinden kısalır
    "OOT_AY": 6,                     # OOT: sonucu belli son 6 kohort, seçimde kullanılmaz

    # --- Regresyon modelleri ve aday havuzu ---
    "MODEL_AYLARI": (2, 4),          # iki modelin kullanabileceği en geç öncül ayı (2 ile 6 arası, küçükten büyüğe)
    # Girdi sınırları MODEL_AYLARI sırasıyla: (2 aylık model, 4 aylık model). Tek sayı yazılırsa ikisine de uygulanır
    "MIN_GIRDI": (2, 2),             # en az farklı girdi sayısı (katsayısı sıfır olan girdi sayılmaz)
    "MAX_GIRDI": (3, 3),             # en çok girdi sayısı (None → sınırsız, çok yavaş); en az biri öncül, en çok biri metrik
    "ORTALAMA_3AY": True,            # başvuru metriklerinin 3 aylık ortalamaları da (KKB3, MM3, PD3, LIMIT3) aday olsun mu?
    "HARIC_GIRDILER": (),            # havuzdan çıkarılacak girdiler; örnek: ("75_4", "KKB", "KKB3")
    "AILELER": ("Doğrusal", "Ridge", "Lasso", "ElasticNet"),  # denenecek regresyon aileleri
    "CEZALAR": (0.03, 0.1, 0.3, 1.0),  # katsayıları küçülten ceza seçenekleri (doğrusal regresyonda ceza yoktur)
    "LOG_DONUSUM": False,            # False → 90_12 = sabit + katsayı₁ × girdi₁ + …; True → sabit × girdi₁^üs₁ × …

    # --- Karar skoru (düşük iyi); ağırlıkların toplamı 1 ---
    "AGIRLIK": {
        "WMAPE": 0.40,               # validasyon hatası
        "TREND_KAYBI": 0.30,         # yön ve değişim ne kadar kaçırıldı
        "EN_KOTU": 0.15,             # validasyonun kötü yarısındaki hata
        "MUTLAK_SAPMA": 0.10,        # ortalama yüksek ya da düşük tahmin
        "OYNAKLIK_FARKI": 0.05,      # gerçekten fazla ya da az oynama
    },
    "KOMSU_PAYI": 0.5,               # skorun yarısı komşu düzenlerden (başlangıç ±1 ay, fold ±1 ay); 0 → komşusuz
    "YAKINLIK": 0.5,                 # en iyi skora bu kadar yakın adaylardan en sadesi seçilir

    # --- Karar kuralları: aday bunları validasyonda sağlamalı (None → kural kapalı) ---
    "KURALLAR": {
        "TEK_GIRDI_PAYI_MAX": 80.0,  # en etkili girdinin payı en çok %80; tek girdiye bağımlılık olmasın
        "ASIRI_UYUM_MAX": 2.0,       # fold hatası, eğitim hatasının en çok 2 katı
        "ARALIK_KATI_MAX": 2.0,      # hiçbir tahmin, eğitimde görülen en yüksek değerin 2 katını aşmaz
        "NAIFTEN_IYI": True,         # geçmiş ortalamasını tekrarlamaktan iyi (None → aranmaz)
        "YON_MIN": 60.0,             # aylık yön isabeti en az %60
        "KOR_MIN": 50.0,             # aylık değişim korelasyonu en az 0,50 (yüzde olarak)
        "KOTU_YARI_MAX": 15.0,       # validasyonun kötü yarısında hata en çok %15
        "SINIR_ICI_MIN": 80.0,       # kohortların en az %80'i kabul sınırının içinde
        "IYILESME_MIN": 5.0,         # hata, güncel modelinkinden en az %5 düşük (OOT kontrolünde de aranır)
    },
    "KABUL_SINIRI": 15.0,            # bir kohortta kabul edilen en büyük fark: ±%15
    "OOT_KONTROLU": True,            # seçilen model OOT'de bir kez sınansın mı?

    # --- Modeli sabitleme (aylık kullanım) ---
    "DONDUR": False,                 # False → model ayarlara göre yeniden seçilir. True → DONUK'taki model kullanılır
    "DONUK": {                       # 28.12.2026'da seçilen modeller: model ayı → (girdiler, aile, ceza)
        2: (["30_2", "PD3"], "Ridge", 0.03),
        4: (["20_2", "60_4", "PD"], "Doğrusal", 0.0),
    },
    "CANLI_BASLANGIC": 202512,       # hiçbir seçime girmemiş ilk kohort; canlı sınav buradan başlar

    # --- Testler ve puan ---
    "GECME_NOTU": 80,                # puan kartında geçme notu (100 üzerinden)
    "TOHUM": 25,                     # rastgele sayı tohumu; aynı sayı aynı sonucu verir
    "TEKRAR": 200,                   # hedef karıştırma ve kararlılık testlerinin tekrar sayısı
    "SAHTE_ARAMA": 100,              # sahte girdilerle baştan yapılan arama sayısı
    "BLOK_AY": 2,                    # yardımcı testlerdeki blok çapraz doğrulamanın blok uzunluğu
    "BLOK_MIN_TRAIN": 6,             # yardımcı testlerde en az eğitim kohortu
    "DUZEN_DENEME": {                # seçilen model bu düzenlerin bütün birleşimlerinde sınanır (Bölüm 14)
        "BASLANGIC": (202301, 202302, 202303, 202304, 202305, 202306, 202307),
        "FOLD_AY": (2, 3, 4, 5),
        "OOT_AY": (4, 5, 6, 7, 8, 9, 10, 11, 12),
    },
    "MIN_TREND_KOHORT": 8,           # bundan az kohortta trend ölçülmez; validasyon da en az bu kadar olmalı
    "YON_TOLERANSI": 0.0005,         # 0,05 puandan küçük aylık değişim "yatay" sayılır

    # --- Mail özeti ve sunum ---
    "KIYAS_BASLANGIC": 202302,       # mail özetinde eğitim bu aydan başlasaydı OOT hatası kaç olurdu? (None → kapalı)
    "SUNUM_PDF": "L12M90_sunum.pdf",  # slaytların kaydedileceği dosya (None → kaydedilmez)
}
