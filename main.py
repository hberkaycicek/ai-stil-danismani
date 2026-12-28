# L12M90 – V25 güncel (regresyon modeli)

**Amaç:** Bir başvuru ayının (kohort) 12. ayda 90+ gecikmeye düşen tutar oranını (**90_12**) erken gecikmelerden **regresyonla** tahmin etmek. Oran modeli ve makro değişken yoktur.

`90_12 = sabit × girdi₁^üs₁ × girdi₂^üs₂ × …` (logaritmalı doğrusal regresyon, en az 2 girdi)

v15'in regresyon yaklaşımı, v25_1'in düzeni, karar skoru, kuralları ve puan kartıyla birleştirilmiştir. İki model kurulur: **2 aylık** (en geç 2. ay bilgisi) ve **4 aylık** (en geç 4. ay bilgisi).

### Nasıl kullanılır?

1. **Yalnız Bölüm 2'yi değiştirin**, defteri baştan sona çalıştırın (yaklaşık 5 dakika). Model yeniden seçilir; tablolar ve yorum kendiliğinden yenilenir.
2. **Aylık kullanımda** `DONDUR = True` yapın; model sabit kalır, yalnız katsayılar yenilenir.
3. Hatalı ayar girilirse defter hemen durur ve nedenini yazar.

| Ne değiştirmek istiyorsunuz? | Ayar | Varsayılan |
|---|---|---|
| Eğitimin başladığı ay | `BASLANGIC` | 2023-02 |
| En az eğitim süresi | `MIN_TRAIN` | 8 kohort |
| Validasyonun, fold'un ve OOT'nin uzunluğu | `VAL_AY`, `FOLD_AY`, `OOT_AY` | hepsi (11 kohort), 5 ay, 6 ay |
| Modellerin ayı | `MODEL_AYLARI` | 2 ve 4 |
| Regresyon aileleri ve cezalar | `AILELER`, `CEZALAR` | dört aile, dört ceza |
| Logaritmalı regresyon | `LOG_DONUSUM` | açık |
| Girdi sayısı | `MIN_GIRDI`, `MAX_GIRDI` | en az 2, en çok 3 (`None` → sınırsız) |
| Karar skoru, kurallar, geçme notu | `AGIRLIK`, `KURALLAR`, `GECME_NOTU` | aşağıdaki tablo |

Eğitim ile tahmin arasındaki boşluk ayar değildir; modelin ayından hesaplanır (2 aylıkta 9, 4 aylıkta 7 kohort). Böylece sonucu o gün bilinmeyen bir kohort eğitime giremez.

**Akış:** 1 Kütüphaneler → 2 Ayarlar → 3 Veri çekme → 4 Veri hazırlama → 5 Eğitim, validasyon, OOT → 6 Regresyon motoru → 7 Ölçüler ve skor → 8 Aday taraması → 9 Model seçimi → 10 Formüller → 11 Performans → 12 İstatistik testleri → 13 Sızıntı ve aşırı uyum → 14 Duyarlılık → 15 Puan kartı → 16 Gelecek tahmini → 17 Özet

### Karar skoru, kurallar ve geçme notu (varsayılan)

| Karar skoru (düşük iyi) | Ayar | Ağırlık |
|---|---|---|
| Validasyon hatası | `WMAPE` | %40 |
| Kaçırılan trend (yön ve değişim) | `TREND_KAYBI` | %30 |
| Validasyonun kötü yarısındaki hata | `EN_KOTU` | %15 |
| Sürekli yüksek ya da düşük tahmin | `MUTLAK_SAPMA` | %10 |
| Gerçekten fazla ya da az oynama | `OYNAKLIK_FARKI` | %5 |

| Karar kuralı | Ayar | Sınır |
|---|---|---|
| 1. Katsayı yönü doğru; başvuru metriği iki yarıda da hatayı düşürür | sabit | zorunlu |
| 2. Tek girdiye bağımlı değil | `TEK_GIRDI_PAYI_MAX` | en etkili girdinin payı en çok %80, zorunlu |
| 3. Aşırı uyum yok | `ASIRI_UYUM_MAX`, `ARALIK_KATI_MAX` | en çok 2 kat, 2 kat |
| 4. Naif tahminden iyi | `NAIFTEN_IYI` | aranır |
| 5. Aylık trendi yakalıyor | `YON_MIN`, `KOR_MIN` | yön en az %60, korelasyon en az %50 |
| 6. Gerçekleşenden sapma | `KOTU_YARI_MAX`, `SINIR_ICI_MIN` | kötü yarıda hata en çok %15; kohortların en az %80'i ±%15 içinde |
| 7. Güncel modelden iyi | `IYILESME_MIN` | en az %5 düşük hata |

**Geçme notu:** puan kartında **80 / 100** (`GECME_NOTU`); ölçüleri ve ağırlıkları Bölüm 2.3'tedir. Geçme notu model seçimini etkilemez. Ayar değişirse geçerli değerler Bölüm 2.5'teki tablolarda kendiliğinden yenilenir.

### Varsayılan ayarlarla sonuç (28.12.2026)

| | 2 aylık | 4 aylık | Güncel model |
|---|---|---|---|
| Formül (oranlar %) | 1,997 × 20_2^0,291 × 30_2^0,159 | 0,801 × 20_3^0,464 × 20_4^0,355 | - |
| Validasyon hatası | %11,0 | %6,9 | %12,6 |
| OOT hatası | %14,5 | %14,2 | %19,3 |
| Bilinen dönüş | 6/7 | 7/7 | 7/7 |
| Yüksek tahmin | 17/17 | 17/17 | 17/17 |
| Geçtiği karar kuralı | 6/7 | 7/7 | - |
| Puan (geçme notu 80) | 67,5 – kaldı | 78,0 – kaldı | - |

**Girdi sınırı seçimi nasıl etkiliyor?** `MAX_GIRDI` 2 ya da 3 iken yukarıdaki iki model seçilir. 4 ya da sınırsızda 4 aylık model yine aynıdır (5 girdiye kadar denendi); 2 aylıkta 20_2 + 30_2 + 45_2 + KKB3 seçilir, ama OOT hatası %19,3'e çıktığı için OOT kontrolünü geçemez.

**Kısaca:** İki regresyon da OOT'de güncel modelden daha az hata yapıyor ve trendi yakalıyor. Ama hep yüksek tahmin ediyorlar ve geçme notuna ulaşamıyorlar. Ayar ya da veri değişirse güncel sonuç Bölüm 17'dedir.
