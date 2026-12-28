# L12M90 – V25 güncel (regresyon modeli)

**Amaç:** Bir başvuru ayının (kohort) 12. ayda 90+ gecikmeye düşen tutar oranını (**90_12**) erken gecikmelerden **regresyonla** tahmin etmek. Oran modeli ve makro değişken yoktur.

`90_12 = sabit + katsayı₁ × girdi₁ + katsayı₂ × girdi₂ + …` (normal regresyon, en az 2 girdi)

v15'in regresyon yaklaşımı, v25_1'in karar skoru, kuralları ve puan kartıyla birleştirilmiştir. İki model kurulur: **2 aylık** (en geç 2. ay bilgisi) ve **4 aylık** (en geç 4. ay bilgisi).

### Nasıl kullanılır?

1. **Yalnız Bölüm 2'yi değiştirin**, defteri baştan sona çalıştırın (yaklaşık 5 dakika). Model yeniden seçilir; tablolar, yorum ve sondaki 11 slayt kendiliğinden yenilenir.
2. **Aylık kullanımda** `DONDUR = True` yapın; model sabit kalır, yalnız katsayılar yenilenir.
3. Hatalı ayar girilirse defter hemen durur ve nedenini yazar.

| Ne değiştirmek istiyorsunuz? | Ayar | Varsayılan |
|---|---|---|
| Eğitimin başladığı ay | `BASLANGIC` | 2023-06 |
| En az eğitim süresi | `MIN_TRAIN` | 7 kohort |
| Validasyonun, fold'un ve OOT'nin uzunluğu | `VAL_AY`, `FOLD_AY`, `OOT_AY` | hepsi (8 kohort), 3 ay, 6 ay |
| Modellerin ayı | `MODEL_AYLARI` | 2 ve 4 |
| Regresyon aileleri ve cezalar | `AILELER`, `CEZALAR` | dört aile, dört ceza |
| Logaritmalı regresyon | `LOG_DONUSUM` | kapalı |
| Girdi sayısı, her model için ayrı | `MIN_GIRDI`, `MAX_GIRDI` | iki modelde de en az 2, en çok 3 (`None` → sınırsız) |
| Başvuru metriklerinin 3 aylık ortalaması aday olsun mu? | `ORTALAMA_3AY` | açık (`True`) |
| Mail özetindeki başlangıç kıyası | `KIYAS_BASLANGIC` | 2023-02 (`None` → kapalı) |
| Sunumun kaydedileceği dosya | `SUNUM_PDF` | `L12M90_sunum.pdf` (`None` → kaydedilmez) |
| Karar skoru, kurallar, geçme notu | `AGIRLIK`, `KURALLAR`, `GECME_NOTU` | aşağıdaki tablo |

Eğitim ile tahmin arasındaki boşluk ayar değildir; modelin ayından hesaplanır (2 aylıkta 9, 4 aylıkta 7 kohort). Böylece sonucu o gün bilinmeyen bir kohort eğitime giremez.

**Akış:** 1 Kütüphaneler → 2 Ayarlar → 3 Veri çekme → 4 Veri hazırlama → 5 Eğitim, validasyon, OOT → 6 Regresyon motoru → 7 Ölçüler ve skor → 8 Aday taraması → 9 Model seçimi → 10 Formüller → 11 Performans → 12 İstatistik testleri → 13 Sızıntı ve aşırı uyum → 14 Duyarlılık → 15 Puan kartı → 16 Gelecek tahmini → 17 Özet ve mail özeti → 18 Sunum slaytları ve PDF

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
| Formül (öncüller %, PD ondalık) | 0,189 + 1,956 × 30_2 + 36,356 × PD3 | −0,067 + 0,156 × 20_2 + 1,087 × 60_4 + 49,270 × PD | - |
| Validasyon hatası | %6,0 | %3,9 | %12,1 |
| OOT hatası | %8,7 | %8,3 | %19,3 |
| Bilinen dönüş | 5/5 | 4/5 | 5/5 |
| Yüksek tahmin | 12/14 | 13/14 | 14/14 |
| Geçtiği karar kuralı | 7/7 | 7/7 | - |
| Puan (geçme notu 80) | 89,0 – geçti | 87,6 – geçti | - |

**Girdi sınırı seçimi nasıl etkiliyor?** İki modelde de `MAX_GIRDI` 3 ya da 4 iken yukarıdaki iki model seçilir. 2 yapılırsa 2 aylık model aynı kalır; 4 aylıkta 45_4 + LIMIT3 seçilir ve OOT hatası %16,1 olur.

**Kısaca:** İki regresyon da OOT'de güncel modelden daha az hata yapıyor ve geçme notunu aşıyor. İkisi de çoğunlukla yüksek tahmin ediyor. Tahminde en ağır girdi PD'dir (standart katsayı payı %52 ve %57). 2 aylık model "tek girdiye bağımlı değil" kuralını sınırda geçiyor (%79,6; sınır %80). Validasyon 8 kohort olduğu için gerçekçi beklenti OOT hatasıdır. Eğitim başlangıcı (2023-06) ve logaritmasız regresyon istek üzerine seçildi; bu kararlar verilirken OOT sonucu biliniyordu, tarafsız sınav 2025-12 ve sonrasıdır. Ayar ya da veri değişirse güncel sonuç Bölüm 17'dedir.
