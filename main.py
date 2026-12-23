
**Amaç:** Bir kohortun 12. ayda 90+ gecikmeye düşen tutar oranını (**90_12**) aylar önceden, trendi kaçırmadan tahmin etmek. v14 üzerine kuruldu; Claude Code ve Antigravity modelleri ayrı ayrı kodlayıp aynı sayılara ulaştı.

**Ana bulgu:** Gecikmenin ne kadarının 90+'ya döndüğü sabit değil, **faizin değişimiyle** oynuyor. Faiz hızla artınca dönüşüm yükseliyor (2023), düşünce azalıyor (2025).

| Model | Formül yapısı | Ne zaman tahmin verir | Validasyon WMAPE | OOT WMAPE | Trend yönü (val.) |
|---|---|---|---:|---:|---:|
| **Ana** | ½ Ridge(30_2) + ½ Faizli dönüşüm(30_4) | 4. ay | %4,7 | %4,7 | %100 |
| **Erken** (yeni) | ½ Ridge(45_3) + ½ Faizli dönüşüm(20_3) | 3. ay | %4,8 | %4,0 | %93 |
| **Makrosuz** | Ridge(30_2, 60_6) | 6. ay | %9,2 | %6,4 | %96 |
| *Eski Erken (kıyas)* | *½ Ridge(20_2) + ½ Faizli dönüşüm(20_2)* | *2. ay* | *%6,9* | *%5,9* | *%93* |
| *v21 (kıyas)* | *30_2 + KKB* | *2. ay* | *%12,1* | *%19,9* | |

**Aralık 2026 güncellemesi: 8 yeni öncül** (45_2, 20_3, 45_3, 20_4, 45_4, 75_4, 45_5, 45_6)

* **Erken değişti:** 45_3 ve 20_3 ile Ana'nın doğruluğuna **1 ay önce** ulaşıyor.
* **Ana değişmedi:** Kâğıt üstünde daha iyi görünen `½R(45_3) + ½F(20_4)` (%4,0 / %4,1) alınmadı. İki parçası zıt yönde yaklaşık %20 yanılıyor, sonuç bu hatalar birbirini götürdüğü için iyi çıkıyor.
* **Makrosuz değişmedi:** 45_6 validasyonda daha iyi (%7,1), ama OOT'de altı kohortun beşinde yüksek tahmin etti (%12,2).
* 45_2 ve 75_4 ek fayda sağlamadı.

**Kullanım:** Resmi tahmin Ana modeldir. 4. ayı dolmamış kohort için Erken'e bakılır. Makrosuz sigortadır: Ana'dan belirgin ayrışırsa faiz ilişkisi sorgulanır.

**Bilinmesi gereken sınırlar**

1. **Validasyon hatası iyimserdir.** Modeller 9.549 aday arasından seçildi. Canlıda olağan dönemde **%6-8** beklenmeli. Seçim de geçmişte, kohort kohort yapılsaydı yeni öncüllerle hata %12-14'e çıkardı; bu yüzden model her ay yeniden seçilmemeli.
2. **OOT kolay bir dönemdi:** yalnız 6 kohort ve seviye yatay. 2022-07'den sonraki kohortların düz ortalaması bile orada %6,0 hata verir. OOT sonuçları çalışma sırasında görüldüğü ve veto için kullanıldığı için gerçek sınav 2025-12 ve sonrasıdır.
3. **Üç model de 2025-12'de düşük kalacak.** 90+ oranı kohort içinde yalnız artar; 11. ayda %1,96 olmuş. Ana %1,71 (hata en az %13), Erken %1,67, Makrosuz %1,84 diyor. 2026-01 de 10. ayda %1,73: Erken'i (%1,67) geçti, Ana'nın (%1,74) sınırında. Faiz düşerken dönüşüm beklenen kadar düşmüyor olabilir: 2025-12 – 2026-05 için **Ana ile Makrosuz'a birlikte bakılmalı**. Bu bilgi model seçiminde kullanılmadı.
4. **Erken iki zıt sapmanın dengesine dayanıyor:** 2024 sonundan beri 45_3 parçası yaklaşık %12-15 yüksek, 20_3 parçası %11-17 düşük. Denge bozulursa hata büyür (Bölüm 16).
5. **2021 başına bağımlılık:** İlk aylar çıkarılırsa V1 hatası belirgin artar, V2, V3 ve OOT neredeyse değişmez. Sebep: 2023'ten önceki tek faiz artışı o aylardadır.
6. **2026-07 – 2026-09 öncülleri eğitimde görülmemiş kadar yüksek.** Bu kohortların tahmini (%2,5-2,7) yön olarak okunmalı, seviye olarak temkinli kullanılmalı.
7. **Makrosuz modelde KKB bilerek dışarıda.** Bu karar v21'in 2025'teki fazla tahmini görüldükten sonra alındı.
