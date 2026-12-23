// Kredi Riski Tahmininde Lojistik Regresyon — kısa özet rapor (Typst)
#set page(paper: "a4", margin: (x: 2.0cm, y: 2.0cm), numbering: "1 / 1")
#set text(lang: "tr", size: 10pt)
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 1.1em, below: 0.55em)[
  #text(size: 13.5pt, weight: "bold", fill: rgb("#191919"))[#it.body]
]
#show heading.where(level: 2): it => block(above: 0.9em, below: 0.4em)[
  #text(size: 11pt, weight: "bold", fill: rgb("#191919"))[#it.body]
]
#show figure.caption: it => text(size: 8.6pt, fill: rgb("#666666"))[#it.body]
#set table(stroke: none)
#let baslik-hucre = (fill: rgb("#eef5fe"), inset: 5pt)
#let hucre = (inset: 5pt)

#align(left)[
  #text(size: 19pt, weight: "bold", fill: rgb("#191919"))[Kredi Riski Tahmininde Lojistik Regresyon]
  #v(-0.35em)
  #text(size: 10.5pt, fill: rgb("#666666"))[Veri Madenciliği dönem ödevi · Loan Prediction veri seti (Dream Housing Finance)]
]
#v(0.4em)
#line(length: 100%, stroke: 0.6pt + rgb("#c2c2c2"))

#let mavi = rgb("#257de0")

*Özet.* Dream Housing Finance'nin kredi başvurularında *hangi faktörlerin reddedilme riskini artırdığını* ve *yeni bir başvurunun riskinin ne ölçüde öngörülebildiğini* ikili lojistik regresyonla inceledik. Hedefi "ret" olarak tanımladık (`risk = 1` ⇔ `Loan_Status = N`), böylece odds oranı 1'den büyük değişkenler riski artıran, küçük olanlar azaltan faktörler olur. Analiz `notebooks/kredi_riski_lojistik_regresyon.ipynb` dosyasındadır; tüm sayılar oradan doğrulanabilir.

= Veri ve keşifsel bulgular

Veri 614 etiketli (onay %68,7 / ret %31,3) ve 367 etiketsiz test başvurusundan oluşur (13 sütun). Sınıflar dengesiz olduğundan doğruluğun yanında duyarlılık, kesinlik, ROC-AUC ve maliyet bazlı eşik kullandık. En çarpıcı ilişkiler: kredi geçmişi olanlarda onay oranı %79,6, olmayanlarda %7,9; `Credit_History` alanı boş olan 50 başvuruda onay oranı %74 olduğundan eksikleri mod değeri 1 ile doldurduk. Gelir ve kredi tutarı sağa çok çarpık olduğu için log dönüşümü uyguladık; göreli borç yükü için `DebtToIncome = LoanAmount × 1000 / (12 × TotalIncome)` (kredi tutarının yıllık toplam gelire oranı) türettik. Veriyi sınıf oranını koruyarak %80/%20 böldük (491 eğitim / 123 test); doldurma istatistikleri yalnızca eğitim bölünmesinden hesaplandı.

= Açıklayıcı model (statsmodels)

Tüm aday değişkenlerle kurulan tam modelde gelir, kredi tutarı ve borç/gelir oranı birlikte anlamsız/ters işaretli çıktı: VIF değerleri 7,94 / 6,82 / 4,81. Bu üçü aynı bilgiyi taşıdığı için (log gelir ↔ log kredi r = 0,66; log gelir ↔ kredi/gelir r = −0,45) çoklu bağlantıyı AIC karşılaştırmalı sadeleştirmeyle çözdük:

#align(center)[
  #table(
    columns: (auto, auto, auto, auto, auto, auto),
    table.header([*Model*], [*Parametre*], [*AIC*], [*Pseudo R²*], [*LR testi p*], []),
    ..([Tam model (11 değişken)], [12], [467,0], [0,278], [5,2e-30], []),
    ..([Sade 1: kredi geçmişi + evlilik + bölge], [4], [463,5], [0,258], [5,6e-33], []),
    ..([Sade 2: Sade 1 + eğitim], [5], [463,3], [0,261], [1,2e-32], []),
    ..([*Sade 3: Sade 1 + kredi/gelir oranı*], [*5*], [*460,5*], [*0,266*], [*3,3e-33*], []),
    ..([Sade 4: Sade 1 + log kredi tutarı], [5], [464,2], [0,260], [2,0e-32], []),
    ..([Sade 5: Sade 1 + log gelir], [5], [465,5], [0,258], [3,7e-32], []),
  )
]
#v(0.3em)

*Nihai model* (eğitim bölünmesi, n = 491, AIC 460,5, pseudo R² 0,266):

#align(center)[
  #table(
    columns: (auto, auto, auto, auto),
    inset: 5pt,
    fill: (_, y) => if y == 0 { rgb("#eef5fe") } else { white },
    align: (left, right, right, right),
    table.header([*Değişken*], [*OR*], [*%95 GA*], [*p*]),
    [Kredi geçmişi (1 = var)], [0,018], [0,007 – 0,047], [< 0,001],
    [Evli], [0,492], [0,307 – 0,788], [0,003],
    [Kredi / yıllık gelir], [1,434], [1,038 – 1,981], [0,029],
    [Semiurban (Rural'a göre)], [0,446], [0,246 – 0,806], [0,008],
    [Urban (Rural'a göre)], [0,892], [0,513 – 1,552], [0,686],
  )
]
#v(0.1em)
#text(size: 8.8pt, fill: rgb("#666666"))[OR = odds oranı; 1'den küçük olanlar riski azaltan, büyük olanlar artıran etkiler (diğer değişkenler sabitken bir birim değişim için).]

Odds oranı yorumu: kredi geçmişi olan başvurularda ret odds'u yaklaşık *55 kat* daha düşüktür (1 / 0,018). Evlilerde ret odds'u %51 daha düşük; Semiurban bölge Rural'a göre riski %55 azaltıyor (Urban ile Rural arasında anlamlı fark yok). Kredi/yıllık gelir oranı 1 birim arttığında ret odds'u %43 artıyor (oran 2 → 4 olursa odds ≈ 1,43² ≈ 2,06 katına çıkar). Örnek profiller modelin olasılık ölçeğini gösteriyor: kredi geçmişi olmayan, bekâr, Rural bir başvuruda tahmini ret olasılığı %96,8 iken; kredi geçmişi olan, evli, Semiurban bir başvuruda %10,8'e iniyor.

#figure(
  image("figures/fig06_odds_orani_orman_grafigi.png", width: 100%),
  caption: [Şekil 1 — Nihai modelin odds oranları ve %95 güven aralıkları (log ölçek). Çizgi 1'i kesmeyenler anlamlı; Urban anlamsız (gri).],
)

= Öngörü modeli ve değerlendirme (scikit-learn)

Aynı değişkenlerle kurulan `Pipeline` (eksik doldurma + ölçekleme + one-hot + lojistik regresyon) eğitim setinde 5 katlı çapraz doğrulamada ROC-AUC 0,78 ± 0,09 (katlar 0,67–0,93), doğruluk %80,9 ± 4,8 verdi. Hiç dokunulmayan test bölünmesinde (n = 123, 38 riskli): ROC-AUC 0,754; eşik 0,50'de doğruluk %81,3 (temel model "herkesi onayla" %69,1), kesinlik %89,5, duyarlılık %44,7. Model kesin olduğunda haklı ama riskli başvuruların yarısından fazlasını kaçırıyor; bunun nedeni eşiğin 0,50 olması.

#figure(
  image("figures/fig07_roc_ve_karmasiklik_matrisi.png", width: 100%),
  caption: [Şekil 2 — Test bölünmesinde ROC eğrisi ve 0,50 eşiğindeki karmaşıklık matrisi (TN 83, FP 2, FN 21, TP 17).],
)

= Karar eşiği ve maliyet analizi

Kredi riskinde hatalar simetrik değildir: riskliyi onaylamak (FN) batık kredi zararına, iyi müşteriyi reddetmek (FP) kaçırılan kâra yol açar. Varsayım: C_FN = 50.000 TL, C_FP = 10.000 TL; Bayes-optimal eşik `C_FP / (C_FP + C_FN) ≈ 0,167`. Aday eşikleri eğitim setinin kat-dışı (out-of-fold) tahminleriyle tarayıp maliyeti en aza indiren eşiği 0,20 olarak bulduk; test sonuçları:

#block(breakable: false)[
  #align(center)[
    #table(
      columns: (auto, auto, auto),
      inset: 5pt,
      fill: (_, y) => if y == 0 { rgb("#eef5fe") } else { white },
      align: (left, right, right),
      table.header([*Test (n = 123)*], [*Eşik 0,50*], [*Eşik 0,20*]),
      [Kaçırılan riskli (FN) / yakalanan (TP)], [21 / 17], [9 / 29],
      [Gereksiz ret (FP)], [2], [36],
      [Duyarlılık], [0,447], [0,763],
      [Kesinlik], [0,895], [0,446],
      [Doğruluk], [0,813], [0,634],
      [Beklenen maliyet], [1,07 mn TL], [0,81 mn TL],
    )
  ]
]
#v(0.2em)
Eşik 0,20'de doğruluk düşüyor (%81,3 → %63,4) ama daha pahalı hata türü olan kaçırılan riskli 21'den 9'a iniyor ve test maliyeti %24 azalıyor. Eğitim setinde de maliyet 4,46 → 2,94 milyon TL'ye düşüyor (eğri Şekil 3). Optimal eşik, maliyet oranı değiştikçe `C_FP / (C_FP + C_FN)` formülüyle yeniden hesaplanmalıdır.

#figure(
  image("figures/fig08_esik_maliyet_egrisi.png", width: 92%),
  caption: [Şekil 3 — Eşik–maliyet eğrisi (eğitim seti, kat-dışı tahminler). Eğri basamaklı: eşik her olasılık değerini geçtiğinde kararlar topluca değişir.],
)

= Sonuç, sınırlılıklar ve öneriler

*Bulgular.* (1) Kredi geçmişi açık ara en güçlü belirleyici (OR 0,018). (2) Evlilik ve Semiurban bölge riski düşürüyor. (3) Kredi/yıllık gelir oranı riski artırıyor (OR 1,43). (4) Gelir, kredi tutarı, vade, eğitim, cinsiyet, serbest çalışan olma ve bağımlı sayısı bu örneklemde bağımsız katkı sağlamadı; tam modeldeki tuhaf işaretler çoklu bağlantıdan kaynaklanıyordu. (5) Test ROC-AUC 0,754, doğruluk %81,3. (6) Eşik 0,50 risklilerin çoğunu kaçırıyor; maliyet duyarlı 0,20 eşiği test maliyetini 1,07 → 0,81 milyon TL'ye indiriyor.

*Sınırlılıklar.* Örneklem küçük (491 eğitim / 123 test) ve tek bölünmeye dayanıyor; katlar arası ROC-AUC 0,09 oynuyor, bu yüzden sınırda kalan katsayılar örnekleme duyarlı olabilir. `Credit_History` eksikleri mod (1) ile dolduruldu. Maliyet değerleri varsayımdır. Veri gözlemseldir; bulgular ilişki gösterir, nedensellik değil.

*Öneriler.* Kredi geçmişi doğrulamasını başvuru sürecinin zorunlu adımı yapmak; geçmişi olmayan segment için ayrı değerlendirme akışı (ek teminat, düşük limit) tasarlamak; modeli nihai ret kararı yerine insan incelemesine öncelik sırası vermek için kullanmak; karar eşiğini batık zararı / kaçırılan kâr oranına göre güncellemek; daha fazla veri ve gelir doğrulaması, mevcut borç gibi ek değişkenlerle modeli yenilemek.

#v(0.4em)
#line(length: 100%, stroke: 0.6pt + rgb("#c2c2c2"))
#text(size: 8.6pt, fill: rgb("#666666"))[
  Veri: Loan Prediction (Dream Housing Finance) — Kaggle `altruist/loan-prediction`; kullanılan kopya IBM eğitim reposu (`Dataset/`). Tüm analiz, grafikler ve test seti tahminleri (`data/processed/test_tahminleri.csv`) `notebooks/kredi_riski_lojistik_regresyon.ipynb` tarafından üretilir.
]
