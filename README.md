# Kredi Riski Tahmininde Lojistik Regresyon

**Veri Madenciliği dönem ödevi** · Loan Prediction veri seti (Dream Housing Finance)

Kredi başvurularının **reddedilme riskini** ikili lojistik regresyonla modelliyoruz; hem hangi faktörlerin riski etkilediğini (odds oranları) hem de modelin tahmin gücünü ve karar eşiğini (ROC-AUC, karmaşıklık matrisi, maliyet analizi) raporluyoruz.

## Çıktılar

| Dosya | İçerik |
|---|---|
| `notebooks/kredi_riski_lojistik_regresyon.ipynb` | Ana çalışma: EDA, özellik mühendisliği, statsmodels + scikit-learn modellemesi, grafikler, yorumlar (çalıştırılmış çıktılarla) |
| `reports/rapor.pdf` | 3 sayfalık özet rapor (Typst kaynağı: `reports/rapor.typ`) |
| `reports/kredi_riski_lojistik_regresyon.html` | Notebook'un tarayıcıda okunabilir kopyası |
| `reports/figures/` | 8 grafik (PNG, 160 dpi): hedef dağılımı, eksik değerler, kategorik onay oranları, sayısal dağılımlar, korelasyon haritası, odds oranı orman grafiği, ROC + karmaşıklık matrisi, eşik–maliyet eğrisi |
| `data/processed/test_tahminleri.csv` | 367 test başvurusu için `risk_olasiligi` + iki eşiğe göre Onay/Ret kararı |
| `data/raw/` | Orijinal veri dosyaları (`train_ctrUa4K.csv`, `test_lAUu6dG.csv`, `sample_submission_49d68Cx.csv`) |

## Kısa özet

- **Veri:** 614 etiketli (onay %68,7 / ret %31,3) + 367 etiketsiz test başvurusu, 13 sütun. Hedef `risk = 1` ⇔ `Loan_Status = N`.
- **Nihai açıklayıcı model** (eğitim bölünmesi, n = 491):
  `risk ~ Credit_History + Married_Y + DebtToIncome + Property_Area` (AIC 460,5; pseudo R² 0,27)
- **Öne çıkan odds oranları:** kredi geçmişi OR 0,018 (ret odds'u ~55 kat düşük), evli OR 0,49, Semiurban OR 0,45 (Rural'a göre), kredi/yıllık gelir oranı OR 1,43. Malzeme: tam modelde VIF 4,8–7,9 ile çoklu bağlantı teşhis edildi (gelir ↔ kredi tutarı ↔ oran) ve model AIC ile sadeleştirildi.
- **Öngörü (test, n = 123):** ROC-AUC 0,754, doğruluk %81,3 (temel model %69,1); 5-kat CV ROC-AUC 0,78 ± 0,09.
- **Eşik:** 5:1 maliyet varsayımıyla (FN 50.000 TL / FP 10.000 TL) eğitim setinin kat-dışı tahminlerinden seçilen 0,20 eşiğinde test maliyeti 1,07 → 0,81 milyon TL, kaçırılan riskli 21 → 9.

## Klasör yapısı

```
logistik-regression/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                    # indirilen orijinal CSV'ler
│   └── processed/              # notebook'un ürettiği test_tahminleri.csv
├── notebooks/
│   └── kredi_riski_lojistik_regresyon.ipynb
├── scripts/
│   └── notebook_olustur.py     # notebook'u hücre hücre üreten betik
└── reports/
    ├── rapor.pdf / rapor.typ
    ├── kredi_riski_lojistik_regresyon.html
    └── figures/                # fig01 … fig08 (PNG)
```

## Yeniden üretme

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

# notebook'u üret ve çalıştır (grafikler + test_tahminleri.csv yeniden oluşur)
.venv/Scripts/python.exe scripts/notebook_olustur.py
.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace notebooks/kredi_riski_lojistik_regresyon.ipynb

# tarayıcı kopyası
.venv/Scripts/python.exe -m nbconvert --to html notebooks/kredi_riski_lojistik_regresyon.ipynb --output-dir reports
```

Notebook'u Jupyter/VS Code içinde açıp hücre hücre çalıştırmak da yeterli; tüm rastgelelik `SEED = 42` ile sabitlendi.

## Veri kaynağı

Veri seti Kaggle'daki *Loan Prediction Problem* yarışmasına (`altruist/loan-prediction`, kökeni Analytics Vidhya) aittir. Kaggle hesabı gerektirmeyen ayna olarak dosyalar IBM'in eğitim reposundan indirildi:

- https://github.com/IBM/Predict-loan-eligibility-using-IBM-Watson-Studio (`Dataset/` klasörü)

Değişkenler: `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount` (bin TL), `Loan_Amount_Term` (ay), `Credit_History` (1/0), `Property_Area`, hedef `Loan_Status` (Y/N).

## Notlar

- Notebook'taki tüm sayılar, grafikler ve yorumlar çalıştırılmış çıktılarla birebir doğrulandı.
- `DebtToIncome = LoanAmount × 1000 / (12 × TotalIncome)` olarak tanımlıdır (kredi tutarının yıllık toplam gelire oranı).
- Eksik değerler yalnızca eğitim bölünmesinden hesaplanan istatistiklerle doldurulur; `Credit_History` eksikleri, bu grubun onay oranı (%74) kredi geçmişi olanlara benzediği için mod değeri 1 ile doldurulur.
