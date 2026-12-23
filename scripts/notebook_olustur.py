"""Ana ödev notebook'unu hücre hücre kurar.

Kullanım:
    .venv/Scripts/python.exe scripts/notebook_olustur.py
    .venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace notebooks/kredi_riski_lojistik_regresyon.ipynb
"""
from pathlib import Path

import nbformat as nbf

KOK = Path(__file__).resolve().parent.parent
CIKTI = KOK / "notebooks" / "kredi_riski_lojistik_regresyon.ipynb"

HUCReler = []


def md(metin):
    HUCReler.append(("md", metin))


def kod(metin):
    HUCReler.append(("code", metin))


# ---------------------------------------------------------------------------
# 0. Başlık
# ---------------------------------------------------------------------------
md(r"""# Kredi Riski Tahmininde Lojistik Regresyon

**Veri Madenciliği Dönem Ödevi** · Loan Prediction veri seti (Dream Housing Finance)

Bu çalışmada kredi başvurularının **reddedilme riskini** lojistik regresyonla modelliyoruz. İki soruya yanıt arıyoruz:

1. **Açıklama:** Hangi faktörler bir başvurunun reddedilme olasılığını artırıyor? (odds oranları)
2. **Tahmin:** Yeni bir başvurunun riskini ne kadar isabetle öngörebiliriz ve karar eşiği ne olmalı? (ROC-AUC, karmaşıklık matrisi, maliyet analizi)

| | |
|---|---|
| **Veri** | `train_ctrUa4K.csv` (614 satır) ve `test_lAUu6dG.csv` (367 satır) |
| **Hedef** | `risk = 1` → başvuru reddedildi (`Loan_Status = N`), `risk = 0` → onaylandı (`Y`) |
| **Yöntem** | İkili lojistik regresyon (statsmodels ve scikit-learn) |
| **Çıktılar** | Odds oranı tablosu ve orman grafiği, ROC eğrisi, karmaşıklık matrisi, maliyet-optimal eşik, test seti tahmin dosyası |

Hedefi "ret" (risk) olarak tanımladık; böylece odds oranı **1'den büyük** olan değişkenler riski artıran, **1'den küçük** olanlar riski azaltan faktörler olarak okunur.

**İçindekiler**

1. Veri yükleme ve tanıma
2. Keşifsel veri analizi (EDA)
3. Özellik mühendisliği, ön işleme ve eğitim/test bölünmesi
4. Açıklayıcı model: lojistik regresyon (statsmodels)
5. Öngörü modeli ve değerlendirme (scikit-learn)
6. Karar eşiği ve maliyet analizi
7. Sonuç, sınırlılıklar ve öneriler
8. Test seti tahminleri
""")

# ---------------------------------------------------------------------------
# 0.1 Kurulum ve görsel ayarlar
# ---------------------------------------------------------------------------
kod(r"""from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

%matplotlib inline
warnings.filterwarnings('ignore')
pd.set_option('display.width', 140)

# --- yollar ---
ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
DATA_RAW = ROOT / 'data' / 'raw'
DATA_PROCESSED = ROOT / 'data' / 'processed'
FIG_DIR = ROOT / 'reports' / 'figures'
for klasor in (DATA_PROCESSED, FIG_DIR):
    klasor.mkdir(parents=True, exist_ok=True)

SEED = 42

# --- görsel kimlik: açık zemin, doğrulanmış kategorik palet (mavi / turuncu / su yeşili) ---
SURFACE = '#ffffff'
INK, INK2 = '#191919', '#666666'
GRID, AXIS = '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'      # sınıf 0 / sınıf 1 / üçüncü seri
NEUTRAL = '#9c9c9c'                                        # anlamsız (de-emphasis)

mpl.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.edgecolor': AXIS, 'axes.linewidth': 1.0,
    'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'grid.linestyle': '-', 'axes.axisbelow': True,
    'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.labelcolor': INK2, 'axes.labelsize': 9.5,
    'axes.titlelocation': 'left', 'axes.titlesize': 11, 'axes.titleweight': 'bold',
    'axes.titlecolor': INK, 'axes.titlepad': 10,
    'legend.frameon': False, 'legend.fontsize': 9, 'legend.labelcolor': INK,
    'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
})


def kaydet(fig, ad):
    fig.savefig(FIG_DIR / ad)
    print(f'kaydedildi: reports/figures/{ad}')


def baslik(ax, ana, alt=None, pad=None, boyut=11.5):
    # Sol hizalı ana başlık + isteğe bağlı açıklama satırı (eksen üstünde)
    ax.set_title(ana, loc='left', pad=(26 if alt else 10) if pad is None else pad,
                 fontsize=boyut, fontweight='bold', color=INK)
    if alt:
        ax.text(0.0, 1.02, alt, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=9.3, color=INK2)""")

# ---------------------------------------------------------------------------
# 1. Veri yükleme ve tanıma
# ---------------------------------------------------------------------------
md(r"""## 1. Veri yükleme ve tanıma

Veri iki dosyadan oluşuyor: etiketli eğitim dosyası (614 başvuru) ve etiketsiz test dosyası (367 başvuru). Asıl modelleme bölünmesini (eğitim/doğrulama) etiketli dosyanın **içinden** kendimiz yapacağız; ayrı test dosyası en sonda yeni başvurular için tahmin üretmekte kullanılacak.""")

kod(r"""egitim_ham = pd.read_csv(DATA_RAW / 'train_ctrUa4K.csv')
test_ham = pd.read_csv(DATA_RAW / 'test_lAUu6dG.csv')
print(f'Eğitim dosyası: {egitim_ham.shape[0]} satır × {egitim_ham.shape[1]} sütun')
print(f'Test dosyası:   {test_ham.shape[0]} satır × {test_ham.shape[1]} sütun')
egitim_ham.head()""")

md(r"""| Sütun | Açıklama |
|---|---|
| `Loan_ID` | Başvuru kimliği (modelde kullanılmaz) |
| `Gender` | Cinsiyet (Male / Female) |
| `Married` | Medeni hal (Yes / No) |
| `Dependents` | Bakmakla yükümlü kişi sayısı (0, 1, 2, 3+) |
| `Education` | Eğitim (Graduate / Not Graduate) |
| `Self_Employed` | Serbest çalışan mı (Yes / No) |
| `ApplicantIncome` | Başvurucu aylık geliri (TL) |
| `CoapplicantIncome` | Eş başvurucu aylık geliri (TL) |
| `LoanAmount` | İstenen kredi tutarı (bin TL) |
| `Loan_Amount_Term` | Vade (ay) |
| `Credit_History` | Kredi geçmişi (1 = var, 0 = yok) |
| `Property_Area` | Gayrimenkul bölgesi (Rural / Semiurban / Urban) |
| `Loan_Status` | **Hedef:** kredi onayı (Y / N) |""")

kod(r"""ozet = pd.DataFrame({
    'veri tipi': egitim_ham.dtypes.astype(str),
    'tekil değer': egitim_ham.nunique(),
    'eksik (eğitim)': egitim_ham.isna().sum(),
    'eksik (test)': test_ham.isna().sum().reindex(egitim_ham.columns).fillna(0).astype(int),
})
ozet['örnek değer'] = [egitim_ham[c].dropna().iloc[0] for c in ozet.index]
ozet = ozet.reindex(egitim_ham.columns)
ozet""")

kod(r"""hedef = egitim_ham['Loan_Status'].value_counts()
print(hedef.to_string())
print(f"\nOnay oranı: %{hedef['Y'] / len(egitim_ham) * 100:.1f}  |  Ret oranı (risk): %{hedef['N'] / len(egitim_ham) * 100:.1f}")""")

md(r"""Sınıflar dengeli değil (yaklaşık %69 onay / %31 ret). Bu yüzden değerlendirmede **doğruluk (accuracy) tek başına yeterli olmayacak**: "herkesi onayla" diyen bir model bile %69 doğruluğa ulaşır. Duyarlılık (recall), kesinlik (precision), ROC-AUC ve maliyet bazlı eşik analizini birlikte kullanacağız.

## 2. Keşifsel veri analizi (EDA)

Üç şeye bakıyoruz: (i) hedef dağılımı ve eksik değerler, (ii) kategorik değişkenlerin onay oranıyla ilişkisi, (iii) sayısal değişkenlerin dağılımı.""")

# ---------------------------------------------------------------------------
# 2. EDA: fig01 + fig02
# ---------------------------------------------------------------------------
kod(r"""# --- Şekil 1: hedef değişken dağılımı ---
sira = ['Y', 'N']
etiketler = {'Y': 'Onaylandı', 'N': 'Reddedildi'}
deger = egitim_ham['Loan_Status'].value_counts().reindex(sira)

fig, ax = plt.subplots(figsize=(6.6, 2.5))
y = np.arange(len(sira))[::-1]
ax.barh(y, deger.values, height=0.52, color=[BLUE, ORANGE])
for yi, v in zip(y, deger.values):
    ax.text(v + 6, yi, f'{v}', va='center', ha='left', color=INK, fontsize=10, fontweight='bold')
ax.set_yticks(y)
ax.set_yticklabels([f'{etiketler[s]}  (%{deger[s] / len(egitim_ham) * 100:.1f})'.replace('.', ',') for s in sira],
                   color=INK, fontsize=10)
ax.set_xlim(0, deger.max() * 1.22)
ax.set_xlabel('Başvuru sayısı')
ax.xaxis.grid(True)
ax.tick_params(axis='y', length=0)
baslik(ax, 'Hedef değişken: kredi onayı', 'Eğitim dosyası (n = 614). Sınıflar dengesiz: ret oranı %31,3.')
kaydet(fig, 'fig01_hedef_dagilimi.png')
plt.show()""")

kod(r"""# --- Şekil 2: eksik değerler ---
eksik = egitim_ham.isna().sum()
eksik = eksik[eksik > 0].sort_values()

fig, ax = plt.subplots(figsize=(6.8, 2.9))
y = np.arange(len(eksik))
ax.barh(y, eksik.values, height=0.55, color=BLUE)
for yi, v in zip(y, eksik.values):
    ax.text(v + 0.8, yi, f'{v}', va='center', ha='left', color=INK, fontsize=9.5)
ax.set_yticks(y)
ax.set_yticklabels([f'{c}  (%{v / len(egitim_ham) * 100:.1f})'.replace('.', ',') for c, v in eksik.items()],
                   color=INK)
ax.set_xlim(0, eksik.max() * 1.22)
ax.set_xlabel('Eksik değer sayısı')
ax.xaxis.grid(True)
ax.tick_params(axis='y', length=0)
baslik(ax, 'Eksik değerler', f'7 sütunda toplam {int(eksik.sum())} eksik hücre; yan yazı o sütunun eksik yüzdesi.')
kaydet(fig, 'fig02_eksik_degerler.png')
plt.show()""")

md(r"""Eksik değerler hiçbir sütunda %10'u geçmiyor ama `Credit_History` (50 eksik), `Self_Employed` (32) ve `LoanAmount` (22) ön işlemede ele alınmalı. Dikkat çekici bir ayrıntı: `Credit_History` alanı **boş** olan 50 başvurunun onay oranı **%74** — bu, kredi geçmişi olanların oranına (%79,6) yakın, kredi geçmişi olmayanlardan (%7,9) tamamen farklı. Yani bu eksikliği "kredi geçmişi yok" gibi okumak yanlış olur; çoğunluk değeri olan `1` (var) ile doldurmak veriyle uyumlu.""")

# ---------------------------------------------------------------------------
# 2. EDA: fig03 kategorik onay oranları
# ---------------------------------------------------------------------------
kod(r"""# --- Şekil 3: kategorik değişkenlere göre onay oranı ---
kategorik = [
    ('Credit_History', ['Yok', 'Var', 'Eksik']),
    ('Property_Area', ['Rural', 'Semiurban', 'Urban']),
    ('Married', ['No', 'Yes', 'Eksik']),
    ('Education', ['Graduate', 'Not Graduate']),
    ('Dependents', ['0', '1', '2', '3+', 'Eksik']),
    ('Self_Employed', ['No', 'Yes', 'Eksik']),
    ('Gender', ['Female', 'Male', 'Eksik']),
]
genel = (egitim_ham['Loan_Status'] == 'Y').mean() * 100

fig, eksenler = plt.subplots(2, 4, figsize=(11.0, 5.6))
for ax, (sutun, sira_k) in zip(eksenler.ravel(), kategorik):
    if sutun == 'Credit_History':
        s = egitim_ham[sutun].map({1.0: 'Var', 0.0: 'Yok'}).fillna('Eksik')
    else:
        s = egitim_ham[sutun].fillna('Eksik')
    oran = (egitim_ham['Loan_Status'] == 'Y').groupby(s).mean().reindex(sira_k) * 100
    x = np.arange(len(sira_k))
    ax.bar(x, oran.values, width=0.58, color=BLUE)
    for xi, v in zip(x, oran.values):
        ax.text(xi, v + 2, f'%{v:.1f}'.replace('.', ','), ha='center', va='bottom', fontsize=8.2, color=INK,
                bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.7))
    ax.axhline(genel, color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=0)
    if sutun == 'Credit_History':
        ax.text(-0.42, genel + 3.5, f'Genel: %{genel:.1f}'.replace('.', ','), ha='left', va='bottom',
                fontsize=8.0, color=INK2, bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(sira_k, fontsize=8.2)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True)
    ax.tick_params(axis='x', length=0)
    ax.set_title(sutun, loc='left', fontsize=10, fontweight='bold', color=INK, pad=8)
eksenler.ravel()[-1].axis('off')

fig.suptitle('Kategorik değişkenlere göre onay oranı (%)', x=0.01, y=1.055, ha='left',
             fontsize=13, fontweight='bold', color=INK)
fig.text(0.01, 0.982, 'Kesikli çizgi: genel onay oranı (%68,7). "Eksik": o değişkende değeri olmayan başvurular.',
         fontsize=9.3, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.925))
kaydet(fig, 'fig03_kategorik_onay_oranlari.png')
plt.show()""")

md(r"""En çarpıcı fark `Credit_History`'de: kredi geçmişi olmayanlarda onay oranı %7,9 iken kredi geçmişi olanlarda %79,6. `Property_Area`'da Semiurban (%76,8) Rural'dan (%61,5) belirgin biçimde yüksek; evliler (%71,6) bekârlardan (%62,9), mezunlar (%70,8) mezun olmayanlardan (%61,2) biraz daha yüksek. Cinsiyet, serbest çalışan olma ve bağımlı sayısındaki farklar küçük. Ama bu tek tek bakış yanıltıcı olabilir: asıl soru, her değişkenin **diğerlerinden bağımsız** katkısı — onu lojistik regresyon gösterecek.""")

# ---------------------------------------------------------------------------
# 2. EDA: fig04 sayısal dağılımlar
# ---------------------------------------------------------------------------
kod(r"""# --- Şekil 4: sayısal değişkenlerin ham ve log dönüşümlü dağılımı ---
from scipy.stats import skew

sayisal = [
    ('Toplam gelir (aylık, TL)', egitim_ham['ApplicantIncome'] + egitim_ham['CoapplicantIncome']),
    ('Kredi tutarı (bin TL)', egitim_ham['LoanAmount']),
]
fig, eksenler = plt.subplots(2, 2, figsize=(10.2, 5.6))
for j, (ad, seri) in enumerate(sayisal):
    ham = seri.dropna()
    log = np.log1p(ham)
    ust, alt = eksenler[0, j], eksenler[1, j]
    ust.hist(ham, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
    ust.set_title(f'{ad} — ham', loc='left', fontsize=10, fontweight='bold', color=INK, pad=8)
    ust.text(0.98, 0.92, f'çarpıklık = {skew(ham):.1f}'.replace('.', ','), transform=ust.transAxes,
             ha='right', va='top', fontsize=9, color=INK2)
    alt.hist(log, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
    alt.set_title('log(1 + x) dönüşümü', loc='left', fontsize=10, fontweight='bold', color=INK, pad=8)
    alt.text(0.98, 0.92, f'çarpıklık = {skew(log):.2f}'.replace('.', ','), transform=alt.transAxes,
             ha='right', va='top', fontsize=9, color=INK2)
    for ax in (ust, alt):
        ax.yaxis.grid(True)
        ax.tick_params(axis='x', length=0)
        ax.set_ylabel('Sıklık', fontsize=8.5)

fig.suptitle('Sayısal değişkenlerin dağılımı: ham ve log dönüşümlü', x=0.01, y=1.055, ha='left',
             fontsize=13, fontweight='bold', color=INK)
fig.text(0.01, 0.982, 'Gelir ve kredi tutarı sağa çok çarpık; log(1 + x) çarpıklığı büyük ölçüde gideriyor ve uç değerlerin kaldıraç etkisini azaltıyor.',
         fontsize=9.3, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.925))
kaydet(fig, 'fig04_sayisal_dagilimlar.png')
plt.show()""")

md(r"""Gelir (çarpıklık ≈ 5,6) ve kredi tutarı (≈ 2,7) sağa çok çarpık: birkaç çok yüksek gelirli başvuru ortalamayı ve dolayısıyla modeli kendine çekebilir. Log dönüşümüyle çarpıklık 1,1'e ve −0,2'ye iniyor, dağılımlar simetrikleşiyor; bu yüzden gelir ve kredi tutarını modelde **log ölçeğinde** kullanacağız.

## 3. Özellik mühendisliği, ön işleme ve eğitim/test bölünmesi

Modelde kullanacağımız türetilmiş değişkenler:

- **Hedef:** `risk = 1` eğer `Loan_Status = N` (reddedildi), aksi halde 0.
- `TotalIncome = ApplicantIncome + CoapplicantIncome` → `log_TotalIncome = log(1 + TotalIncome)`
- `log_LoanAmount = log(1 + LoanAmount)`
- `DebtToIncome = LoanAmount × 1000 / (12 × TotalIncome)` → **kredi tutarının yıllık toplam gelire oranı** (ör. 2,0 = kredi, yıllık gelirin 2 katı)
- `TermYears = Loan_Amount_Term / 12` → vade (yıl)
- İkili göstergeler: `Married_Y` (evli = 1), `Not_Graduate` (mezun değil = 1), `SelfEmp_Y` (serbest çalışan = 1), `Male` (erkek = 1); `Dependents_num` (`3+` → 3)
- `Loan_ID` modelde kullanılmaz (sadece kimlik).

Göreli borç yükü neden önemli? 10.000 TL aylık geliri olan biri için 200 bin TL kredi ile 50.000 TL geliri olan biri için aynı kredi aynı yük değildir; `DebtToIncome` bu göreli yükü ölçer.""")

kod(r"""def ozellik_uret(veri):
    v = veri.copy()
    v['Dependents_num'] = pd.to_numeric(v['Dependents'].replace('3+', '3'), errors='coerce')
    v['TotalIncome'] = v['ApplicantIncome'] + v['CoapplicantIncome']
    v['log_TotalIncome'] = np.log1p(v['TotalIncome'])
    v['log_LoanAmount'] = np.log1p(v['LoanAmount'])
    v['DebtToIncome'] = v['LoanAmount'] * 1000 / (v['TotalIncome'] * 12)
    v['TermYears'] = v['Loan_Amount_Term'] / 12
    # map() kullanıyoruz: eksik değerler NaN olarak kalsın, doldurma adımı onları mod ile doldursun
    v['Married_Y'] = v['Married'].map({'Yes': 1.0, 'No': 0.0})
    v['Not_Graduate'] = v['Education'].map({'Not Graduate': 1.0, 'Graduate': 0.0})
    v['SelfEmp_Y'] = v['Self_Employed'].map({'Yes': 1.0, 'No': 0.0})
    v['Male'] = v['Gender'].map({'Male': 1.0, 'Female': 0.0})
    return v


veri = ozellik_uret(egitim_ham)
veri['risk'] = (veri['Loan_Status'] == 'N').astype(int)
veri[['Loan_ID', 'risk', 'TotalIncome', 'log_TotalIncome', 'DebtToIncome', 'TermYears']].head()""")

kod(r"""from sklearn.model_selection import train_test_split

# Sınıf oranını koruyan (stratified) %80 / %20 bölünme; test setine hiçbir şekilde bakmayacağız
EGITIM, TEST = train_test_split(veri, test_size=0.2, stratify=veri['risk'], random_state=SEED)
print(f'Eğitim: {len(EGITIM)} satır (%{EGITIM["risk"].mean() * 100:.1f} riskli)  |  '
      f'Test: {len(TEST)} satır (%{TEST["risk"].mean() * 100:.1f} riskli)')

MEDYAN_SUTUNLAR = ['Dependents_num', 'log_TotalIncome', 'log_LoanAmount', 'DebtToIncome', 'TermYears']
MOD_SUTUNLAR = ['Credit_History', 'Property_Area', 'Not_Graduate', 'Married_Y', 'SelfEmp_Y', 'Male']


def eksik_doldur(e, t):
    # Doldurma değerleri yalnızca eğitim setinden hesaplanır, test setine aynen uygulanır (sızıntı önlenir)
    e, t = e.copy(), t.copy()
    for c in MEDYAN_SUTUNLAR:
        d = e[c].median()
        e[c] = e[c].fillna(d)
        t[c] = t[c].fillna(d)
    for c in MOD_SUTUNLAR:
        d = e[c].mode()[0]
        e[c] = e[c].fillna(d)
        t[c] = t[c].fillna(d)
    return e, t


egitim, test = eksik_doldur(EGITIM, TEST)
print('Eğitim setindeki eksikler (doldurma öncesi):',
      EGITIM[MEDYAN_SUTUNLAR + MOD_SUTUNLAR].isna().sum()[lambda s: s > 0].to_dict())
print('Medyanlar (eğitimden):', {c: round(float(EGITIM[c].median()), 2) for c in MEDYAN_SUTUNLAR})
print('Modlar (eğitimden):', {c: (float(EGITIM[c].mode()[0]) if EGITIM[c].dtype.kind == 'f' else str(EGITIM[c].mode()[0]))
                            for c in MOD_SUTUNLAR})
print('Doldurma sonrası kalan eksik hücre (model sütunları) — eğitim:',
      int(egitim[MEDYAN_SUTUNLAR + MOD_SUTUNLAR].isna().sum().sum()),
      '| test:', int(test[MEDYAN_SUTUNLAR + MOD_SUTUNLAR].isna().sum().sum()))""")

md(r"""**Eksik değer doldurma stratejisi** (istatistikler yalnızca eğitim bölünmesinden hesaplanır; test setine aynı değerler uygulanır — veri sızıntısını önlemek için):

| Sütun(lar) | Eksik (614 satırlık dosya) | Strateji | Gerekçe |
|---|---|---|---|
| `Credit_History` | 50 | mod = 1 (var) | Eksik olanların onay oranı %74; kredi geçmişi olanlara (%79,6) benziyor, olmayanlara (%7,9) benzemiyor |
| `LoanAmount` → `log_LoanAmount`, `DebtToIncome` | 22 | medyan | Çarpık dağılım; medyan uç değerlerden etkilenmez |
| `Loan_Amount_Term` → `TermYears` | 14 | medyan (30 yıl) | Vakaların büyük çoğunluğu 360 ay |
| `Dependents` → `Dependents_num` | 15 | medyan (0) | — |
| `Gender`, `Married`, `Self_Employed` | 13 / 3 / 32 | mod | Kategorik değişkende en sık görülen değer |

`log_TotalIncome` türetilmiş hâliyle eksiksizdir (gelir sütunlarında eksik yok).""")

# ---------------------------------------------------------------------------
# 3. fig05 korelasyon haritası
# ---------------------------------------------------------------------------
kod(r"""# --- Şekil 5: korelasyon ısı haritası (eğitim bölünmesi, doldurulmuş) ---
korelasyon_sutunlari = {
    'risk': 'Ret (risk)', 'Credit_History': 'Kredi geçmişi', 'Married_Y': 'Evli',
    'Not_Graduate': 'Mezun değil', 'Dependents_num': 'Bağımlı sayısı',
    'log_TotalIncome': 'log gelir', 'log_LoanAmount': 'log kredi',
    'DebtToIncome': 'Kredi/gelir', 'TermYears': 'Vade (yıl)',
}
k = egitim[list(korelasyon_sutunlari)].rename(columns=korelasyon_sutunlari).corr()

# Iraksak (diverging) palet: kırmızı (negatif) ↔ nötr gri (0) ↔ mavi (pozitif)
mavi_kirmizi = LinearSegmentedColormap.from_list('mavi_kirmizi', [
    (0.00, '#7a1617'), (0.25, '#ec4647'), (0.425, '#f6d5d5'), (0.50, '#efefef'),
    (0.575, '#d6e8fc'), (0.75, '#257de0'), (1.00, '#0b3a7a'),
])

fig, ax = plt.subplots(figsize=(7.8, 6.5))
im = ax.imshow(k.values, cmap=mavi_kirmizi, vmin=-1, vmax=1)
n = len(k)
for i in range(n):
    for j in range(n):
        r = k.values[i, j]
        ax.text(j, i, f'{r:.2f}'.replace('.', ','), ha='center', va='center', fontsize=8.3,
                color=SURFACE if abs(r) >= 0.75 else INK)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(k.columns, rotation=40, ha='right', color=INK, fontsize=8.5)
ax.set_yticklabels(k.index, color=INK, fontsize=8.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, colors=INK2, length=0)
cb.set_label('Pearson korelasyonu', color=INK2, fontsize=8.5)
baslik(ax, 'Değişkenler arası korelasyon (eğitim bölünmesi)',
       'Mavi = pozitif, kırmızı = negatif, gri = sıfır. Ret ile en güçlü ilişki kredi geçmişinde (r = −0,54).', pad=30)
kaydet(fig, 'fig05_korelasyon_isi_haritasi.png')
plt.show()""")

md(r"""Korelasyon haritası iki mesaj veriyor: (1) ret ile anlamlı düzeyde ilişkili tek değişken kredi geçmişi (r = −0,54); evlilik (r = −0,12), kredi/gelir oranı (r = 0,08) ve mezuniyet (r = 0,08) zayıf. (2) `log_TotalIncome` ile `log_LoanAmount` arasında güçlü (r = 0,66), `log_TotalIncome` ile `DebtToIncome` arasında belirgin negatif korelasyon (−0,45) var — bu üçünü aynı modele koymak çoklu bağlantı sorunu doğuracak.

## 4. Açıklayıcı model: lojistik regresyon (statsmodels)

Bu bölümde amaç tahmin değil **yorum**: katsayıların işareti, büyüklüğü ve anlamlılığı. Modeli eğitim bölünmesinde (491 başvuru) kuruyoruz. Sırasıyla: tüm aday değişkenlerle "tam model" → çoklu bağlantı (VIF) tanısı → adayların AIC ile karşılaştırılması → nihai model ve odds oranlarının yorumu.

> **Odds oranı (OR) nasıl okunur?** Lojistik regresyonda katsayı β, log-odds'taki değişimi verir; `OR = e^β`. OR = 1 → etki yok; OR = 0,5 → diğer değişkenler sabitken o değişkenin bir birim artışı **ret odds'unu yarıya indirir**; OR = 2 → iki katına çıkarır. OR bir *odds* oranıdır, olasılık oranı değildir; olasılıktaki değişim başlangıç değerine bağlıdır (bkz. örnek profiller).""")

kod(r"""import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor


def or_tablosu(model, adlar=None):
    t = pd.DataFrame({
        'katsayı': model.params,
        'std. hata': model.bse,
        'z': model.tvalues,
        'p': model.pvalues,
        'OR': np.exp(model.params),
        'OR alt %95': np.exp(model.conf_int()[0]),
        'OR üst %95': np.exp(model.conf_int()[1]),
    }).drop(index='Intercept', errors='ignore')
    if adlar:
        t.index = [adlar.get(i, i) for i in t.index]
    return t


ADLAR = {
    'Credit_History': 'Kredi geçmişi (1 = var)',
    'Married_Y': 'Evli',
    'Dependents_num': 'Bağımlı sayısı',
    'Not_Graduate': 'Mezun değil',
    'SelfEmp_Y': 'Serbest çalışan',
    'Male': 'Erkek',
    'log_TotalIncome': 'log(Toplam gelir)',
    'log_LoanAmount': 'log(Kredi tutarı)',
    'DebtToIncome': 'Kredi / yıllık gelir',
    'TermYears': 'Vade (yıl)',
    'C(Property_Area)[T.Semiurban]': "Semiurban (Rural'a göre)",
    'C(Property_Area)[T.Urban]': "Urban (Rural'a göre)",
}

TAM_FORMUL = ('risk ~ Credit_History + Married_Y + Dependents_num + Not_Graduate + SelfEmp_Y + Male '
              '+ log_TotalIncome + log_LoanAmount + DebtToIncome + TermYears + C(Property_Area)')
tam_model = smf.logit(TAM_FORMUL, data=egitim).fit(disp=0)
print(f'Tam model — AIC: {tam_model.aic:.1f} | pseudo R²: {tam_model.prsquared:.3f} | '
      f'LR testi p: {tam_model.llr_pvalue:.1e} | n = {int(tam_model.nobs)}')
or_tablosu(tam_model, ADLAR).round(3).sort_values('p')""")

md(r"""Tam modelde kredi geçmişi (OR 0,02; p < 0,001), kredi/gelir oranı (OR 2,52; p = 0,009), evlilik (OR 0,45; p = 0,005) ve Semiurban bölge (OR 0,49; p = 0,020) anlamlı; cinsiyet, serbest çalışan olma, bağımlı sayısı, vade ve Urban farkı anlamsız (p > 0,48). Ama iki şey dikkat çekiyor:

1. `log_TotalIncome` için OR 3,03 (p = 0,050) — yani "gelir arttıkça ret riski artıyor" gibi görünüyor; oysa beklenen tam tersi.
2. Kredi/gelir oranı OR 2,52 iken `log_LoanAmount` OR 0,44 (p = 0,16): "kredi tutarı arttıkça risk azalıyor" gibi.

Bu işaret karmaşasının kaynağı **çoklu bağlantı**: gelir, kredi tutarı ve kredi/gelir oranı aynı bilgiyi taşıyor; üçü birlikte modele girince katsayılar birbirini bozuyor. VIF (Variance Inflation Factor) tablosu bunu doğruluyor.""")

kod(r"""VIF_SUTUNLAR = ['Credit_History', 'Married_Y', 'Dependents_num', 'Not_Graduate', 'SelfEmp_Y', 'Male',
                'log_TotalIncome', 'log_LoanAmount', 'DebtToIncome', 'TermYears']
X_vif = sm.add_constant(egitim[VIF_SUTUNLAR])
vif_tablosu = (
    pd.DataFrame({'VIF': [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]},
                 index=X_vif.columns)
    .drop(index='const')
    .round(2)
    .sort_values('VIF', ascending=False)
)
vif_tablosu.index = [ADLAR.get(i, i) for i in vif_tablosu.index]
vif_tablosu""")

md(r"""VIF için pratik kural: 5 üzeri dikkat, 10 üzeri ciddi çoklu bağlantı. Gelir, kredi tutarı ve oran 4,8–7,9 arasında — bu üçü birlikte modele girmemeli. Diğer değişkenler ≈ 1 (sorunsuz).

**Sadeleştirme:** Çoklu bağlantıyı çözmek için gelir, kredi tutarı ve oranı ayrı ayrı deniyoruz; anlamsız değişkenleri de eliyoruz. Aşağıdaki tablo aday modelleri aynı veri ve aynı örneklem büyüklüğünde (n = 491) karşılaştırıyor; AIC düşük olan daha iyidir (parametre sayısını cezalandırır).""")

kod(r"""adaylar = {
    'Tam model (11 değişken)': TAM_FORMUL,
    'Sade 1 — kredi geçmişi + evlilik + bölge': 'risk ~ Credit_History + Married_Y + C(Property_Area)',
    'Sade 2 — Sade 1 + eğitim': 'risk ~ Credit_History + Married_Y + Not_Graduate + C(Property_Area)',
    'Sade 3 — Sade 1 + kredi/gelir oranı': 'risk ~ Credit_History + Married_Y + DebtToIncome + C(Property_Area)',
    'Sade 4 — Sade 1 + log kredi tutarı': 'risk ~ Credit_History + Married_Y + log_LoanAmount + C(Property_Area)',
    'Sade 5 — Sade 1 + log gelir': 'risk ~ Credit_History + Married_Y + log_TotalIncome + C(Property_Area)',
}
karsilastirma = []
for ad, form in adaylar.items():
    m = smf.logit(form, data=egitim).fit(disp=0)
    karsilastirma.append({'model': ad, 'parametre': int(m.df_model), 'AIC': round(m.aic, 1),
                          'pseudo R²': round(m.prsquared, 3), 'LR testi p': f'{m.llr_pvalue:.1e}'})
pd.DataFrame(karsilastirma).set_index('model')""")

md(r"""En düşük AIC **Sade 3**'te (460,5): kredi geçmişi, evlilik ve bölgenin yanına kredi/gelir oranı eklendiğinde model belirgin biçimde iyileşiyor (Sade 1'e göre ΔAIC = 3,0). Eğitim değişkenini eklemek neredeyse fark yaratmıyor (463,3; ΔAIC = 0,2), kredi tutarı ve gelirin log'ları ise AIC'yi kötüleştiriyor. Nihai model olarak Sade 3'ü seçiyoruz:

```
risk ~ Credit_History + Married_Y + DebtToIncome + Property_Area
```""")

kod(r"""NIHAI_FORMUL = 'risk ~ Credit_History + Married_Y + DebtToIncome + C(Property_Area)'
nihai_model = smf.logit(NIHAI_FORMUL, data=egitim).fit(disp=0)
print(f'Nihai model — AIC: {nihai_model.aic:.1f} | pseudo R²: {nihai_model.prsquared:.3f} | '
      f'LR testi p: {nihai_model.llr_pvalue:.2e} | n = {int(nihai_model.nobs)}')
nihai_tablo = or_tablosu(nihai_model, ADLAR).sort_values('OR')
nihai_tablo.round(3)""")

md(r"""**Nihai modelin okunması** (eğitim bölünmesi, n = 491):

- **Kredi geçmişi (OR 0,018; %95 GA 0,007–0,047; p < 0,001):** Kredi geçmişi olan başvurularda ret odds'u yaklaşık **55 kat** daha düşük (1 / 0,018 ≈ 55). Onayın açık ara en güçlü belirleyicisi.
- **Evli (OR 0,49; p = 0,003):** Diğer değişkenler sabitken evli başvurularda ret odds'u %51 daha düşük.
- **Kredi / yıllık gelir oranı (OR 1,43; p = 0,029):** Oran 1 birim arttığında (kredi, yıllık gelirin 1 katı daha büyük olduğunda) ret odds'u %43 artıyor; yani oran 2 → 4 olursa odds ≈ 1,43² ≈ 2,06 katına çıkar. Borç yükü arttıkça risk artıyor.
- **Semiurban (OR 0,45; p = 0,008):** Rural'a göre ret odds'u %55 daha düşük. **Urban (OR 0,89; p = 0,69):** Rural'dan anlamlı farkı yok.
- Modelin genel anlamlılığı: LR testi p ≈ 3e-33, pseudo R² ≈ 0,27 (kredi riski gibi gürültülü bir problemde ve 491 satırlık küçük bir örneklemde makul bir açıklama gücü).

Aşağıdaki orman grafiği odds oranlarını %95 güven aralıklarıyla gösteriyor: nokta 1'in solunda olanlar riski azaltan (mavi), sağında olanlar riski artıran faktörler; çizgisi 1'i kesenler (gri) istatistiksel olarak anlamsız.""")

# ---------------------------------------------------------------------------
# 4. fig06 orman grafiği
# ---------------------------------------------------------------------------
kod(r"""# --- Şekil 6: odds oranı orman grafiği (nihai model) ---
def orman_grafigi(tablo, ad):
    t = tablo.sort_values('OR')
    n = len(t)
    y = np.arange(n)[::-1]                      # en küçük OR en üstte
    anlamli = t['p'].values < 0.05
    renkler = np.where(anlamli, BLUE, NEUTRAL)

    fig, (ax, axt) = plt.subplots(1, 2, figsize=(9.8, 0.62 * n + 2.1), sharey=True,
                                  gridspec_kw={'width_ratios': [2.5, 1.5], 'wspace': 0.05})
    for yi, lo, hi, or_, c in zip(y, t['OR alt %95'], t['OR üst %95'], t['OR'], renkler):
        ax.hlines(yi, lo, hi, color=c, lw=1.8, zorder=2)
        ax.plot(or_, yi, 'o', ms=8, color=c, mec=SURFACE, mew=2, zorder=3)
    ax.axvline(1, color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=1)
    ax.text(1.08, n - 0.42, 'etki yok (OR = 1)', fontsize=8, color=INK2, va='center')
    ax.set_xscale('log')
    ax.set_xlim(0.006, 4.5)
    ax.set_xticks([0.01, 0.1, 1])
    ax.set_xticklabels(['0,01', '0,1', '1'])
    ax.xaxis.grid(True)
    ax.set_yticks(y)
    ax.set_yticklabels(t.index, color=INK, fontsize=9.5)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.6, n - 0.25)
    ax.set_xlabel('Odds oranı (log ölçek)')
    ax.plot([], [], 'o', ms=7, color=BLUE, label='p < 0,05 (anlamlı)')
    ax.plot([], [], 'o', ms=7, color=NEUTRAL, label='p ≥ 0,05 (anlamsız)')
    ax.legend(loc='lower left', ncol=1, borderaxespad=0.2)

    axt.set_axis_off()
    axt.text(0.0, n - 0.42, 'OR  [%95 GA]', fontsize=8.5, color=INK2, va='center',
             transform=axt.get_yaxis_transform())
    axt.text(0.74, n - 0.42, 'p', fontsize=8.5, color=INK2, va='center',
             transform=axt.get_yaxis_transform())
    for yi, or_, lo, hi, p in zip(y, t['OR'], t['OR alt %95'], t['OR üst %95'], t['p']):
        axt.text(0.0, yi, f'{or_:.2f}  [{lo:.2f} – {hi:.2f}]'.replace('.', ','), va='center',
                 fontsize=8.8, color=INK, transform=axt.get_yaxis_transform())
        axt.text(0.74, yi, '< 0,001' if p < 0.001 else f'{p:.3f}'.replace('.', ','), va='center',
                 fontsize=8.8, color=INK, transform=axt.get_yaxis_transform())

    baslik(ax, 'Nihai model: odds oranları ve %95 güven aralıkları',
           "Kesikli çizgi OR = 1 (etki yok). Güven aralığı 1'i kesmiyorsa etki %95 düzeyinde anlamlıdır.", pad=28)
    kaydet(fig, ad)
    plt.show()


orman_grafigi(nihai_tablo, 'fig06_odds_orani_orman_grafigi.png')""")

code_placeholder = None  # (bilinçli boş)

kod(r"""# Örnek profiller: modelin olasılık ölçeğinde ne söylediği (OR yorumunu somutlaştırır)
profiller = pd.DataFrame({
    'Credit_History': [0, 1, 1, 1, 1],
    'Married_Y': [0, 0, 1, 1, 1],
    'DebtToIncome': [2.0, 2.0, 2.0, 2.0, 4.0],
    'Property_Area': ['Rural', 'Rural', 'Urban', 'Semiurban', 'Semiurban'],
})
profiller.insert(0, 'profil', [
    'Kredi geçmişi yok, bekâr, Rural',
    'Kredi geçmişi var, bekâr, Rural',
    'Kredi geçmişi var, evli, Urban',
    'Kredi geçmişi var, evli, Semiurban',
    'Aynı profil, kredi/gelir 2 → 4',
])
profiller['tahmini ret olasılığı'] = nihai_model.predict(profiller).round(3)
profiller""")

md(r"""Örnek profiller OR ile olasılık arasındaki farkı gösteriyor: aynı borç yükünde (kredi/gelir = 2) kredi geçmişi olmayan bekâr bir Rural başvurusunun tahmini ret olasılığı **%96,8**; kredi geçmişi olan, evli, Semiurban bir başvuruda bu **%10,8**'e iniyor. Son satırda kredi/gelir oranını 2'den 4'e çıkarmak olasılığı %10,8'den %19,9'a taşıyor — OR 1,43 "ılımlı" görünse de oran iki katına çıktığında olasılık ölçeğinde etki neredeyse iki katına çıkıyor.

## 5. Öngörü modeli ve değerlendirme (scikit-learn)

Şimdi aynı değişkenlerle bir **tahmin hattı** kuruyoruz. Fark şu: burada amaç katsayı yorumu değil, yeni başvuruların risk olasılığını doğru sıralamak. Scikit-learn `Pipeline` içinde eksik doldurma, ölçekleme (sayısal değişken için) ve one-hot kodlama adımları var; böylece çapraz doğrulamada ön işleme de katmanın içinde kalıyor ve sızıntı olmuyor.

- **Çapraz doğrulama:** eğitim bölünmesinde 5 katlı stratified CV (her kat modeli görmez).
- **Test değerlendirmesi:** 123 satırlık test bölünmesi, hiç dokunulmamış.
- **Kıyas:** "her başvuruyu onayla" temel modeli.""")

kod(r"""from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def modele_hazirla(veri_):
    v = veri_.copy()
    v['Credit_History'] = v['Credit_History'].map({1.0: 'Var', 0.0: 'Yok'})
    return v


EGITIM_X, TEST_X = modele_hazirla(EGITIM), modele_hazirla(TEST)
y_egitim, y_test = EGITIM_X['risk'], TEST_X['risk']

SAYISAL = ['DebtToIncome']
KATEGORIK = ['Credit_History', 'Married', 'Property_Area']
OZELLIKLER = SAYISAL + KATEGORIK                      # nihai modelle aynı değişken kümesi

on_islem = ColumnTransformer([
    ('sayisal', Pipeline([('eksik', SimpleImputer(strategy='median')),
                          ('olcek', StandardScaler())]), SAYISAL),
    ('kategorik', Pipeline([('eksik', SimpleImputer(strategy='most_frequent')),
                            ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))]), KATEGORIK),
])
model = Pipeline([('on_islem', on_islem), ('lojistik', LogisticRegression(max_iter=1000))])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_auc = cross_val_score(model, EGITIM_X[OZELLIKLER], y_egitim, cv=cv, scoring='roc_auc')
cv_dog = cross_val_score(model, EGITIM_X[OZELLIKLER], y_egitim, cv=cv, scoring='accuracy')
print(f'5-kat çapraz doğrulama — ROC-AUC: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}  (katlar: {np.round(cv_auc, 3)})')
print(f'5-kat çapraz doğrulama — doğruluk: {cv_dog.mean():.3f} ± {cv_dog.std():.3f}')""")

kod(r"""# Modeli eğitim bölünmesinin tamamına fit et, test bölünmesi üzerinde değerlendir
model.fit(EGITIM_X[OZELLIKLER], y_egitim)
p_test = model.predict_proba(TEST_X[OZELLIKLER])[:, 1]        # tahmini ret olasılığı
tahmin_050 = (p_test >= 0.50).astype(int)

metrikler = pd.Series({
    'Doğruluk (accuracy)': accuracy_score(y_test, tahmin_050),
    'Kesinlik (precision) — ret sınıfı': precision_score(y_test, tahmin_050),
    'Duyarlılık (recall) — ret sınıfı': recall_score(y_test, tahmin_050),
    'F1 — ret sınıfı': f1_score(y_test, tahmin_050),
    'ROC-AUC': roc_auc_score(y_test, p_test),
}).round(3)
print(f'Test bölünmesi (n = {len(y_test)}, {int(y_test.sum())} riskli başvuru) — eşik 0,50')
print(metrikler.to_string())
print(f'\n"Her başvuruyu onayla" temel modeli: doğruluk {1 - y_test.mean():.3f}, riskli yakalama (recall) 0.000')
print('\nKarmaşıklık matrisi (satır = gerçek, sütun = tahmin):')
print(pd.DataFrame(confusion_matrix(y_test, tahmin_050),
                   index=['Gerçek: Onay (0)', 'Gerçek: Ret (1)'],
                   columns=['Tahmin: Onay (0)', 'Tahmin: Ret (1)']))""")

md(r"""**Test sonuçlarının okunması (eşik 0,50):** ROC-AUC 0,754 ve doğruluk %81,3, temel modele göre (%69,1) belirgin bir iyileşme. Ama önemli bir ayrıntı: model kesin olduğunda haklı (kesinlik %89,5), fakat riskli 38 başvurunun yalnızca 17'sini yakalıyor (duyarlılık %44,7) — yani risklilerin yarısından fazlası onaydan geçiyor. Bunun nedeni eşiğin 0,50 olması: modelin ürettiği olasılıklar çoğunlukla 0,5'in altında kalıyor; bir sonraki bölümde eşiği maliyetlere göre kaydıracağız. 5-kat çapraz doğrulamada ROC-AUC 0,78 ± 0,09 (katlar 0,67–0,93 arası): 491 satırlık eğitim setinde tek bir skora değil, bu aralığa bakmak gerekir.""")

# ---------------------------------------------------------------------------
# 5. fig07 ROC + karmaşıklık matrisi
# ---------------------------------------------------------------------------
kod(r"""# --- Şekil 7: ROC eğrisi + karmaşıklık matrisi ---
fpr, tpr, esikler_roc = roc_curve(y_test, p_test)
auc_test = roc_auc_score(y_test, p_test)
cm = confusion_matrix(y_test, tahmin_050)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={'width_ratios': [1.2, 1]})

# sol: ROC eğrisi
ax1.plot(fpr, tpr, color=BLUE, lw=2, solid_capstyle='round', zorder=3)
ax1.plot([0, 1], [0, 1], color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=2)
ax1.text(0.97, 0.06, f'ROC-AUC = {auc_test:.3f}'.replace('.', ','), ha='right', va='bottom',
         fontsize=10.5, color=INK, fontweight='bold')
k = int(np.argmin(np.abs(esikler_roc - 0.50)))
ax1.plot(fpr[k], tpr[k], 'o', ms=8, color=BLUE, mec=SURFACE, mew=2, zorder=5)
ax1.annotate(f'eşik 0,50\n(FPR {fpr[k]:.2f}, TPR {tpr[k]:.2f})'.replace('.', ','),
             xy=(fpr[k], tpr[k]), xytext=(fpr[k] + 0.13, tpr[k] + 0.01),
             fontsize=8.6, color=INK2)
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.02, 1.02)
ax1.set_xlabel('Yanlış pozitif oranı (iyi müşteriyi ret)')
ax1.set_ylabel('Doğru pozitif oranı (riskliyi yakalama)')
ax1.grid(True)
ax1.set_title('ROC eğrisi — test bölünmesi', loc='left', fontsize=10.5, fontweight='bold', color=INK, pad=8)

# sağ: karmaşıklık matrisi (tek tonlu mavi şiddet ölçeği)
mavi_ramp = LinearSegmentedColormap.from_list('mavi_ramp', ['#eef5fe', '#cce3fd', '#84b9f3', '#257de0', '#0e3d7e'])
ax2.imshow(cm, cmap=mavi_ramp, vmin=0, vmax=cm.max())
for i in range(2):
    for j in range(2):
        v = cm[i, j]
        ax2.text(j, i, f'{v}', ha='center', va='center', fontsize=15, fontweight='bold',
                 color=SURFACE if v > cm.max() * 0.55 else INK)
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_xticklabels(['Onay (0)', 'Ret (1)'], color=INK)
ax2.set_yticklabels(['Onay (0)', 'Ret (1)'], color=INK)
ax2.set_xlabel('Tahmin')
ax2.set_ylabel('Gerçek')
ax2.tick_params(length=0)
for s in ax2.spines.values():
    s.set_visible(False)
ax2.set_axisbelow(False)                                  # kılavuz çizgileri hücre ayırıcı olsun diye görüntünün üstünde
ax2.set_xticks([-0.5, 0.5, 1.5], minor=True)
ax2.set_yticks([-0.5, 0.5, 1.5], minor=True)
ax2.grid(which='minor', color=SURFACE, lw=3)
ax2.tick_params(which='minor', length=0)
ax2.set_title('Karmaşıklık matrisi — eşik 0,50', loc='left', fontsize=10.5, fontweight='bold', color=INK, pad=8)

fig.suptitle('Test bölünmesi değerlendirmesi (n = 123)', x=0.01, y=1.03, ha='left',
             fontsize=13, fontweight='bold', color=INK)
fig.tight_layout()
kaydet(fig, 'fig07_roc_ve_karmasiklik_matrisi.png')
plt.show()""")

md(r"""## 6. Karar eşiği ve maliyet analizi

Model risk olasılığı üretir; **karar** ise bir eşikle verilir: "olasılık eşiği aşarsa reddet". Varsayılan eşik 0,50 ne istatistiksel ne de iş açısından zorunlu. Kredi riskinde hatalar simetrik değildir:

- **Yanlış negatif (FN):** riskli başvuruyu onaylamak → batık kredi zararı. Varsayım: **50.000 TL**
- **Yanlış pozitif (FP):** iyi müşteriyi reddetmek → kaçırılan kâr. Varsayım: **10.000 TL**

Bu durumda beklenen maliyet `50.000 × FN + 10.000 × FP` olur ve Bayes-optimal eşik `C_FP / (C_FP + C_FN) = 10.000 / 60.000 ≈ 0,167`'dir. Aşağıda aday eşikleri 0,05–0,95 arasında tarayıp **eğitim setinin kat-dışı (out-of-fold) tahminleriyle** maliyeti en aza indiren eşiği seçiyoruz (sonucun 0,167'ye yakın çıkması beklenir); test setine yalnızca değerlendirmek için bakıyoruz.""")

kod(r"""C_FN, C_FP = 50_000, 10_000      # TL — varsayım
bayes_esik = C_FP / (C_FP + C_FN)              # teorik eşik ≈ 0,167
print(f'Varsayım: kaçırılan riskli (FN) = {C_FN:,.0f} TL; gereksiz ret (FP) = {C_FP:,.0f} TL'.replace(',', '.'))
print(f'Bayes formülü: C_FP / (C_FP + C_FN) = {C_FP:,.0f} / ({C_FP:,.0f} + {C_FN:,.0f}) = {bayes_esik:.3f}'.replace(',', '.'))

# Eğitim setinin kat-dışı tahminleri: her satır, kendisini görmeyen kat modeli tarafından puanlanır
p_oof = cross_val_predict(model, EGITIM_X[OZELLIKLER], y_egitim, cv=cv, method='predict_proba')[:, 1]

esikler = np.arange(0.05, 0.951, 0.01)
maliyetler = []
for t in esikler:
    tn, fp, fn, tp = confusion_matrix(y_egitim, (p_oof >= t).astype(int)).ravel()
    maliyetler.append(C_FN * fn + C_FP * fp)
maliyetler = np.array(maliyetler)
opt_i = int(maliyetler.argmin())
opt_esik = float(esikler[opt_i])               # karar eşiği: OOF üzerinde maliyeti en aza indiren eşik
print(f'OOF maliyet minimumu: eşik {opt_esik:.2f} → {maliyetler[opt_i]:,.0f} TL'.replace(',', '.'))


def maliyet_ozeti(gercek, olasilik, esik):
    tahmin = (olasilik >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(gercek, tahmin).ravel()
    return {'eşik': esik, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
            'duyarlılık': round(recall_score(gercek, tahmin), 3),
            'kesinlik': round(precision_score(gercek, tahmin, zero_division=0), 3),
            'doğruluk': round(accuracy_score(gercek, tahmin), 3),
            'maliyet (TL)': C_FN * fn + C_FP * fp}


karsilastir = pd.concat([
    pd.DataFrame([maliyet_ozeti(y_egitim, p_oof, 0.50)]).assign(veri='eğitim (OOF)'),
    pd.DataFrame([maliyet_ozeti(y_egitim, p_oof, opt_esik)]).assign(veri='eğitim (OOF)'),
    pd.DataFrame([maliyet_ozeti(y_test, p_test, 0.50)]).assign(veri='test'),
    pd.DataFrame([maliyet_ozeti(y_test, p_test, opt_esik)]).assign(veri='test'),
], ignore_index=True)[['veri', 'eşik', 'TN', 'FP', 'FN', 'TP', 'duyarlılık', 'kesinlik', 'doğruluk', 'maliyet (TL)']]
karsilastir""")

# ---------------------------------------------------------------------------
# 6. fig08 eşik-maliyet eğrisi
# ---------------------------------------------------------------------------
kod(r"""# --- Şekil 8: eşik–maliyet eğrisi (eğitim, kat-dışı tahminler) ---
fig, ax = plt.subplots(figsize=(7.9, 3.8))
ax.plot(esikler, maliyetler / 1e6, color=BLUE, lw=2, solid_capstyle='round', zorder=3)

i_050 = int(np.argmin(np.abs(esikler - 0.50)))
m_050 = maliyetler[i_050] / 1e6
m_opt = maliyetler[opt_i] / 1e6
for x0 in (0.50, opt_esik):
    ax.axvline(x0, color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=1)
ax.plot(0.50, m_050, 'o', ms=8, color=BLUE, mec=SURFACE, mew=2, zorder=5)
ax.plot(opt_esik, m_opt, 'o', ms=8, color=BLUE, mec=SURFACE, mew=2, zorder=5)
ax.text(0.50 - 0.018, m_050 + 0.38, f'varsayılan eşik 0,50\n{m_050:.2f} milyon TL'.replace('.', ','),
        ha='right', va='bottom', fontsize=8.8, color=INK)
ax.text(opt_esik + 0.02, 5.75, f'optimal eşik {opt_esik:.2f}\n{m_opt:.2f} milyon TL'.replace('.', ','),
        ha='left', va='center', fontsize=8.8, color=INK)
ax.set_xlim(0.02, 0.97)
ax.set_xlabel('Ret kararı için olasılık eşiği')
ax.set_ylabel('Beklenen toplam maliyet (milyon TL)')
ax.yaxis.grid(True)
baslik(ax, 'Eşik–maliyet eğrisi (eğitim seti, kat-dışı tahminler)',
       'C_FN = 50.000 TL, C_FP = 10.000 TL varsayımıyla. Eğri basamaklı: eşik her olasılık değerini geçtiğinde kararlar topluca değişir.', pad=28)
kaydet(fig, 'fig08_esik_maliyet_egrisi.png')
plt.show()""")

md(r"""Tablo ve grafik şunu söylüyor: eşik 0,50'de eğitim setinde (kat-dışı tahminlerle) 88 riskli kaçıyor ve maliyet 4,46 milyon TL. Kat-dışı taramanın bulduğu maliyet-optimal eşik 0,20 (Bayes formülünün verdiği 0,167'ye yakın): kaçırılan riskli 88'den 24'e düşüyor, maliyet 2,94 milyon TL'ye iniyor. Karşılığında 174 iyi müşteri riske atılıyor (FP) ama 5:1 maliyet dengesinde bu takas kârlı. Test setinde (dokunulmamış): eşik 0,50'de kaçırılan riskli 21, maliyet 1,07 milyon TL; eşik 0,20'de kaçırılan riskli 9 (duyarlılık %44,7 → %76,3), maliyet 0,81 milyon TL.

Dikkat: eşik düşünce doğruluk %81,3'ten %63,4'e geriliyor — çünkü artık çok daha fazla başvuruyu "riskli" işaretliyoruz. Bu bir "bozulma" değil, farklı bir hata türünü öncelemenin sonucu: 5:1 maliyet dengesinde 1 kaçırılan riskli, 5 gereksiz retten daha pahalıdır. Gerçek karar, bu iki maliyetin (batık zararı ve kaçırılan kâr) gerçek hayattaki büyüklüğüne bağlıdır; oran değişirse optimal eşik de `C_FP / (C_FP + C_FN)` formülüyle birlikte değişir.

## 7. Sonuç, sınırlılıklar ve öneriler

**Bulgular**

1. **Kredi geçmişi açık ara en güçlü belirleyici.** Kredi geçmişi olan başvurularda ret odds'u yaklaşık 55 kat daha düşük (OR 0,018; %95 GA 0,007–0,047); onay oranı %7,9'dan %79,6'ya çıkıyor.
2. **Evlilik ve bölge riski düşürüyor.** Evlilerde ret odds'u %51 daha düşük (OR 0,49); Semiurban bölge Rural'a göre riski %55 azaltıyor (OR 0,45); Urban ile Rural arasında anlamlı fark yok.
3. **Borç yükü (kredi / yıllık gelir) riski artırıyor.** Oran bir birim arttıkça ret odds'u %43 artıyor (OR 1,43; p = 0,029) — etkisi mütevazı ama diğer değişkenlerden bağımsız.
4. **Gelir, kredi tutarı, vade, eğitim, cinsiyet, serbest çalışan olma ve bağımlı sayısı** bu örneklemde bağımsız anlamlı katkı sağlamadı. Tam modeldeki tuhaf işaretler (gelirin riski artırması gibi) çoklu bağlantıdan kaynaklanıyordu; VIF ile teşhis edip sadeleştirerek çözdük.
5. **Tahmin gücü:** test ROC-AUC 0,754, doğruluk %81,3 (temel model %69,1); 5-kat CV ROC-AUC 0,78 ± 0,09. Model tek başına otomatik karar motoru değil ama başvuruları risk sırasına koymaya yetiyor.
6. **Eşik iş açısından kritik:** 0,50 eşiği "güvenli" görünse de risklilerin yarısından fazlasını kaçırıyor. 5:1 maliyet varsayımıyla eğitim setinde seçilen 0,20 eşiğinde test maliyeti 1,07 → 0,81 milyon TL'ye iniyor, kaçırılan riskli 21 → 9 (duyarlılık %45 → %76); karşılığında 36 iyi müşteri fazladan reddediliyor.

**Sınırlılıklar**

- Veri küçük (614 etiketli satır; 491 eğitim / 123 test) ve tek bir bölünmeye dayanıyor; katlar arası ROC-AUC 0,09 oynuyor. Katsayılar ve özellikle sınırda kalan borç/gelir oranının anlamlılığı farklı örneklemlere duyarlı olabilir.
- `Credit_History` eksikleri mod değeri 1 ile dolduruldu (gerekçesi EDA'da: bu grubun onay oranı %74). Farklı bir doldurma (ör. ayrı "bilinmiyor" kategorisi) sonuçları değiştirebilir.
- Maliyet değerleri (50.000 / 10.000 TL) varsayımdır; eşik seçimi bu orana doğrudan bağlı.
- Veri gözlemseldir; bulgular ilişki gösterir, nedensellik değil. Ayrıca veri seti gerçek bir bankanın tam kaydı değil, toplu bir yarışma verisidir.

**Öneriler**

- Kredi geçmişi doğrulamasını başvuru sürecinin zorunlu ve otomatik adımı yapmak; geçmişi olmayan segment için ayrı bir değerlendirme akışı (ek teminat, daha düşük limit) tasarlamak.
- Modeli nihai ret kararı için değil, **insan incelemesine öncelik sırası** vermek için kullanmak (özellikle yüksek riskli kısmı uzman incelemesine yönlendirmek).
- Karar eşiğini sabit 0,50 yerine batık zararı / kaçırılan kâr oranına göre belirlemek; bu oran değiştikçe eşiği formülle güncellemek.
- Daha fazla veriyle (özellikle gelir doğrulaması ve mevcut borç bilgisi gibi değişkenlerle) modeli yenilemek.

## 8. Test seti tahminleri

Son adım: nihai modeli **tüm etiketli veriyle** (614 satır) yeniden kurup etiketsiz test dosyasındaki 367 başvuru için ret olasılığı ve iki eşiğe göre karar üretiyoruz. Çıktı `data/processed/test_tahminleri.csv` dosyasına yazılıyor.""")

kod(r"""tum_veri = ozellik_uret(egitim_ham)
tum_veri['risk'] = (tum_veri['Loan_Status'] == 'N').astype(int)
test_uret = ozellik_uret(test_ham)

tum_medyan = {c: tum_veri[c].median() for c in MEDYAN_SUTUNLAR}
tum_mod = {c: tum_veri[c].mode()[0] for c in MOD_SUTUNLAR}


def doldur_uygula(v, medyanlar, modlar):
    v = v.copy()
    for c, d in medyanlar.items():
        v[c] = v[c].fillna(d)
    for c, d in modlar.items():
        v[c] = v[c].fillna(d)
    return v


tum = doldur_uygula(tum_veri, tum_medyan, tum_mod)
test_dolu = doldur_uygula(test_uret, tum_medyan, tum_mod)

tum_x = modele_hazirla(tum)
test_x = modele_hazirla(test_dolu)
nihai_pipeline = Pipeline([('on_islem', on_islem), ('lojistik', LogisticRegression(max_iter=1000))])
nihai_pipeline.fit(tum_x[OZELLIKLER], tum['risk'])
risk_olasiligi = nihai_pipeline.predict_proba(test_x[OZELLIKLER])[:, 1]

tahminler = pd.DataFrame({
    'Loan_ID': test_ham['Loan_ID'],
    'risk_olasiligi': risk_olasiligi.round(4),
    'tahmin_esik_050': np.where(risk_olasiligi >= 0.50, 'Ret', 'Onay'),
    'tahmin_maliyet_esigi': np.where(risk_olasiligi >= opt_esik, 'Ret', 'Onay'),
})
tahminler.to_csv(DATA_PROCESSED / 'test_tahminleri.csv', index=False)
print(f'Kaydedildi: data/processed/test_tahminleri.csv ({len(tahminler)} satır)')
print('\nEşik 0,50 kararları:'); print(tahminler['tahmin_esik_050'].value_counts().to_string())
print('\nMaliyet eşiği kararları:'); print(tahminler['tahmin_maliyet_esigi'].value_counts().to_string())
tahminler.head()""")

md(r"""Tahmin dosyasında her başvuru için üç bilgi var: `risk_olasiligi` (0–1 arası), `tahmin_esik_050` (varsayılan 0,50 eşiğine göre Onay/Ret) ve `tahmin_maliyet_esigi` (eğitim setinin kat-dışı tahminlerinden seçilen maliyet-optimal eşiğe göre Onay/Ret). Yeni bir başvuruyu değerlendirmek için tüm notebook'u yeniden çalıştırmak ya da aynı ön işleme adımlarını (`ozellik_uret` → eksik doldurma → `modele_hazirla`) uygulamak yeterli.

---

**Tekrar üretmek için:**

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/notebook_olustur.py
.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace notebooks/kredi_riski_lojistik_regresyon.ipynb
```""")


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(icerik) if tur == "md" else nbf.v4.new_code_cell(icerik)
                for tur, icerik in HUCReler]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, CIKTI)
    print(f"Notebook yazıldı: {CIKTI.relative_to(KOK)}  ({len(nb.cells)} hücre)")


if __name__ == "__main__":
    main()
