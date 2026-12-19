# Analisis Pengaruh Media Sosial terhadap Kesehatan Mental Menggunakan Accumulated Local Effects (ALE)

Repositori resmi proyek mata kuliah **Teori Game (Semester 5)** — Program Studi Informatika, Universitas Sebelas Maret, Surakarta.

**Tim Peneliti:**
- **Ayu Saniatus Sholihah** — Program Studi Informatika, Universitas Sebelas Maret
- **Wantech Arofiq Huda Firdausyi** — Program Studi Informatika, Universitas Sebelas Maret

---

## Daftar Isi

1. [Ringkasan Penelitian](#1-ringkasan-penelitian)
2. [Struktur Repositori](#2-struktur-repositori)
3. [Prasyarat dan Instalasi](#3-prasyarat-dan-instalasi)
4. [Cara Menjalankan Program](#4-cara-menjalankan-program)
5. [Metodologi dan Konfigurasi Model](#5-metodologi-dan-konfigurasi-model)
6. [Implementasi Algoritma ALE 1D Diskret](#6-implementasi-algoritma-ale-1d-diskret)
7. [Hasil Eksperimen Resmi (Acuan Makalah)](#7-hasil-eksperimen-resmi-acuan-makalah)
8. [Daftar Output Visualisasi](#8-daftar-output-visualisasi)
9. [Batasan dan Catatan Metodologis](#9-batasan-dan-catatan-metodologis)
10. [Referensi Utama](#10-referensi-utama)

---

## 1. Ringkasan Penelitian

Penggunaan media sosial yang intensif, terutama menjelang waktu tidur, sering dikaitkan dengan gangguan suasana hati, kecemasan, dan stres. Model *machine learning* non-linear mampu menangkap pola yang lebih kompleks daripada regresi linear, tetapi bersifat *black box* sehingga memerlukan pendekatan **Explainable AI (XAI)**.

Metode interpretasi global yang umum seperti *Partial Dependence Plot* (PDP) mengasumsikan fitur saling bebas, sehingga rentan menghasilkan estimasi bias ketika fitur saling berkorelasi (misalnya durasi penggunaan malam hari dan gangguan tidur). Penelitian ini menerapkan **Accumulated Local Effects (ALE)** satu dimensi melalui implementasi mandiri untuk fitur berskala Likert ($1$ hingga $5$) pada data survei swalaporan terhadap $N = 513$ responden dengan $31$ variabel prediktor.

**Kontribusi utama repositori ini:**
1. Membandingkan empat model regresi pada data survei kesehatan mental: **Random Forest**, **CatBoost**, **Gradient Boosting**, dan **Ridge Regression**.
2. Mengimplementasikan komputasi **ALE 1D diskret** secara mandiri (tanpa pustaka ALE pihak ketiga) untuk membedah bentuk efek non-linear empat indikator utama media sosial (`social_media_sleep`, `focus_quality`, `compare_with_others`, dan `sad_content_feed`).
3. Menyediakan modul visualisasi beresolusi publikasi IEEE ($300\text{ DPI}$) beserta skrip ilustrasi konseptual perbandingan PDP vs ALE.

---

## 2. Struktur Repositori

Proyek ini disusun secara modular untuk memisahkan data, komputasi inti, visualisasi, dokumentasi, dan berkas keluaran:

```text
Teori-Game_Sem5Projek/
├── main.py                              # Entry point utama pipeline penelitian
├── ALE.py                               # Wrapper kompatibilitas skrip awal
├── README.md                            # Dokumentasi utama repositori
├── data/
│   └── cleaned_data-2.csv               # Dataset survei bersih (513 baris, 32 kolom)
├── src/
│   ├── __init__.py                      # Ekspor fungsi modul src
│   ├── ale_core.py                      # Modul komputasi: data, 4 model, evaluasi, FI, & ALE 1D
│   └── ale_visualize.py                 # Modul visualisasi grafik 300 DPI
├── scripts/
│   └── pdp_vs_ale_illustration.py       # Skrip ilustrasi konseptual PDP vs ALE (data simulasi)
├── docs/
│   └── BRIEFING_PENELITIAN_ALE.md       # Dokumen briefing & catatan metodologi
└── output/
    ├── model_comparison.png             # Perbandingan RMSE & R^2 keempat model
    ├── ale_curves.png                   # Grid 2x2 kurva ALE 1D untuk 4 indikator utama
    ├── feature_importance.png           # Top 10 fitur terpenting model terbaik
    ├── pred_vs_actual.png               # Scatter plot prediksi vs nilai aktual
    ├── residual_distribution.png        # Histogram distribusi residual data uji
    └── pdp_vs_ale_illustration.png      # Ilustrasi konseptual PDP vs ALE
```

---

## 3. Prasyarat dan Instalasi

Proyek ini dijalankan menggunakan **Python 3.9+** dengan pustaka utama berikut:
- `numpy`
- `pandas`
- `scikit-learn`
- `catboost`
- `matplotlib`

### Langkah Instalasi

1. Klon repositori ini:
   ```bash
   git clone https://github.com/AyuSaniatusSholihah/Teori-Game_Sem5Projek.git
   cd Teori-Game_Sem5Projek
   ```

2. (Disarankan) Buat dan aktifkan *virtual environment*:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux / macOS:
   source venv/bin/activate
   ```

3. Pasang seluruh dependensi:
   ```bash
   pip install numpy pandas scikit-learn catboost matplotlib
   ```

---

## 4. Cara Menjalankan Program

### A. Menjalankan Pipeline Utama Penelitian

Jalankan berkas `main.py` dari direktori utama repositori:

```bash
python main.py
```

Program akan secara otomatis:
1. Memuat `data/cleaned_data-2.csv` dan mencetak statistik deskriptif variabel kunci.
2. Membagi data latih dan data uji ($80\% : 20\%$, `random_state=42`).
3. Melatih dan mengevaluasi keempat model (*Random Forest*, *CatBoost*, *Gradient Boosting*, dan *Ridge Regression*).
4. Memilih model terbaik secara otomatis berdasarkan RMSE terkecil pada data uji.
5. Menghitung *feature importance* global dan kurva ALE 1D pada data latih.
6. Menyimpan seluruh grafik hasil analisis ($300\text{ DPI}$) ke folder `output/`.

> **Catatan untuk Pengguna Windows (VS Code / Command Prompt):** Apabila terminal menggunakan *encoding* bawaan `cp1252` dan memunculkan `UnicodeEncodeError`, jalankan dengan flag UTF-8:
> ```bash
> python -X utf8 main.py
> ```

### B. Menjalankan Ilustrasi Konseptual PDP vs ALE

Untuk menghasilkan ulang gambar ilustrasi konseptual perbandingan PDP dan ALE pada data simulasi:

```bash
python scripts/pdp_vs_ale_illustration.py
```

**Output:** `output/pdp_vs_ale_illustration.png`

---

## 5. Metodologi dan Konfigurasi Model

### A. Dataset dan Statistik Deskriptif

Dataset (`data/cleaned_data-2.csv`) berisi **$N = 513$ responden** dan **$32$ kolom numerik** ($0$ nilai hilang, $0$ baris duplikat). Variabel target adalah skor gangguan suasana hati (`mood_disorder`, skala Likert $1\text{--}5$), sedangkan seluruh $31$ kolom lainnya digunakan sebagai fitur prediktor tanpa seleksi fitur.

| Variabel | Peran | Deskripsi | Rentang | Rerata (SD) |
| :--- | :--- | :--- | :---: | :---: |
| `mood_disorder` | Target | Skor gangguan suasana hati | $1\text{--}5$ | $3.06\ (1.35)$ |
| `social_media_sleep` | Fitur Utama | Dampak penggunaan media sosial terhadap tidur | $1\text{--}5$ | $3.16\ (1.29)$ |
| `focus_quality` | Fitur Utama | Tingkat penurunan kualitas fokus | $1\text{--}5$ | $3.15\ (1.38)$ |
| `compare_with_others` | Fitur Utama | Frekuensi membandingkan diri dengan orang lain | $1\text{--}5$ | $2.76\ (1.30)$ |
| `sad_content_feed` | Fitur Utama | Frekuensi terpapar konten sedih atau negatif | $1\text{--}5$ | $3.41\ (1.45)$ |

### B. Pembagian Data dan Hiperparameter Empat Model

Data dibagi secara acak menggunakan `train_test_split` menjadi **data latih $80\%$ ($n = 410$)** dan **data uji $20\%$ ($n = 103$)** dengan `random_state=42` tanpa stratifikasi. Seluruh konfigurasi model didefinisikan pada `build_models()` di `src/ale_core.py`:

| Model | Pustaka | Praproses | Hiperparameter Eksplisit |
| :--- | :--- | :--- | :--- |
| **Random Forest** | `scikit-learn` | Skala asli | `n_estimators=300`, `random_state=42` |
| **CatBoost** | `catboost` | Skala asli | `iterations=300`, `learning_rate=0.05`, `depth=6`, `random_seed=42`, `verbose=0` |
| **Gradient Boosting** | `scikit-learn` | Skala asli | `n_estimators=100`, `learning_rate=0.05`, `random_state=42` (bawaan `max_depth=3`) |
| **Ridge Regression** | `scikit-learn` | `StandardScaler` via `Pipeline` (*zero data leakage*) | `alpha=1.0` |

### C. Alur Pipeline

```text
data/cleaned_data-2.csv (N = 513, 32 kolom)
        │
        ▼
train_test_split (80% Latih: 410 | 20% Uji: 103 | random_state=42)
        │
        ├──► Ridge Regression   [Pipeline: StandardScaler + Ridge(alpha=1.0)]
        ├──► Gradient Boosting  [100 est., lr=0.05, depth=3]
        ├──► CatBoost           [300 iter., lr=0.05, depth=6, ordered boosting]
        └──► Random Forest      [300 pohon, full depth]
                │
                ▼
        Evaluasi Data Uji (RMSE, MAE, R^2) ──► Pilih Model Terbaik (RMSE Terkecil)
                │
                ├──► Feature Importance Global (Data Latih)
                ├──► Kurva ALE 1D Diskret pada 4 Indikator Utama (Data Latih)
                └──► Simpan 5 Grafik Publikasi (300 DPI) ke output/
```

---

## 6. Implementasi Algoritma ALE 1D Diskret

Fungsi `compute_ale_1d()` pada `src/ale_core.py` mengimplementasikan rumus Apley & Zhu (2020) yang diadaptasi untuk fitur ordinal diskret berskala Likert dengan batas interval $z = \{1, 2, 3, 4, 5\}$:

1. Inisialisasi nilai mentah awal: $\text{ALE}_{\text{raw}}[1] \leftarrow 0$.
2. Untuk setiap interval $m = 1, \dots, 4$:
   - Ambil himpunan observasi latih $S_m = \{i : z_m \le x_{ij} < z_{m+1}\}$. Khusus interval terakhir ($m = 4$), batas kanan dibuat inklusif ($x_{ij} \le z_5$) agar observasi bernilai $5$ tidak terlewat maupun terhitung ganda.
   - Jika $|S_m| = 0$, tetapkan efek lokal $\Delta_m \leftarrow 0$.
   - Jika $|S_m| > 0$, ganti nilai fitur $j$ pada observasi di $S_m$ ke batas atas ($z_{m+1}$) dan batas bawah ($z_m$), lalu hitung rata-rata selisih prediksi:
     $$\Delta_m = \frac{1}{|S_m|} \sum_{i \in S_m} \left[\hat{f}(z_{m+1}, x_{i,\setminus j}) - \hat{f}(z_m, x_{i,\setminus j})\right]$$
   - Akumulasikan efek lokal: $\text{ALE}_{\text{raw}}[m+1] \leftarrow \text{ALE}_{\text{raw}}[m] + \Delta_m$.
3. Pusatkan kurva menggunakan bobot frekuensi empiris $P(v)$ pada data latih agar rerata efek ALE bernilai nol:
   $$\bar{g} = \sum_{v=1}^{5} \text{ALE}_{\text{raw}}[v] \cdot P(v), \qquad \text{ALE}(v) = \text{ALE}_{\text{raw}}[v] - \bar{g}$$

---

## 7. Hasil Eksperimen Resmi (Acuan Makalah)

Seluruh angka di bawah ini merupakan keluaran resmi dari eksekusi `python main.py` dengan `random_state=42`.

### A. Kinerja Empat Model pada Data Uji ($n = 103$)

| Peringkat | Model | RMSE | MAE | $R^2$ |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **Random Forest** | **1.3012** | **1.0436** | **+0.0487** |
| 2 | CatBoost | 1.3149 | 1.0518 | +0.0284 |
| 3 | Gradient Boosting | 1.3261 | 1.0626 | +0.0118 |
| 4 | Ridge Regression (`StandardScaler`) | 1.3926 | 1.0929 | -0.0897 |

*Catatan:* *Random Forest* meraih kinerja terbaik dan dipilih secara otomatis untuk tahap interpretasi, diikuti oleh *CatBoost* yang mengungguli *Gradient Boosting* standar dan *Ridge Regression*. Nilai $R^2$ yang rendah menunjukkan daya prediksi model masih terbatas dan selisih antarmodel berbasis pohon relatif tipis pada data uji berukuran $n = 103$.

### B. Top 5 Fitur Terpenting — Gini Importance (Random Forest)

| Peringkat | Fitur | Gini Importance | Persentase (%) |
| :---: | :--- | :---: | :---: |
| 1 | `anxious_stressed` | 0.1644 | 16.44% |
| 2 | `social_media_sleep` | 0.1452 | 14.52% |
| 3 | `focus_quality` | 0.0901 | 9.01% |
| 4 | `nervous_anxious` | 0.0527 | 5.27% |
| 5 | `content_type_social_media` | 0.0481 | 4.81% |

### C. Nilai Kurva ALE 1D pada Empat Indikator Utama (Random Forest, Data Latih)

| Skala Likert | `social_media_sleep` | `focus_quality` | `compare_with_others` | `sad_content_feed` |
| :---: | :---: | :---: | :---: | :---: |
| **1** | $-0.3807$ | $-0.1483$ | $-0.0500$ | $-0.1840$ |
| **2** | $-0.3591$ | $-0.1118$ | $-0.0075$ | $-0.0155$ |
| **3** | $-0.0971$ | $-0.0591$ | $-0.0029$ | $+0.0122$ |
| **4** | $+0.1717$ | $+0.0291$ | $+0.0250$ | $+0.0470$ |
| **5** | $+0.4679$ | $+0.2398$ | $+0.0933$ | $+0.0601$ |
| **Total Rentang** | **$0.8486$** | **$0.3881$** | **$0.1433$** | **$0.2441$** |

**Temuan Utama Kurva ALE:**
- **Gangguan tidur (`social_media_sleep`):** Memiliki rentang efek terbesar ($0.849$ unit); kurva hampir datar pada skala $1\text{--}2$, kemudian meningkat secara konsisten sebesar sekitar $0.26\text{--}0.30$ unit pada tiap kenaikan skala berikutnya hingga mencapai $+0.4679$ pada skala $5$.
- **Kualitas fokus (`focus_quality`):** Efek meningkat bertahap dan menguat tajam pada skala tertinggi ($+0.2398$ pada skala $5$).
- **Perbandingan sosial (`compare_with_others`) dan konten sedih (`sad_content_feed`):** Kontribusi prediksinya jauh lebih kecil dibandingkan gangguan tidur dan kualitas fokus.

---

## 8. Daftar Output Visualisasi

Seluruh berkas gambar disimpan di direktori `output/` dengan resolusi $300\text{ DPI}$ melalui modul `src/ale_visualize.py`:

| Nama Berkas | Fungsi Penghasil | Deskripsi |
| :--- | :--- | :--- |
| `output/model_comparison.png` | `plot_model_comparison()` | Grafik batang perbandingan RMSE dan $R^2$ keempat model beserta garis acuan $R^2 = 0$ |
| `output/ale_curves.png` | `plot_ale_curves()` | Grid $2 \times 2$ kurva ALE 1D untuk 4 indikator utama lengkap dengan *rug plot* |
| `output/feature_importance.png` | `plot_feature_importance()` | Grafik batang horizontal Top 10 fitur terpenting (label otomatis menyesuaikan model terbaik) |
| `output/pred_vs_actual.png` | `plot_pred_vs_actual()` | *Scatter plot* nilai prediksi vs aktual pada data uji |
| `output/residual_distribution.png` | `plot_residuals()` | Histogram distribusi galat residual ($y - \hat{y}$) pada data uji |
| `output/pdp_vs_ale_illustration.png` | `scripts/pdp_vs_ale_illustration.py` | Ilustrasi konseptual perbedaan PDP dan ALE pada fitur berkorelasi (data simulasi) |

---

## 9. Batasan dan Catatan Metodologis

1. **Asosiasi Statistik, Bukan Kausalitas:** Dataset berupa survei swalaporan potong lintang (*cross-sectional*), sehingga kurva ALE hanya mencerminkan pola asosiasi yang dipelajari model, bukan hubungan sebab-akibat.
2. **Daya Prediksi Terbatas:** Nilai $R^2 = 0.0487$ pada model terbaik menandakan sebagian besar varians `mood_disorder` belum tertangkap oleh variabel yang tersedia.
3. **Keberadaan Fitur Gejala Psikologis:** Fitur `anxious_stressed` dan `nervous_anxious` tetap dipertahankan sebagai prediktor; oleh karena itu, kurva ALE empat indikator media sosial dibaca dalam konteks keberadaan kedua fitur tersebut di dalam model.
4. **Evaluasi Tunggal tanpa Interval Kepercayaan:** Eksperimen memakai satu pembagian latih-uji tanpa validasi silang berulang maupun *tuning* hiperparameter sistematis, dan kurva ALE belum dilengkapi interval kepercayaan berbasis *bootstrap*.
5. **Fitur Diskret:** Implementasi `compute_ale_1d()` dirancang khusus untuk fitur berskala Likert bilangan bulat ($1\text{--}5$).

---

## 10. Referensi Utama

- D. W. Apley dan J. Zhu, "Visualizing the effects of predictor variables in black box supervised learning models," *J. R. Stat. Soc. Series B Stat. Methodol.*, vol. 82, no. 4, hal. 1059–1086, 2020.
- L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, hal. 5–32, 2001.
- J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Ann. Statist.*, vol. 29, no. 5, hal. 1189–1232, 2001.
- L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, dan A. Gulin, "CatBoost: Unbiased boosting with categorical features," dalam *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 31, 2018, hal. 6638–6648.
- A. E. Hoerl dan R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems," *Technometrics*, vol. 12, no. 1, hal. 55–67, 1970.
- C. Molnar, *Interpretable Machine Learning*, 2nd ed., 2022.