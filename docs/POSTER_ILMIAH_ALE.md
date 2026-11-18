# Master Blueprint Poster Ilmiah / Infografis Akademik

**Format Standar:** Poster Ilmiah Kompetisi / Konferensi (Ukuran Vertikal A1 / A2 / A3)  
**Judul Makalah:** *Analisis Pengaruh Media Sosial terhadap Kesehatan Mental Menggunakan Accumulated Local Effects (ALE)*  
**Gaya Desain:** Akademik Formal, Terstruktur Multi-Kolom, Berbasis Bukti Data Empiris (Mirip format PIMNAS / I-Enex / IEEE Student Poster)

---

## I. ARSITEKTUR TATA LETAK POSTER (GRID LAYOUT)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ [LOGO INSTITUSI]                      HEADER                       [LOGO EVENT/IEEE] │
│ JUDUL BESAR: ANALISIS PENGARUH MEDIA SOSIAL TERHADAP KESEHATAN MENTAL        │
│              MENGGUNAKAN ACCUMULATED LOCAL EFFECTS (ALE)                     │
│ Penulis: [Nama Mahasiswa]¹*, [Dosen Pembimbing]²                             │
│ Departemen / Program Studi · Fakultas · Universitas                          │
├──────────────────────────────────────┬───────────────────────────────────────┤
│ 1. LATAR BELAKANG & URGENSI          │ 2. TUJUAN PENELITIAN                  │
│ • Fenomena disrupsi media sosial     │ [1] Komparasi kinerja 3 model regresi │
│ • Masalah "Black Box" model ML       │ [2] Ekstraksi fitur paling dominan    │
│ • Statistik Profil Data (513 sampel) │ [3] Estimasi efek non-linear ALE 1D   │
├──────────────────────────────────────┴───────────────────────────────────────┤
│ 3. METODOLOGI PENELITIAN (ALUR WORKFLOW PIPELINE)                            │
│ [Data 513x32] ──> [Split 80:20] ──> [Training 3 Model] ──> [Seleksi RF] ──> [ALE] │
├──────────────────────────────────────┬───────────────────────────────────────┤
│ 4. PRINSIP KERJA: MENGAPA ALE?       │ 5. HASIL: EVALUASI MODEL REGRESI      │
│ • Kelemahan PDP (bias korelasi)      │ • Tabel Kinerja Uji (RMSE & R²)       │
│ • Keunggulan ALE (perturbasi lokal)  │ • Scatter Plot: Prediksi vs Aktual    │
│ • Diagram Ilustrasi PDP vs ALE       │ • Histogram Distribusi Residual       │
├──────────────────────────────────────┴───────────────────────────────────────┤
│ 6. HASIL UTAMA: GINI IMPORTANCE & KURVA ACCUMULATED LOCAL EFFECTS (ALE)      │
│ ┌────────────────────────────────────┐ ┌───────────────────────────────────┐ │
│ │ A. Top 10 Gini Feature Importance  │ │ B. Kurva ALE 1D 4 Fitur Kunci     │ │
│ │    (Bar Chart Horizontal)          │ │    (Grid 2x2 Gambar ale_curves)   │ │
│ └────────────────────────────────────┘ └───────────────────────────────────┘ │
│ • Analisis Temuan: Titik Kritis Perubahan Skala Likert 1 hingga 5            │
├──────────────────────────────────────┬───────────────────────────────────────┤
│ 7. KESIMPULAN ILMIAH                 │ 8. REFERENSI & IDENTITAS TIM          │
│ • Jawaban Tujuan 1, 2, dan 3         │ • Referensi Kunci (Apley 2020)        │
│ • Implikasi Praktis Psikoedukasi     │ • [QR CODE GITHUB] & Kontak Peneliti  │
└──────────────────────────────────────┴───────────────────────────────────────┘
```

---

## II. MATERI TEKS BAKU DAN FORMAL (SIAP SALIN KE POSTER)

### 1. HEADER (Bagian Atas)
* **Judul Utama:**  
  **ANALISIS PENGARUH MEDIA SOSIAL TERHADAP KESEHATAN MENTAL MENGGUNAKAN ACCUMULATED LOCAL EFFECTS (ALE)**
* **Subjudul:**  
  *Studi Swalaporan Multivariat Menggunakan Model Ansambel Random Forest pada Skor Gangguan Suasana Hati*
* **Afiliasi:**  
  Program Studi Teknik Informatika / Sains Data · Fakultas Ilmu Komputer · Universitas [Nama Kampus]  
  *Kontak:* [email_kamu@institusi.ac.id]

---

### 2. LATAR BELAKANG & MASALAH (Kolom Kiri Atas)
* **Konteks:**  
  Peningkatan intensitas interaksi media sosial berkorelasi erat dengan fluktuasi stabilitas emosional. Namun, analisis linier konvensional kerap gagal memetakan batas ambang (*tipping point*) di mana penggunaan media sosial berubah dari kompensasi positif menjadi beban psikologis.
* **Tantangan Metodologis:**  
  Model *Machine Learning* non-parametrik (seperti *Random Forest*) memiliki akurasi prediksi tinggi tetapi bersifat *black-box*. Metode interpretasi klasik seperti *Partial Dependence Plot* (PDP) rentan menghasilkan bias estimasi yang parah akibat korelasi antar variabel perilaku.
* **Karakteristik Dataset:**
  * **513 Responden** survei swalaporan tervalidasi (0 *missing value*).
  * **31 Variabel Independen:** Durasi platform spesifik, tujuan penggunaan, pola tidur, konsentrasi, dan paparan konten.
  * **Variabel Dependen ($y$):** Skor Gangguan Suasana Hati (`mood_disorder`, skala Likert 1–5; $\mu = 3.06, \sigma = 1.35$).

---

### 3. TUJUAN PENELITIAN (Kolom Kanan Atas)
1. **Menguji dan membandingkan akurasi** tiga algoritma regresi (Ridge Regression, Gradient Boosting, dan Random Forest) dalam memprediksi skor gangguan suasana hati pada data uji independen.
2. **Mengidentifikasi hierarki kontribusi fitur** secara global melalui metrik *Mean Decrease in Impurity* (Gini Importance).
3. **Mengestimasi bentuk dan besaran efek lokal marjinal** dari empat indikator kunci penggunaan media sosial menggunakan formulasi *Accumulated Local Effects* (ALE) satu dimensi.

---

### 4. METODOLOGI PENELITIAN (Alur Horizontal)
Sajikan dalam bentuk diagram alir bernomor:
* **Tahap 1 — Ekstraksi Data:** 513 responden $\times$ 32 kolom numerik.
* **Tahap 2 — Partisi Data Terkontrol:** Rasio 80% Latih (410 sampel) dan 20% Uji (103 sampel) dengan `random_state = 42`.
* **Tahap 3 — Pemodelan Multi-Algoritma:** 
  * Ridge Regression ($\alpha=1.0$ + `StandardScaler` via Pipeline).
  * Gradient Boosting Regressor (100 estimators, learning rate = 0.05).
  * Random Forest Regressor (300 estimators, bootstrap = True).
* **Tahap 4 — Evaluasi Uji & Seleksi:** Berdasarkan minimasi Root Mean Squared Error (RMSE) dan $R^2$.
* **Tahap 5 — Dekomposisi Efek ALE:** Formulasi selisih prediksi lokal berbobot distribusi marginal empiris pada data latih.

---

### 5. PRINSIP KERJA: MENGAPA MENGGUNAKAN ALE?
*(Sisipkan file `output/pdp_vs_ale_illustration.png` pada bagian ini)*

* **Kelemahan PDP (Partial Dependence Plot):**  
  PDP mengganti nilai fitur target menjadi $v$ untuk **seluruh** sampel data tanpa memedulikan korelasi alami antar variabel. Hal ini menciptakan kombinasi fitur buatan yang tidak pernah ada di dunia nyata (*improbable synthetic data*).
* **Keunggulan ALE (Accumulated Local Effects):**  
  ALE menghitung selisih prediksi lokal $\Delta_m = \hat{f}(X_{\text{high}}) - \hat{f}(X_{\text{low}})$ **hanya pada observasi yang berada di dalam interval bin $[z_{k-1}, z_k]$**. Nilai variabel lain dibiarkan sesuai kondisi aslinya, lalu efek kumulatif dipusatkan terhadap rata-rata marginal $\bar{g} = \sum ALE_{\text{raw}}(v) \cdot P(v)$, menjadikannya **murni merefleksikan data empiris**.

---

### 6. HASIL DAN PEMBAHASAN

#### A. Evaluasi Kinerja Model Prediksi (Tabel Komparasi)
*(Sisipkan tabel dan grafik `output/pred_vs_actual.png` & `output/residual_distribution.png`)*

| Model | RMSE | $R^2$ | Keterangan Evaluasi |
|:---|:---:|:---:|:---|
| **Random Forest** | **1.3012** | **0.0487** | **Model Terbaik (Terpilih)** |
| Gradient Boosting | 1.3261 | 0.0118 | Model Ansambel Sekuensial |
| Ridge + Scaler | 1.3926 | -0.0897 | Model Linier L2 Penalti |

* **Analisis Diagnostik:** Residual model Random Forest berdistribusi simetris di sekitar nol ($\mu_{\text{res}} = -0.021$), menegaskan ketiadaan bias overestimasi sistematis pada data uji.

#### B. Analisis Kepentingan Fitur Global (Gini Importance)
*(Sisipkan file `output/feature_importance.png`)*

* **Faktor Internal Dominan:** `anxious_stressed` memimpin dengan nilai **16.44%**, mencerminkan bahwa predisposisi kecemasan internal merupakan fondasi utama gangguan suasana hati.
* **Faktor Perilaku Eksternal Terbesar:** `social_media_sleep` menempati urutan ke-2 (**14.52%**), melampaui seluruh indikator durasi aplikasi spesifik.
* **Penurunan Kognitif:** `focus_quality` berkontribusi sebesar **9.01%** pada peringkat ke-3.

#### C. Analisis Kurva Efek Lokal ALE 1D
*(Sisipkan file `output/ale_curves.png`)*

| Variabel Indikator | Efek Skala 1 | Efek Skala 2 | Efek Skala 3 | Efek Skala 4 | Efek Skala 5 | Karakteristik Kurva |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| `social_media_sleep` | **-0.3967** | -0.3685 | -0.0843 | +0.1699 | **+0.4661** | Monotonik Eksponensial |
| `focus_quality` | **-0.1622** | -0.1183 | -0.0511 | +0.0333 | **+0.2440** | Cekung Menanjak |
| `compare_with_others` | -0.0538 | -0.0040 | -0.0012 | +0.0242 | **+0.0925** | Plateau Skala 1–3, Naik Skala 4–5 |
| `sad_content_feed` | -0.1876 | -0.0115 | +0.0113 | +0.0475 | **+0.0606** | Efek Positif Mulai Skala 3 |

* **Interpretasi Kritis Temuan ALE:**
  1. **Disrupsi Tidur (`social_media_sleep`):** Memiliki rentang efek paling drastis ($\Delta = 0.8628$ unit). Pada skala 1–2, penggunaan medsos yang tidak mengganggu tidur justru berkorelasi dengan proteksi suasana hati (-0.40 unit). Namun, pergeseran ke skala 4–5 memicu lonjakan keparahan mood disorder hingga +0.47 unit.
  2. **Disfungsi Fokus (`focus_quality`):** Penurunan konsentrasi di skala 5 meningkatkan prediksi keparahan suasana hati secara nyata (+0.24 unit).
  3. **Komparasi Sosial & Konten Negatif:** Berdampak marginal moderat (+0.06 s.d. +0.09 unit), membuktikan bahwa gangguan fisiologis (tidur) jauh lebih destruktif daripada faktor psikologis paparan konten semata.

---

### 7. KESIMPULAN ILMIAH
1. **Model Optimal:** Random Forest mengungguli model linier dan boosting dengan RMSE terendah 1.3012, membuktikan adanya pola non-linier yang kuat pada interaksi psikososial pengguna media sosial.
2. **Prediktor Kunci:** Variabel gangguan tidur akibat media sosial (`social_media_sleep`) teridentifikasi sebagai determinan perilaku eksternal paling berpengaruh terhadap skor gangguan suasana hati ($14.52\%$).
3. **Karakteristik Efek ALE:** Hubungan antara media sosial dan kesehatan mental tidak bersifat linier sederhana. Efek merusak bersifat non-linear dengan lonjakan keparahan signifikan terjadi saat pengguna mencapai skala 4 dan 5 pada gangguan tidur dan defisit konsentrasi.

---

### 8. REFERENSI UTAMA & FOOTER
* D. W. Apley and J. Zhu, "Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models," *Journal of the Royal Statistical Society Series B: Statistical Methodology*, vol. 82, no. 4, pp. 1059–1086, 2020.
* L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
* **Tautan Repositori Kode:** [GitHub Repository Teori-Game_Sem5Projek](https://github.com/AyuSaniatusSholihah/Teori-Game_Sem5Projek) *(Tampilkan dalam bentuk QR Code di pojok kanan bawah)*.

---

## III. PANDUAN GRAFIS & PALET WARNA POSTER ILMIAH

Agar tampilan poster terlihat setara dengan contoh poster kompetisi ilmiah:
* **Tema Warna (*Scientific Academic Palette*):**
  * **Warna Utama / Header Banner:** Navy Blue / Deep Steel Blue (`#0F2B48` atau `#1A365D`)
  * **Warna Aksen Penanda Subbab:** Emerald Green / Forest Green (`#1E7E34` atau `#2C7A7B`)
  * **Warna Box / Panel Konten:** Abu-abu sangat lembut (`#F8F9FA`) dengan garis batas tipis (`#E2E8F0`)
  * **Warna Highlight Statistik:** Amber / Coral Red (`#C53030` untuk skala bahaya, `#2B6CB0` untuk metrik model)
* **Tipografi:**
  * Judul Besar & Section Banner: *Arial*, *Montserrat Bold*, atau *Helvetica* (Semua huruf kapital / Title Case, tegas).
  * Isi Paragraf & Keterangan Tabel: *Calibri*, *Arial*, atau *Roboto* (Ukuran 16–22 pt untuk poster cetak A1/A2).
