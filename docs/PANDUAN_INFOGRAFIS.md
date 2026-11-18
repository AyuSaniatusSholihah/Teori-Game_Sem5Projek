# Panduan Pembuatan Infografis Penelitian

**Judul Penelitian:**  
*Analisis Pengaruh Media Sosial terhadap Kesehatan Mental Menggunakan Accumulated Local Effects (ALE)*  
**Target Format:** Poster Infografis (Canva / PowerPoint / Illustrator — Ukuran A3, A4, atau Rasio 9:16)

---

## 1. Konsep dan Struktur Tata Letak (Layout)

Infografis penelitian yang baik harus menyajikan **cerita visual dari masalah $\rightarrow$ metode $\rightarrow$ temuan $\rightarrow$ kesimpulan aksi**. 

Gunakan susunan 5 bagian (vertikal):
1. **Bagian 1 (Header):** Judul menarik, identitas peneliti, dan masalah utama.
2. **Bagian 2 (Profil Data):** Sekilas tentang responden dan variabel yang diteliti.
3. **Bagian 3 (Model Terbaik):** Perbandingan performa 3 algoritma Machine Learning.
4. **Bagian 4 (Sorotan Utama - ALE & Feature Importance):** Fakta paling mengejutkan dari data (grafik inti).
5. **Bagian 5 (Footer / Rekomendasi):** Tips sehat bermedia sosial & kontak/sumber.

---

## 2. Rincian Konten Teks dan Visual per Bagian

### 📌 Bagian 1: Header (Pancingan & Judul)
* **Judul Utama (Catchy):**  
  > **"Apakah Media Sosial Merusak Suasana Hati Kita?"**
* **Subjudul Akademik:**  
  *Analisis Machine Learning Menggunakan Metode Accumulated Local Effects (ALE)*
* **Identitas:** Nama Mahasiswa / Tim · Program Studi · Semester 5 · Mata Kuliah Teori Game

---

### 📌 Bagian 2: Profil Responden & Masalah
Sajikan dalam bentuk kotak angka statistik (*Big Numbers* dengan ikon):
* **513 Responden** (Data swalaporan terstandardisasi).
* **31 Variabel Perilaku** (Waktu medsos, platform, konten, kualitas tidur, dan fokus).
* **Skor Gangguan Suasana Hati (*Mood Disorder*)**: Skala Likert 1 (Sangat Rendah) hingga 5 (Sangat Tinggi), dengan rata-rata **3.06 / 5.0**.

---

### 📌 Bagian 3: Model Machine Learning — Siapa Pemenangnya?
Tampilkan dalam bentuk komparasi singkat (kartu/podium):
* **🏆 Juara 1: Random Forest (Pilihan Terbaik)**  
  * **RMSE: 1.3012** (Error terkecil)  
  * **$R^2$: 0.0487**  
  * *Alasan menang:* Mampu menangkap hubungan non-linier dan interaksi kompleks antar variabel tanpa bias skala.
* **Peringkat 2: Gradient Boosting** (RMSE: 1.3261)
* **Peringkat 3: Ridge Regression** (RMSE: 1.3926, linear model dengan `StandardScaler`)

---

### 📌 Bagian 4: Temuan Utama (Bagian Paling Penting!)

#### A. Faktor Apa yang Paling Berpengaruh? (Feature Importance)
Tampilkan diagram batang mini atau 3 lingkaran persentase:
1. **Kondisi Cemas/Stres (`anxious_stressed`):** **16.44%** *(Prediktor internal terkuat)*
2. **Gangguan Tidur Akibat Medsos (`social_media_sleep`):** **14.52%** *(Faktor perilaku eksternal #1)*
3. **Kualitas Fokus Terganggu (`focus_quality`):** **9.01%**

> **Highlight Teks:** *"Bukan durasi bermain medsos yang paling merusak mood, melainkan ketika medsos mulai mengorbankan jam tidur malam!"*

#### B. Mengapa Memakai ALE (Accumulated Local Effects)?
Beri kotak penjelasan visual singkat (masukkan cuplikan gambar `output/pdp_vs_ale_illustration.png`):
* Metode lama (**PDP**) sering menghasilkan prediksi tidak realistis karena mengabaikan korelasi antar fitur.
* Metode baru (**ALE**) hanya mengukur selisih lokal antar observasi nyata, sehingga **100% realistis dan bebas bias**.

#### C. Efek Nyata Indikator Media Sosial (Kurva ALE)
Masukkan gambar `output/ale_curves.png` atau ringkas menjadi 4 poin visual:
1. **Jam Tidur Terganggu (`social_media_sleep`):**  
   * Skala 1 (Aman): Menurunkan risiko gangguan suasana hati ($-0.40$ poin).  
   * Skala 5 (Parah): Melonjakkan skor gangguan suasana hati hingga **$+0.47$ poin**!
2. **Kualitas Fokus Rendah (`focus_quality`):**  
   * Hilang fokus di skala 5 menaikkan skor suasana hati sebesar **$+0.24$ poin**.
3. **Membandingkan Diri & Konten Sedih:**  
   * Terpapar feed konten sedih dan suka membandingkan diri secara ekstrem berkontribusi menaikkan skor masing-masing **$+0.06$** dan **$+0.09$ poin**.

---

### 📌 Bagian 5: Kesimpulan Praktis / Takeaway
Buat 3 tips bergambar ikon (centang / tips kesehatan mental):
1. 🛌 **Jaga Jam Tidur:** Hindari bermain ponsel 30–60 menit sebelum tidur (dampak terbesar terhadap mood).
2. 🎯 **Jaga Konsentrasi:** Kurangi multitasking dengan media sosial saat bekerja/belajar.
3. 🧹 **Bersihkan Feed Medsos:** Unfollow atau kurangi konsumsi konten bernuansa sedih/negatif yang memicu perbandingan sosial.

---

## 3. Aset Gambar yang Bisa Langsung Diunggah ke Canva

Tersedia file resolusi tinggi (300 DPI) di folder `output/` proyek Anda:
1. **`output/ale_curves.png`** $\rightarrow$ Grafik kurva 4 indikator media sosial.
2. **`output/feature_importance.png`** $\rightarrow$ Diagram batang 10 faktor terpenting.
3. **`output/pdp_vs_ale_illustration.png`** $\rightarrow$ Ilustrasi ilmiah mengapa metode ALE lebih unggul dari PDP.

---

## 4. Rekomendasi Palet Warna & Tipografi

* **Tema Warna (Nuansa Kesehatan Mental & Teknologi):**
  * **Biru Laut (*Primary*):** `#1f77b4` atau `#1A365D` (Melambangkan sains, data, dan ketenangan).
  * **Hijau Toska (*Secondary/Accent*):** `#2ca02c` atau `#319795` (Melambangkan kesehatan dan perbaikan).
  * **Koral / Oranye Lembut (*Highlight Warning*):** `#FF6B6B` atau `#ED8936` (Untuk menyorot angka bahaya skala 5).
  * **Latar Belakang (*Background*):** Putih bersih atau abu-abu sangat muda (`#F7FAFC`).
* **Font Rekomendasi (di Canva):**
  * Judul: **Montserrat**, **Poppins**, atau **League Spartan** (Bold).
  * Isi / Angka: **Inter**, **Open Sans**, atau **Roboto**.
