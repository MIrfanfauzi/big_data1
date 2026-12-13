# Kesimpulan Analitik Proyek: Klasifikasi Lowongan Kerja Indonesia Berbasis PySpark

Dokumen ini merangkum tujuan proyek, metrik evaluasi utama, serta 4 temuan analitik dari pipeline klasifikasi Big Data terdistribusi pada **78.604 lowongan kerja** berbahasa Indonesia dan Inggris ke dalam **13 kategori industri**. Seluruh angka pada dokumen ini bersumber langsung dari artefak evaluasi di [metrics_summary.csv](file:///e:/semester%207/big%20data/tugas%20akhir/output_job_classification/metrics_summary.csv), [classification_report.csv](file:///e:/semester%207/big%20data/tugas%20akhir/output_job_classification/classification_report.csv), dan [predictions_output.csv](file:///e:/semester%207/big%20data/tugas%20akhir/output_job_classification/predictions_output.csv) (16.882 data uji).

---

## 1. Tujuan Proyek

Proyek ini bertujuan membangun sistem klasifikasi otomatis dan pemetaan pasar kerja Indonesia secara terdistribusi menggunakan **PySpark TF-IDF**:

1. **Klasifikasi Skala Besar:** Mengelompokkan 78.604 lowongan kerja bilingual (Indonesia-Inggris) ke dalam 13 kategori standar secara konsisten.
2. **Komparasi Model:** Membandingkan performa **Logistic Regression (L2 Normalized)** dan **Multinomial Naive Bayes** dari sisi akurasi, F1-Score, waktu pelatihan, dan waktu inferensi.
3. **Pemetaan Pasar Kerja Indonesia:** Menormalisasi data lokasi mentah menjadi provinsi, kota bersih, dan koordinat geospasial (`lat`, `lon`) untuk analisis sebaran lowongan, kategori dominan, dan gaji pada Streamlit serta Tableau Desktop.

---

## 2. Mengapa Melaporkan Prediksi Utama (Top-1) dan Rekomendasi Top-2?

Lowongan kerja di lapangan sering bersifat *hybrid* atau *multi-role* (mencakup dua fungsi pekerjaan sekaligus). Pada data uji terdapat 1.326 lowongan berlabel `is_multi_role = 1` dari total 16.882 data uji.

| Model | Prediksi Utama (Top-1) | Rekomendasi Top-2 | Weighted Precision | Weighted Recall | Weighted F1-Score | Training Time (s) | Inference Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (L2 Normalized)** | **79,16%** | **90,11%** | 78,40% | 79,16% | 78,67% | 32,91 | 0,02 |
| **Multinomial Naive Bayes** | 75,39% | 87,08% | 75,39% | 75,39% | 74,36% | **0,15** | 0,03 |

* **Prediksi Utama (Top-1):** Mengukur ketepatan model ketika sistem hanya menetapkan 1 kategori dengan probabilitas tertinggi (cocok untuk pelabelan tunggal otomatis).
* **Rekomendasi Top-2:** Mengukur apakah kategori sebenarnya termasuk dalam 2 prediksi teratas. Kenaikan **+10,95 poin persentase** pada Logistic Regression (dari 79,16% menjadi 90,11%) menunjukkan bahwa pada peran lintas-fungsi, kategori yang benar hampir selalu tertangkap di peringkat kedua.

---

## 3. Empat Temuan Analitik Utama

### 3.1. Title-Boosting (`ttl_`) & Normalisasi L2 Meningkatkan Akurasi +8,84%
* **Bukti:** Penambahan fitur prefiks judul (`ttl_`) bersama normalisasi vektor L2 pada TF-IDF meningkatkan akurasi Top-1 Logistic Regression dari baseline **70,32%** menjadi **79,16%** (**+8,84 poin persentase**).
* **Interpretasi:** Judul lowongan memberikan sinyal semantik yang jauh lebih bersih dibanding deskripsi pekerjaan panjang yang sering dipenuhi teks umum perusahaan (*boilerplate*).

### 3.2. Trade-Off Akurasi vs Kecepatan: Logistic Regression vs Multinomial Naive Bayes
* **Bukti:** Logistic Regression unggul **+3,77 poin** pada Top-1 (79,16% vs 75,39%) dan **+3,03 poin** pada Top-2 (90,11% vs 87,08%) dengan inferensi 0,02 detik. Namun, Multinomial Naive Bayes melatih **219x lebih cepat** (0,15 detik vs 32,91 detik).
* **Interpretasi:** Logistic Regression menjadi pilihan utama untuk lingkungan produksi karena kualitas prediksi tertinggi, sedangkan Naive Bayes ideal untuk iterasi cepat atau pelatihan ulang berfrekuensi tinggi.

### 3.3. Bottleneck Kelas `Other` (F1 20,27%) & Peran Lintas-Fungsi
* **Bukti dari `classification_report.csv`:**
  * Kategori dengan kosakata teknis/domain yang jelas mencapai F1 sangat tinggi: **Education** (93,43%, support 808), **Hospitality & F&B** (89,64%, support 2.469), **Finance & Accounting** (88,60%, support 1.417), dan **Healthcare** (86,86%, support 818).
  * Sebaliknya, **Other** hanya meraih **F1 20,27%** (Precision 30,09%, Recall 15,28%, support 445) karena menampung posisi yang sangat beragam tanpa pola kata kunci konsisten.
  * Pada peran teknik dan operasional, misklasifikasi terbesar terjadi antara **Manufacturing <-> IT & Engineering** (190 + 147 = **337 kasus**) serta **Operations & Logistics <-> Manufacturing** (124 + 100 = **224 kasus**).
* **Interpretasi:** Pemecahan kelas `Other` menjadi sub-kategori yang lebih terdefinisi dan ekstraksi fitur *skills* terstruktur berpotensi langsung mengangkat akurasi keseluruhan.

### 3.4. Rekomendasi Top-2 (90,11%) Mengatasi Irisan Sales, Marketing, dan Customer Service
* **Bukti:** Kesalahan dua arah yang menonjol pada ranah komersial terjadi antara **Sales & Business <-> Marketing** (133 + 114 = **247 kasus**), sementara **Customer Service** mencatat F1 **56,54%** (support 371) karena tumpang tindih dengan peran penjualan dan layanan pelanggan digital.
* **Interpretasi:** Dengan menyajikan 2 rekomendasi kategori teratas (**Top-2 Accuracy 90,11%**), sistem mampu mengakomodasi lowongan *hybrid* seperti *Digital Marketing & Sales* atau *Customer Success* tanpa kehilangan relevansi klasifikasi.

---

## 4. Panduan Peta Indonesia di Streamlit & Tableau Desktop

### 4.1. Peta Indonesia di Streamlit
1. Kolom `location` mentah pada data prediksi dinormalisasi menjadi `province`, `city_clean`, `lat`, dan `lon`.
2. Entri non-spesifik (`Indonesia`, `Remote`, atau kosong) diarahkan ke titik *fallback* terstandar agar visualisasi bebas dari kategori `Unknown`.
3. Peta interaktif menampilkan agregasi per wilayah mencakup total lowongan, kategori dominan, persentase akurasi model, dan rata-rata batas gaji maksimum.

### 4.2. Memuat `location_map_tableau.csv` di Tableau Desktop
1. Ekspor atau unduh file `output_job_classification/location_map_tableau.csv` dari tab **Peta Indonesia & Tableau** pada dashboard Streamlit.
2. Buka **Tableau Desktop** -> **Connect** -> **To a File** -> **Text File**, lalu pilih `location_map_tableau.csv`.
3. Pastikan kolom `lat` menggunakan **Geographic Role: Latitude** dan kolom `lon` menggunakan **Geographic Role: Longitude**.
4. Tempatkan `lon` pada **Columns** dan `lat` pada **Rows**, lalu gunakan `province`, `total_jobs` (**Size**), `top_category` (**Color**), serta `accuracy_pct` dan `avg_salary_max` (**Tooltip/Detail**).
