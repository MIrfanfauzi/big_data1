# PRD — Dashboard Intelijen Pasar Kerja untuk HRD (Big Data Visualization)

**Versi:** 2.0 (Rombak Fokus HRD)  
**Tanggal:** 19 Desember 2026  
**Basis Data:** Dataset Glints terklasifikasi (`data/merged_jobs_clean_v2.csv`, 78.604 baris, 13 kategori) & artefak model PySpark/TF-IDF (`output_job_classification/`, `tableau_exports/`).

---

## 1. Masalah & Pergeseran Paradigma

Dashboard lama (`app.py` v1) berfokus pada sudut pandang *data scientist* (Top-1/Top-2 accuracy, F1-score, confusion matrix, audit test set). Informasi tersebut tidak menjawab kebutuhan **HRD**.

**Tujuan Rombak:** Mengubah dashboard menjadi alat bantu keputusan HRD berbasis data besar lowongan kerja Indonesia, dengan model klasifikasi berjalan di belakang layar sebagai mesin pengelompokan otomatis.

---

## 2. Pengguna Target & Keputusan HRD

| Peran HRD | Pertanyaan Bisnis Utama | Keputusan yang Dibantu |
|---|---|---|
| **Compensation & Benefit** | Berapa standar gaji pasar untuk posisi/level/kota tertentu? | Penetapan rentang gaji (*salary band*) yang kompetitif |
| **Talent Acquisition / Recruiter** | Skill, pendidikan, dan pengalaman apa yang paling diminta pasar? | Penyusunan *job description* dan strategi *sourcing* |
| **HR Strategy / Workforce Planning** | Di provinsi mana kompetisi talenta tertinggi dan bagaimana tren hiring? | Ekspansi rekrutmen regional & perencanaan *headcount* |

---

## 3. Struktur & Isi Visualisasi Dashboard (5 Modul Utama)

Seluruh halaman berbagi **Global Filter Sidebar** (pola *multi-select*: kosong = semua): Kategori Pekerjaan (13 kategori), **Wilayah/Pulau Besar** (6 region: *Sumatera, Jawa, Kalimantan, Sulawesi, Bali & Nusa Tenggara, Maluku & Papua*), Provinsi (otomatis tersaring oleh pilihan Wilayah), Tipe Kerja (`job_type`), Level Pengalaman (`experience_level`), Pendidikan (`education_req`), dan Rentang Tanggal (`posted_date`).

### Tab 1: Ringkasan Pasar Kerja (*Executive HR Overview*)
- **Tujuan:** Memberikan gambaran cepat (*bird's-eye view*) kondisi pasar kerja aktif—seberapa besar permintaan talenta, tren rekrutmen dari waktu ke waktu, standar median gaji umum, serta proporsi peran hybrid—sehingga HRD langsung memahami situasi pasar sebelum masuk ke analisis detail.
- **KPI Cards (4 metrik HRD):**
  1. Total Lowongan Aktif (sesuai filter)
  2. Median Gaji Pasar (`Rp` dari lowongan dengan `has_salary = True`) + persentase transparansi gaji
  3. Kategori Paling Banyak Dibutuhkan (beserta porsinya)
  4. Persentase Lowongan *Multi-Role* (`is_multi_role`, menandakan tren peran hybrid)
- **Visualisasi:**
  - *Horizontal Bar Chart*: Volume lowongan per 13 kategori.
  - *Time-Series Line Chart*: Tren jumlah lowongan berdasarkan `posted_date` (bulanan/mingguan).

### Tab 2: Benchmark Gaji & Kompensasi (*Comp & Ben*)
- **Tujuan:** Membantu tim *Compensation & Benefit* menentukan *salary band* yang kompetitif dan adil dengan membandingkan rentang gaji pasar (P25–Median–P75) berdasarkan kategori pekerjaan, level pengalaman, provinsi, dan tipe kerja.
- **Visualisasi:**
  - *Box Plot / Range Chart (P25, Median, P75)*: Perbandingan `salary_min`–`salary_max` antar 13 kategori.
  - *Grouped Bar / Heatmap*: Median gaji berdasarkan kombinasi **Kategori × Level Pengalaman** (`experience_level`).
  - *Bar Chart*: Perbandingan median gaji antar **Provinsi** (Top 10) dan antar **Tipe Kerja** (`full_time`, `contract`, `internship`, dll.).
- **Aturan Data:** Tampilkan jumlah sampel `n` pada setiap kelompok agar HRD tahu tingkat keterwakilan data gaji.

### Tab 3: Peta Sebaran & Lokasi Rekrutmen (*Geo-Talent Map*)
- **Tujuan:** Membantu *HR Strategy* dan *Talent Acquisition* memetakan konsentrasi permintaan talenta serta perbandingan kompensasi antar-provinsi dan 6 wilayah pulau besar untuk menentukan target lokasi rekrutmen atau ekspansi cabang.
- **Kontrol Peta:** Toggle metrik pewarnaan poligon (**Volume Lowongan** vs **Median Gaji**).
- **Visualisasi:**
  - *Choropleth Poligon Provinsi Indonesia (GeoJSON lokal)*: Poligon batas provinsi Indonesia diwarnai sesuai metrik aktif dan otomatis fokus ke Wilayah/Pulau yang dipilih di sidebar.
  - *Ringkasan 6 Wilayah/Pulau Besar*: Perbandingan volume lowongan & median gaji antar-region (*Sumatera, Jawa, Kalimantan, Sulawesi, Bali & Nusa Tenggara, Maluku & Papua*).
  - *Heatmap Matriks (Provinsi × Kategori)*: Menunjukkan spesialisasi wilayah (misal dominasi IT di Jakarta Raya vs Manufacturing di Jawa Barat/Banten).
  - *Tabel Ringkas*: Top 10 provinsi dengan wilayah, volume lowongan, median gaji, dan kategori dominan.

### Tab 4: Peta Skill, Kualifikasi & Peran Hybrid (*Talent Requirements*)
- **Tujuan:** Membantu *Recruiter* dan *Hiring Manager* merumuskan syarat *job description* yang realistis sesuai standar pasar—mulai dari skill teknis paling dicari, komposisi pendidikan dan pengalaman, hingga mendeteksi peran *multi-role* agar tidak salah menggabungkan dua fungsi kerja yang berbeda.
- **Visualisasi:**
  - *Top Skills Bar Chart*: 15–20 skill paling sering muncul (`skills_clean`) yang bisa difilter per kategori & level.
  - *Stacked Bar Chart*: Komposisi syarat pendidikan (`education_req`) dan level pengalaman (`experience_level`) per kategori.
  - *Insight Multi-Role*: Daftar posisi yang paling sering beririsan lintas kategori (`is_multi_role = 1`) untuk membantu HRD memisahkan atau menggabungkan peran saat membuat lowongan.

### Tab 5: Eksplorasi & Asisten Klasifikasi Lowongan (*HR Job Explorer & Classifier*)
- **Tujuan:** Menjadi alat kerja harian HRD untuk menelusuri contoh lowongan kompetitor secara spesifik sekaligus menguji draf lowongan baru agar otomatis terklasifikasi ke kategori yang tepat beserta estimasi gaji dan skill pasarnya.
- **Fitur 1 — Job Market Explorer:** Tabel lowongan terfilter (judul, perusahaan, lokasi, kategori, gaji, tipe kerja, link/detail ringkas) dengan *pagination* dan ekspor CSV.
- **Fitur 2 — Cek Kategori & Estimasi Pasar (Opsional/Nilai Tambah):** HRD menempelkan draf judul + deskripsi lowongan baru → model memprediksi kategori (beserta Top-2 jika *multi-role*) dan langsung menampilkan benchmark median gaji + top skills pasar untuk kategori tersebut.

### Lampiran Teknis (Tersembunyi di Expander / Footer)
- **Tujuan:** Menyediakan transparansi metodologi dan akurasi model klasifikasi PySpark/TF-IDF untuk keperluan audit akademik atau verifikasi keandalan data tanpa mengganggu alur kerja utama HRD.
- Informasi keandalan data & model (Top-1 Accuracy 81.53%, Top-2 91.41%, jumlah data 78.604) diletakkan di expander *"Metodologi & Validitas Data"* agar tetap memenuhi kebutuhan audit akademik/dosen tanpa mengganggu alur kerja HRD.

---

## 4. Arsitektur Sistem (`/architecture-design`)

Memisahkan lapisan data, logika analitik, dan tampilan Streamlit agar modular, mudah diuji, dan cepat.

```text
[ CSV / Parquet / Model Artifacts ]
               │
               ▼ (Seam: JobMarketRepository Protocol)
[ CsvJobRepository Adapter ]  ──► Validasi skema, caching, load efisien
               │
               ▼
[ HRAnalyticsService ]        ──► Deep Module: agregasi KPI, P25/Median/P75,
               │                  ekstraksi skill, geo-mapping, prediksi draf
               ▼ (Strict Typed Contract / Dataclasses)
[ Streamlit UI (app.py + ui/tabs/*.py) ]
               │                  Presentational only: render Plotly & filter
```

### Kontrak & Aturan Modul
1. **Repository Seam (`services/repositories/job_repository.py`)**:
   - Antarmuka kecil: `load_jobs(filters: JobFilter) -> pd.DataFrame`, `load_province_geo() -> pd.DataFrame`.
   - Tidak ada pembacaan file CSV langsung di dalam `app.py`.
2. **Domain Service (`services/hr_analytics_service.py`)**:
   - Deep module yang mengembalikan kontrak terstruktur (`ExecutiveKPI`, `SalaryBenchmarkResult`, `SkillDemandResult`, `GeoSummaryResult`).
   - Wajib *pure* dan dapat diuji dengan `unittest` tanpa menjalankan server Streamlit.
   - Penanganan *edge case*: filter kosong, `has_salary = False`, nilai gaji outlier/ekstrem.
3. **Presentation Layer (`app.py` & `ui/`)**:
   - Hanya menangani input filter sidebar, memanggil `HRAnalyticsService`, dan merender chart Plotly.
   - Tabel pada Tab 5 wajib menggunakan *pagination* agar tidak membebani browser saat merender ribuan baris.

---

## 5. Non-Goals

- Tidak membangun sistem ATS (*Applicant Tracking System*) atau manajemen pelamar.
- Tidak melatih ulang model PySpark/HDFS dari awal (menggunakan hasil prediksi dan model yang sudah ada).
- Tidak menambahkan database eksternal (PostgreSQL/dll.) jika pemrosesan lokal berbasis CSV/Parquet + `st.cache_data` sudah memadai.

---

## 6. Kriteria Penerimaan (Acceptance Criteria)

1. Tidak ada istilah teknis ML (*confusion matrix*, *F1-score*, *TF-IDF*, *test split*) di tampilan utama 5 tab HRD.
2. Seluruh angka KPI, grafik gaji, peta, dan skill bereaksi konsisten terhadap Global Filter Sidebar.
3. Perhitungan median/kuartil gaji hanya menghitung baris valid (`has_salary = True` dan gaji > 0) serta menampilkan jumlah sampel `n`.
4. `HRAnalyticsService` memiliki unit test yang memverifikasi agregasi KPI, benchmark gaji, dan kondisi filter kosong.
5. Waktu muat awal dan perpindahan tab tetap responsif menggunakan caching dan pagination.
6. Peta Tab 3 merender poligon provinsi Indonesia dari GeoJSON lokal (tanpa ketergantungan jaringan eksternal saat runtime) dan mendukung filter multi-select per 6 Wilayah/Pulau Besar.
