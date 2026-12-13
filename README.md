# Klasifikasi Lowongan Kerja Indonesia — PySpark MLlib, Streamlit, Supabase & Tableau

Proyek Akhir Big Data (**NomorKelompok_Final_Report**): sistem *end-to-end* klasifikasi otomatis lowongan kerja ke dalam **13 kategori pekerjaan** berbasis **Apache Spark (PySpark MLlib)**, dilengkapi **FastAPI Inference Microservice**, **Supabase PostgreSQL**, **Dashboard Analitik Streamlit**, serta **Visualisasi Tableau**.

---

## 1. Deskripsi Proyek & Kesimpulan Hasil Utama

### Ringkasan Sistem
Dataset gabungan berisi **78.604 lowongan kerja** (`merged_jobs_clean_v2.csv`) yang diklasifikasikan ke dalam **13 kategori**:
`Admin & HR`, `Customer Service`, `Design & Media`, `Education`, `Finance & Accounting`, `Healthcare`, `Hospitality & F&B`, `IT & Engineering`, `Manufacturing`, `Marketing`, `Operations & Logistics`, `Other`, dan `Sales & Business`.

Pipeline pemrosesan menggunakan **PySpark MLlib** dengan tahapan:
1. Pembersihan teks & normalisasi istilah teknis (URL, tag HTML, simbol bahasa pemrograman seperti `C++` / `C#`, serta stopword Bahasa Indonesia & Inggris).
2. Deduplikasi global berbasis hash untuk mencegah kebocoran data (*data leakage*) lintas *train/validation/test split*.
3. **Title-Boosting** dan pembobotan fitur **TF-IDF + L2 Normalization** sebelum masuk ke tahap klasifikasi multikelas.

### Perbandingan Performa Model (`output_job_classification/metrics_summary.csv`)

| Model | Top-1 Accuracy | Top-2 Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Training Time (s) | Inference Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (L2 Normalized)** | **79.16%** | **90.11%** | **0.7840** | **0.7916** | **0.7867** | 32.91 | 0.02 |
| Multinomial Naive Bayes | 75.39% | 87.08% | 0.7539 | 0.7539 | 0.7436 | 0.15 | 0.03 |

### Kesimpulan & Temuan Analitik Utama
* **Logistic Regression Unggul Konsisten:** Dengan Title-Boosting dan L2 Normalization, Logistic Regression mengungguli Multinomial Naive Bayes sebesar **+3.77%** pada Top-1 Accuracy (**79.16%** vs **75.39%**) dan **+4.31%** pada Weighted F1-Score (**0.7867** vs **0.7436**).
* **Lonjakan Top-2 Accuracy ke 90.11%:** Selisih **+10.95%** antara Top-1 (79.16%) dan Top-2 (90.11%) menunjukkan bahwa prediksi benar hampir selalu berada di peringkat 2 teratas—terutama pada lowongan lintas fungsi (*multi-role*).
* **Kategori Spesifik Berperforma Tinggi:** Domain dengan terminologi khas mencapai F1-Score tertinggi pada `classification_report.csv`, yaitu **Education** (`0.9343`), **Hospitality & F&B** (`0.8964`), **Finance & Accounting** (`0.8860`), dan **Healthcare** (`0.8686`).
* **Bottleneck Kelas `Other` & Tumpang Tindih Peran:** Kelas **Other** memiliki F1 terendah (`0.2027`, support `445`) karena sifatnya yang heterogen (*catch-all*). Selain itu, tumpang tindih deskripsi pekerjaan sering terjadi antara **Customer Service** (`0.5654`), **IT & Engineering** (`0.6423`), **Marketing** (`0.8137`), dan **Sales & Business** (`0.8340`).

---

## 2. Dependensi Lengkap

### A. Dashboard & Utilitas Utama (`requirements.txt`)
```text
streamlit>=1.28.0
plotly>=5.17.0
pandas>=2.0.0
numpy>=1.24.0
requests>=2.31.0
supabase>=2.0.0
python-dotenv>=1.0.0
```

### B. Microservice Inferensi PySpark (`inference_service/requirements.txt`)
```text
fastapi>=0.110.0
uvicorn[standard]>=0.29.0
pyspark>=3.5.0
pydantic>=2.6.0
numpy>=1.24.0
```

### C. Prasyarat Sistem
* **Python 3.10+**
* **Java Runtime** (OpenJDK 17 pada Docker `inference_service/Dockerfile`, atau Java 8u371+ / 11 / 17 untuk menjalankan PySpark lokal / WSL)
* **Docker** *(opsional, direkomendasikan untuk menjalankan `inference_service` secara terisolasi)*
* Akun **Supabase** dan **Tableau Desktop / Tableau Public** *(opsional; dashboard Streamlit tetap berjalan menggunakan artefak lokal jika koneksi eksternal belum dikonfigurasi)*

---

## 3. Langkah Menjalankan Secara Step-by-Step

### Langkah 1 — Setup Environment & Variabel Konfigurasi
1. Clone atau buka direktori proyek, lalu buat dan aktifkan virtual environment Python:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS / WSL:
   source .venv/bin/activate
   ```
2. Install dependensi utama:
   ```bash
   pip install -r requirements.txt
   ```
3. Salin template konfigurasi environment dan isi kredensial yang diperlukan:
   ```bash
   cp .env.example .env
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
   Variabel yang dikonfigurasi di `.env` / `.streamlit/secrets.toml`:
   * `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`
   * `PYSPARK_API_URL` (default lokal: `http://localhost:8000`)
   * `TABLEAU_DASHBOARD_MARKET_URL`, `TABLEAU_DASHBOARD_SKILLS_URL`, `TABLEAU_DASHBOARD_MODEL_URL`, `TABLEAU_DASHBOARD_PREDICTION_URL`

---

### Langkah 2 — Menjalankan Notebook PySpark & Ekspor Model

#### Opsi A: Google Colab (Direkomendasikan untuk Training)
1. Buka [colab.research.google.com](https://colab.research.google.com) dan unggah notebook `klasifikasi_lowongan_pyspark_colab.ipynb` (atau `klasifikasi_lowongan_pyspark_dual_mode.ipynb`).
2. Unggah dataset bersih `data/merged_jobs_clean.csv` pada cell bagian unggah dataset.
3. Jalankan **Runtime → Run all** untuk melatih model, menghasilkan metrik evaluasi (`output_job_classification/`), dan mengunduh artefak model.

#### Opsi B: Ekspor Model PySpark & Menjalankan Inference API (`inference_service/`)
Untuk mengaktifkan inferensi *real-time* di Streamlit melalui FastAPI:
1. Ekspor model PySpark terlatih ke direktori `saved_models/v2`:
   ```bash
   python scripts/export_pyspark_models.py --data merged_jobs_clean_v2.csv --out saved_models/v2
   ```
2. Jalankan `inference_service` menggunakan Docker:
   ```bash
   cd inference_service
   docker build -t pyspark-job-api .
   docker run -p 8000:8000 -v $(pwd)/../saved_models/v2:/app/saved_models/v2 pyspark-job-api
   ```
   *(Alternatif tanpa Docker: install `pip install -r inference_service/requirements.txt`, set `PYSPARK_MODEL_DIR=../saved_models/v2`, lalu jalankan `uvicorn main:app --host 0.0.0.0 --port 8000` dari folder `inference_service/`).*
3. Pastikan `PYSPARK_API_URL=http://localhost:8000` terpasang di `.env` atau `.streamlit/secrets.toml`.

*(Catatan: Untuk menjalankan pipeline Spark/HDFS secara penuh di WSL, gunakan `src/run_pipeline.py --config config/settings.json --output <hdfs_output_root>` atau `src/train_v2.py`.)*

---

### Langkah 3 — Setup Database Supabase (PostgreSQL)
1. Buat project baru di [supabase.com](https://supabase.com).
2. Buka **SQL Editor**, salin seluruh isi file `sql/schema_and_views.sql`, lalu jalankan (**Run**) untuk membuat tabel (`job_categories`, `model_versions`, `model_evaluations`, `job_postings`, `job_skills`, `job_predictions`) beserta 6 *analytical views* (`vw_*`).
3. Jalankan skrip *seeding* untuk mengisi data kategori, metrik model, dan sampel prediksi dari `output_job_classification/`:
   ```bash
   python scripts/seed_supabase.py --artifacts output_job_classification --max-rows 500
   ```

---

### Langkah 4 — Menjalankan Dashboard Streamlit
Jalankan aplikasi Streamlit dari root proyek:
```bash
streamlit run app.py
```
Aplikasi akan terbuka di browser (default `http://localhost:8501`) dengan 5 menu navigasi:
1. **Model Evaluation & Analytics** — ringkasan KPI, perbandingan Logistic Regression vs Naive Bayes, distribusi aktual vs prediksi, dan analisis performa per kategori.
2. **Single Classification** — klasifikasi satu lowongan kerja secara interaktif (via PySpark API atau fallback lokal).
3. **Batch Classification** — unggah file CSV untuk klasifikasi massal dan ekspor hasil prediksi.
4. **Prediction History** — riwayat prediksi yang tersimpan di Supabase PostgreSQL.
5. **Tableau Analytics** — integrasi embed dashboard Tableau dan pratinjau metrik visual.

---

### Langkah 5 — Integrasi & Ekspor Dashboard Tableau
* **Koneksi Langsung (Tableau Desktop / Cloud):** Pilih konektor **PostgreSQL**, masukkan detail host/port Supabase (SSL `Require`), lalu hubungkan ke 6 view bebas duplikasi:
  * `vw_job_category_distribution` & `vw_job_location_distribution` (Job Market Overview)
  * `vw_top_skills` (Skills Analysis)
  * `vw_model_performance` (Model Performance)
  * `vw_prediction_summary` & `vw_prediction_trends` (Prediction Analytics)
* **Ekspor CSV untuk Tableau Public:** Jika menggunakan Tableau Public, ekspor seluruh view ke CSV dengan perintah:
  ```bash
  python scripts/export_views_csv.py --out tableau_exports
  ```
  File CSV dan gambar dashboard hasil ekspor tersedia di `tableau_exports/`. Setelah dipublikasikan, masukkan URL embed ke variabel `TABLEAU_DASHBOARD_*_URL` di `.env` atau `.streamlit/secrets.toml`.

---

### Langkah 6 — Verifikasi & Pengujian
Jalankan unit & integration test bawaan:
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 4. Struktur Folder Proyek

```text
tugas akhir/
├── app.py                                      # Entry point aplikasi Streamlit dashboard
├── requirements.txt                            # Dependensi utama (Streamlit, Plotly, Supabase, dll.)
├── .env.example                                # Template variabel environment (.env)
├── .streamlit/
│   └── secrets.toml.example                    # Template secrets untuk Streamlit Cloud / lokal
├── klasifikasi_lowongan_pyspark_colab.ipynb    # Notebook pipeline training PySpark (Google Colab)
├── klasifikasi_lowongan_pyspark_dual_mode.ipynb# Notebook PySpark mode lokal & Colab
├── merged_jobs_clean_v2.csv                    # Dataset bersih hasil preprocessing v2 (78.604 baris)
├── config/
│   ├── settings.json                           # Konfigurasi pipeline, split, vocabulary & hyperparameter
│   └── stopwords_id.txt                        # Daftar stopword Bahasa Indonesia
├── data/
│   ├── merged_jobs_clean.csv                   # Dataset bersih baseline
│   └── cleaned_v2/                             # Hasil cleaning v2 & laporan perbaikan label
├── docs/
│   ├── arsitektur.md                           # Dokumentasi arsitektur sistem
│   ├── AUDIT_DAN_ROADMAP.md                    # Catatan audit data & roadmap pengembangan
│   ├── CARA_MENJALANKAN_COLAB.md               # Panduan menjalankan notebook di Google Colab
│   └── DEPLOYMENT_AND_TABLEAU.md               # Panduan deployment Supabase, Docker API & Tableau
├── inference_service/
│   ├── Dockerfile                              # Container image FastAPI + PySpark + OpenJDK 17
│   ├── main.py                                 # FastAPI inference service endpoints
│   ├── preprocessing.py                        # Preprocessing teks inferensi
│   └── requirements.txt                        # Dependensi microservice inferensi
├── services/
│   ├── __init__.py
│   ├── inference_client.py                     # Client HTTP ke FastAPI PySpark inference service
│   ├── interactive_analytics.py                # Utilitas kalkulasi analitik & metrik interaktif
│   ├── supabase_client.py                      # Client koneksi & query Supabase PostgreSQL
│   └── ui_pages.py                             # Komponen halaman & visualisasi Plotly Streamlit
├── scripts/
│   ├── build_province_map.py                   # Pemetaan lokasi ke provinsi untuk visualisasi peta
│   ├── export_pyspark_models.py                # Ekspor PipelineModel PySpark untuk inference service
│   ├── export_views_csv.py                     # Ekspor 6 SQL views Supabase ke CSV Tableau
│   └── seed_supabase.py                        # Seeder database Supabase dari artefak evaluasi
├── sql/
│   └── schema_and_views.sql                    # Skema tabel PostgreSQL & 6 SQL views analitik
├── src/
│   ├── clean_merged_jobs.py                    # Skrip pembersihan dataset awal
│   ├── clean_v2.py                             # Skrip pembersihan & perbaikan label v2
│   ├── common.py                               # Utilitas bersama preprocessing & Spark helpers
│   ├── configuration.py                        # Loader & validator config/settings.json
│   ├── predict.py                              # Skrip batch inference PySpark tanpa refit
│   ├── run_pipeline.py                         # Pipeline training & evaluasi PySpark/HDFS
│   └── train_v2.py                             # Skrip training pipeline v2
├── output_job_classification/
│   ├── metrics_summary.csv                     # Ringkasan metrik LR vs Naive Bayes (79.16% vs 75.39%)
│   ├── classification_report.csv               # Precision, Recall, F1-Score & Support per 13 kategori
│   ├── predictions_output.csv                  # Sampel output prediksi test set
│   ├── top_features.json                       # Fitur kata teratas per kategori
│   └── *.png                                   # Grafik evaluasi (confusion matrix, distribusi, dll.)
├── artifacts_v2/                               # Artefak evaluasi pipeline v2 (metrics_v2.csv, dll.)
├── artifacts_hdfs/                             # Artefak pipeline mode HDFS
├── dashboard_v1/                               # Output agregat dashboard lokal baseline
├── tableau_exports/
│   ├── *.csv                                   # Ekspor CSV dari 6 SQL views + distribusi provinsi
│   └── dashboards/                             # Screenshot dashboard Tableau (*.png)
└── tests/
    ├── test_configuration.py                   # Unit test konfigurasi & validasi parameter
    └── test_integration.py                     # Integration test alur layanan & inferensi
```
