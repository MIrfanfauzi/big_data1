# Klasifikasi Lowongan Kerja Indonesia — PySpark MLlib, Streamlit & Tableau Desktop

Proyek Akhir Big Data (**Kelompok 12**): sistem *end-to-end* klasifikasi otomatis lowongan kerja ke dalam **13 kategori pekerjaan** berbasis **Glints dataset (78.604 baris)**, **Apache Spark (PySpark MLlib)** / **Multi-Field TF-IDF (Logistic Regression & Naive Bayes)**, **Dashboard Analitik Streamlit**, serta **Visualisasi Tableau Desktop**.

> **Live Dashboard Deployment (Streamlit Community Cloud):** https://bigdata1-fc2cxkyhsbasxy2cwlvij2.streamlit.app/
> **Repository GitHub:** https://github.com/Ridhorizqullah/big_data

---

## 1. Deskripsi Proyek & Kesimpulan Hasil Utama

### Ringkasan Arsitektur & Sistem
```text
Glints Dataset (78.604 baris, merged_jobs_clean_v2.csv)
   └──► PySpark MLlib / Multi-Field TF-IDF (Logistic Regression & Naive Bayes)
           └──► Artefak Evaluasi & Ekspor CSV (output_job_classification/, tableau_exports/)
                   ├──► Streamlit Dashboard (app.py)
                   └──► Tableau Desktop (CSV / Dashboard PNG)
```

Dataset gabungan berisi **78.604 lowongan kerja** (`merged_jobs_clean_v2.csv`) yang diklasifikasikan ke dalam **13 kategori**:
`Admin & HR`, `Customer Service`, `Design & Media`, `Education`, `Finance & Accounting`, `Healthcare`, `Hospitality & F&B`, `IT & Engineering`, `Manufacturing`, `Marketing`, `Operations & Logistics`, `Other`, dan `Sales & Business`.

Pipeline pemrosesan menggunakan **PySpark MLlib** & **Multi-Field TF-IDF** dengan tahapan:
1. Pembersihan teks & normalisasi istilah teknis (URL, tag HTML, simbol bahasa pemrograman seperti `C++` / `C#`, serta stopword Bahasa Indonesia & Inggris).
2. Deduplikasi global berbasis hash untuk mencegah kebocoran data (*data leakage*) lintas *train/validation/test split*.
3. **Title-Boosting** dan pembobotan fitur **Multi-Field TF-IDF + L2 Normalization** sebelum masuk ke tahap klasifikasi multikelas.

### Perbandingan Performa Model (`output_job_classification/metrics_summary.csv`)

| Model | Top-1 Accuracy | Top-2 Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Training Time (s) | Inference Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Multi-Field TF-IDF)** | **81.53%** | **91.41%** | **0.8060** | **0.8153** | **0.8089** | 157.87 | 0.15 |
| Complement Naive Bayes (Multi-Field TF-IDF) | 78.51% | 89.25% | 0.7775 | 0.7851 | 0.7730 | 0.90 | 0.12 |
| Multinomial Naive Bayes (Multi-Field TF-IDF) | 77.43% | 89.44% | 0.7677 | 0.7743 | 0.7690 | 0.58 | 0.23 |

### Kesimpulan & Temuan Analitik Utama
* **Logistic Regression Unggul Konsisten:** Dengan pemisahan fitur multi-field (`title_clean` word + `char_wb` n-gram, `skills_clean` + `resp_clean`, `desc_clean`, serta metadata terstruktur), Logistic Regression mencapai Top-1 Accuracy **81.53%** dan Weighted F1-Score **0.8089** (unggul **+3.02%** Top-1 atas Complement Naive Bayes dan **+4.10%** atas Multinomial Naive Bayes).
* **Lonjakan Top-2 Accuracy ke 91.41%:** Selisih **+9.88%** antara Top-1 (81.53%) dan Top-2 (91.41%) menunjukkan bahwa prediksi benar hampir selalu berada di peringkat 2 teratas—terutama pada lowongan lintas fungsi (*multi-role*).
* **Kategori Spesifik Berperforma Tinggi:** Domain dengan terminologi khas mencapai F1-Score tertinggi pada `classification_report.csv`, yaitu **Education** (`0.9439`), **Hospitality & F&B** (`0.9106`), **Healthcare** (`0.9032`), dan **Finance & Accounting** (`0.9022`).
* **Bottleneck Kelas `Other` & Tumpang Tindih Peran:** Kelas **Other** memiliki F1 terendah (`0.1797`, support `445`) karena sifatnya yang heterogen (*catch-all*). Selain itu, tumpang tindih deskripsi pekerjaan masih terjadi antara **Customer Service** (`0.5948`), **IT & Engineering** (`0.6703`), **Design & Media** (`0.7055`), **Marketing** (`0.8445`), dan **Sales & Business** (`0.8532`).

---

## 2. Dependensi Lengkap

### A. Dashboard, Evaluasi & Utilitas (`requirements.txt`)
```text
streamlit>=1.28.0
plotly>=5.17.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
scipy>=1.10.0
```

### B. Prasyarat Sistem
* **Python 3.10+**
* **Java Runtime** (Java 8u371+ / 11 / 17 untuk menjalankan PySpark lokal / WSL jika menjalankan pipeline Spark secara lokal)
* **Tableau Desktop / Tableau Public** *(opsional; untuk membuka dan mempublikasikan workbook analitik dari file CSV di `tableau_exports/`)*

---

## 3. Langkah Menjalankan Secara Step-by-Step

### Langkah 1 — Setup Environment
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

---

### Langkah 2 — Menjalankan Notebook PySpark / Pipeline Training
1. Buka [colab.research.google.com](https://colab.research.google.com) dan unggah notebook `klasifikasi_lowongan_pyspark_colab.ipynb`.
2. Unggah dataset bersih `data/merged_jobs_clean_v2.csv` (atau `data/merged_jobs_clean.csv`) pada cell bagian unggah dataset.
3. Jalankan **Runtime → Run all** untuk melatih model Logistic Regression dan Naive Bayes, menghasilkan metrik evaluasi (`output_job_classification/`), dan menyimpan artefak prediksi.

*(Catatan: Untuk menjalankan pipeline Spark/HDFS secara penuh di WSL, gunakan `src/run_pipeline.py --config config/settings.json --output <hdfs_output_root>` atau `src/train_v2.py`. Untuk training Multi-Field TF-IDF berbasis `scikit-learn`, jalankan `python scripts/train_improved_model.py`.)*

---

### Langkah 3 — Menjalankan Dashboard Streamlit
Jalankan aplikasi Streamlit dari root proyek:
```bash
streamlit run app.py
```
Aplikasi akan terbuka di browser (default `http://localhost:8501`) dengan 5 tab analitik utama:
1. **Ringkasan & Kesimpulan** — KPI utama, perbandingan performa Logistic Regression vs Naive Bayes, dan 4 temuan analitik utama.
2. **Peta Indonesia & Tableau** — peta sebaran lowongan kerja per provinsi di Indonesia serta integrasi panduan/ekspor Tableau Desktop.
3. **Confusion Matrix & Error Analysis** — confusion matrix interaktif, pasangan misklasifikasi teratas, dan performa per 13 kategori.
4. **Distribusi Pasar & Gaji** — analisis distribusi kategori pekerjaan dan rentang kompensasi gaji.
5. **Eksplorasi & Audit Data** — tabel audit sampel prediksi test set yang dapat difilter dan diekspor.

---

### Langkah 4 — Visualisasi di Tableau Desktop
1. Buka **Tableau Desktop** dan pilih konektor **Text File (CSV)**.
2. Arahkan ke file CSV analitik di direktori `tableau_exports/` dan `output_job_classification/`:
   * `tableau_exports/vw_job_category_distribution.csv` & `tableau_exports/vw_job_location_distribution.csv` (Job Market Overview)
   * `tableau_exports/job_province_distribution.csv` & `output_job_classification/location_map_tableau.csv` (Peta Sebaran Provinsi Indonesia)
   * `tableau_exports/vw_top_skills.csv` (Skills Analysis)
   * `tableau_exports/vw_model_performance.csv` (Model Performance)
   * `tableau_exports/vw_prediction_summary.csv` & `tableau_exports/vw_prediction_trends.csv` (Prediction Analytics)
3. Pratinjau gambar dashboard Tableau tersedia di `tableau_exports/dashboards/`.

---

### Langkah 5 — Verifikasi, Analisis Error & Pengujian
1. Jalankan unit & integration test bawaan:
   ```bash
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
2. Regenerasi agregasi peta provinsi Tableau dari hasil prediksi (`output_job_classification/predictions_output.csv`):
   ```bash
   python scripts/prepare_tableau_geo.py
   ```
3. Jalankan diagnosis error & analisis sinyal fitur pada test set:
   ```bash
   python scripts/analyze_errors.py --merged-csv data/merged_jobs_clean_v2.csv --skip-ablation
   ```
   *(Hapus `--skip-ablation` jika ingin menjalankan eksperimen ablasi fitur `scikit-learn` secara penuh.)*

---

## 4. Struktur Folder Proyek

```text
tugas akhir/
├── app.py                                      # Entry point aplikasi Streamlit dashboard
├── requirements.txt                            # Dependensi utama (Streamlit, Plotly, scikit-learn, dll.)
├── klasifikasi_lowongan_pyspark_colab.ipynb    # Notebook pipeline training PySpark (Google Colab)
├── config/
│   ├── settings.json                           # Konfigurasi pipeline, split, vocabulary & hyperparameter
│   └── stopwords_id.txt                        # Daftar stopword Bahasa Indonesia
├── data/
│   ├── merged_jobs_clean.csv                   # Dataset bersih baseline
│   ├── merged_jobs_clean_v2.csv                # Dataset bersih hasil preprocessing v2 (78.604 baris)
│   └── cleaned_v2/                             # Hasil cleaning v2 & laporan perbaikan label
├── docs/
│   ├── arsitektur.md                           # Dokumentasi arsitektur sistem
│   ├── AUDIT_DAN_ROADMAP.md                    # Catatan audit data & roadmap pengembangan
│   ├── CARA_MENJALANKAN_COLAB.md               # Panduan menjalankan notebook di Google Colab
│   ├── DEPLOYMENT_AND_TABLEAU.md               # Panduan deployment Streamlit Cloud & Tableau Desktop
│   └── ERROR_DIAGNOSIS.md                      # Laporan diagnosis error & ablasi fitur
├── services/
│   ├── __init__.py
│   ├── analytics_engine.py                     # Mesin kalkulasi KPI & perbandingan model
│   ├── geo_mapper.py                           # Pemetaan lokasi kerja ke provinsi Indonesia
│   ├── insights_content.py                     # Konten temuan analitik terstruktur
│   └── interactive_analytics.py                # Utilitas kalkulasi analitik & visualisasi Plotly
├── scripts/
│   ├── analyze_errors.py                       # Diagnosis error, sinyal metadata & ablasi fitur
│   ├── build_province_map.py                   # Pemetaan lokasi ke provinsi untuk visualisasi peta
│   ├── prepare_tableau_geo.py                  # Agregasi lokasi provinsi untuk peta Tableau
│   └── train_improved_model.py                 # Training & evaluasi model Multi-Field TF-IDF (sklearn)
├── src/
│   ├── clean_merged_jobs.py                    # Skrip pembersihan dataset awal
│   ├── clean_v2.py                             # Skrip pembersihan & perbaikan label v2
│   ├── common.py                               # Utilitas bersama preprocessing & Spark helpers
│   ├── configuration.py                        # Loader & validator config/settings.json
│   ├── predict.py                              # Skrip batch inference PySpark tanpa refit
│   ├── run_pipeline.py                         # Pipeline training & evaluasi PySpark/HDFS
│   └── train_v2.py                             # Skrip training pipeline v2
├── output_job_classification/
│   ├── metrics_summary.csv                     # Ringkasan metrik LR vs ComplementNB vs MultinomialNB
│   ├── classification_report.csv               # Precision, Recall, F1-Score & Support per 13 kategori
│   ├── predictions_output.csv                  # Sampel output prediksi test set
│   ├── top_features.json                       # Fitur kata teratas per kategori
│   └── *.png                                   # Grafik evaluasi (confusion matrix, distribusi, dll.)
├── artifacts_v2/                               # Artefak evaluasi pipeline v2 (metrics_v2.csv, dll.)
├── artifacts_hdfs/                             # Artefak pipeline mode HDFS
├── dashboard_v1/                               # Output agregat dashboard lokal baseline
├── tableau_exports/
│   ├── *.csv                                   # Ekspor CSV analitik + distribusi provinsi untuk Tableau
│   └── dashboards/                             # Screenshot dashboard Tableau (*.png)
└── tests/
    ├── test_configuration.py                   # Unit test konfigurasi & validasi parameter
    └── test_integration.py                     # Integration test alur layanan & analitik
```
