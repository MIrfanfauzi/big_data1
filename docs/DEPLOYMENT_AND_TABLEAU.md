# Panduan Integrasi & Deployment: PySpark / Multi-Field TF-IDF + Streamlit + Tableau Desktop

## 1. Arsitektur Alur Data Aktual
Sistem berjalan secara terpadu tanpa dependensi database eksternal maupun microservice API terpisah:
1. **Dataset Sumber:** Dataset Glints bersih berjumlah **78.604 baris** (`data/merged_jobs_clean_v2.csv`).
2. **Pemrosesan & Pemodelan:** Pipeline **PySpark MLlib** (`klasifikasi_lowongan_pyspark_colab.ipynb`, `src/run_pipeline.py`, `src/train_v2.py`) dan **Multi-Field TF-IDF** (`scripts/train_improved_model.py`) melatih serta mengevaluasi **Logistic Regression** dan **Naive Bayes** (`ComplementNB` & `MultinomialNB`).
3. **Artefak Output:** Hasil evaluasi dan prediksi disimpan ke file CSV/JSON lokal pada `output_job_classification/` dan `tableau_exports/`.
4. **Lapisan Visualisasi:**
   * **Streamlit Dashboard** (`app.py`) membaca langsung artefak lokal (`output_job_classification/` dan `tableau_exports/`).
   * **Tableau Desktop** membaca langsung file CSV terstruktur pada `tableau_exports/` dan `output_job_classification/location_map_tableau.csv`.

## 2. Deployment Frontend Streamlit
* **Menjalankan secara Lokal:**
  ```bash
  pip install -r requirements.txt
  streamlit run app.py
  ```
* **Deploy ke Streamlit Community Cloud:**
  1. Hubungkan repositori GitHub proyek ini ke [share.streamlit.io](https://share.streamlit.io).
  2. Pilih main file path `app.py` dan Python 3.10+.
  3. Pastikan folder `output_job_classification/` dan `tableau_exports/` tersedia di repositori sehingga dashboard langsung menampilkan seluruh metrik, peta provinsi, confusion matrix, dan audit data tanpa konfigurasi database tambahan.

## 3. Konfigurasi 4 Dashboard di Tableau Desktop
1. Buka **Tableau Desktop**, pilih **Connect → To a File → Text File**.
2. Muat file CSV dari direktori `tableau_exports/` sesuai kebutuhan dashboard:
   * **Dashboard 1 (Job Market Overview):** `vw_job_category_distribution.csv`, `vw_job_location_distribution.csv`, dan `job_province_distribution.csv` (atau `output_job_classification/location_map_tableau.csv` untuk peta provinsi).
   * **Dashboard 2 (Skills Analysis):** `vw_top_skills.csv`
   * **Dashboard 3 (Model Performance):** `vw_model_performance.csv`
   * **Dashboard 4 (Prediction Analytics):** `vw_prediction_summary.csv` dan `vw_prediction_trends.csv`
3. Untuk memperbarui agregasi peta provinsi dari hasil prediksi terbaru (`output_job_classification/predictions_output.csv`), jalankan:
   ```bash
   python scripts/prepare_tableau_geo.py
   ```
4. Simpan workbook (`.twb` / `.twbx`) atau publikasikan ke **Tableau Public** untuk dibagikan secara daring.
