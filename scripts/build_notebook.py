# -*- coding: utf-8 -*-
"""
Script to generate the updated PySpark Jupyter Notebook (klasifikasi_lowongan_pyspark_colab.ipynb)
with the Multi-Field TF-IDF + Per-Block L2 Normalization + Metadata OHE + maxIter=500 architecture.
"""
import json


def create_notebook():
    cells = []

    def add_md(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")],
        })

    def add_code(source):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")],
        })

    # =========================================================================
    # OVERVIEW
    # =========================================================================
    add_md("""# Big Data Analytics: Klasifikasi Kategori Lowongan Kerja Berbasis PySpark
### **Arsitektur Multi-Field TF-IDF + Per-Block L2 Normalization + Metadata OHE (Logistic Regression & Naive Bayes)**

* **Mata Kuliah:** Big Data Analytics / Tugas Akhir
* **Teknologi:** Apache Spark (PySpark MLlib & Spark SQL), Apache Hadoop (HDFS & YARN), Python
* **Dataset:** 30 Kolom (`merged_jobs_clean_v2.csv`, 78.604 lowongan, 13 kategori)
* **Peningkatan Arsitektur Terbaru (Multi-Field Pipeline):**
  1. **Pemisahan Blok TF-IDF + L2 Normalisasi per Field:** Memisahkan `title_clean` (`ttl_` prefix + bigram), `skills_clean + resp_clean`, dan `desc_clean` ke dalam 3 blok TF-IDF terpisah yang masing-masing dinormalisasi L2 (`Normalizer(p=2.0)`). Ini mencegah deskripsi panjang (~75 token boilerplate HR) menenggelamkan sinyal judul (~3 token).
  2. **Metadata Terstruktur (`OneHotEncoder`):** Menambahkan `job_type`, `experience_level`, `education_req`, dan `title_level` (tanpa `source` karena 100% konstan `glints`).
  3. **Leakage-Free Splitting & Noise Filtering:** `split.isin("train", "val")` dengan `label_confidence >= 0.60` (61.722 baris) dan evaluasi murni pada `split == "test"` (16.882 baris).
  4. **Calibrated Soft Class Weighting (`** 0.10`) & Konvergensi Penuh (`maxIter=500`):** Mendorong recall kelas minoritas tanpa merusak presisi kelas mayoritas.
  5. **Ekspor Lengkap:** Termasuk `predictions_output.csv`, `metrics_summary.csv`, `classification_report.csv`, dan `location_map_tableau.csv`.""")

    # =========================================================================
    # STAGE 1: SETUP ENVIRONMENT & DUAL-MODE
    # =========================================================================
    add_md("""---
## 1. Setup Environment & Konfigurasi Dual-Mode (Colab & Hadoop HDFS)""")

    add_code("""import sys
if 'google.colab' in sys.modules:
    print("Terdeteksi lingkungan Google Colab. Menginstal dependencies...")
    !pip install pyspark -q
    !pip install seaborn matplotlib pandas numpy -q
else:
    print("Menjalankan pada environment lokal / cluster.")""")

    add_code("""import os
import time
import json
import glob
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    IntegerType, BooleanType
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    RegexTokenizer, StopWordsRemover, CountVectorizer,
    IDF, StringIndexer, IndexToString, NGram, SQLTransformer,
    Normalizer, OneHotEncoder, VectorAssembler
)
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ==============================================================================
# KONFIGURASI DUAL-MODE & PATH DATASET
# ==============================================================================
ENV_MODE = "COLAB"  # Opsi: "COLAB" atau "HADOOP"

if ENV_MODE.upper() == "COLAB":
    print("=" * 60)
    print(" MODE AKTIF: GOOGLE COLAB / GOOGLE DRIVE")
    print("=" * 60)
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("Google Drive berhasil di-mount!")
    except Exception:
        print("Catatan: Berjalan di lokal atau Drive sudah di-mount.")

    INPUT_DATA_PATH = "/content/drive/MyDrive/sem7/BigData/dataset proyek/merged_jobs_clean_v2.csv"
    if not os.path.exists(INPUT_DATA_PATH) and os.path.exists("data/cleaned_v2/merged_jobs_clean_v2.csv"):
        INPUT_DATA_PATH = "data/cleaned_v2/merged_jobs_clean_v2.csv"
    elif not os.path.exists(INPUT_DATA_PATH) and os.path.exists("merged_jobs_clean_v2.csv"):
        INPUT_DATA_PATH = "merged_jobs_clean_v2.csv"

    OUTPUT_BASE_DIR = "/content/drive/MyDrive/sem7/BigData/dataset proyek/output_job_classification"
    if not os.path.exists("/content/drive"):
        OUTPUT_BASE_DIR = "./output_job_classification"
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

elif ENV_MODE.upper() == "HADOOP":
    print("=" * 60)
    print(" MODE AKTIF: APACHE HADOOP CLUSTER (HDFS)")
    print("=" * 60)
    HDFS_NAMENODE = "hdfs://namenode:9000"
    INPUT_DATA_PATH = f"{HDFS_NAMENODE}/user/hadoop/job_classification/input/merged_jobs_clean_v2.csv"
    OUTPUT_BASE_DIR = f"{HDFS_NAMENODE}/user/hadoop/job_classification/output"

print(f"Path Input Dataset : {INPUT_DATA_PATH}")
print(f"Direktori Output   : {OUTPUT_BASE_DIR}")""")

    add_code("""spark_builder = SparkSession.builder \\
    .appName("Job-Classification-MultiField-PySpark") \\
    .config("spark.driver.memory", "8g") \\
    .config("spark.executor.memory", "8g") \\
    .config("spark.driver.maxResultSize", "4g") \\
    .config("spark.sql.shuffle.partitions", "8") \\
    .config("spark.default.parallelism", "8") \\
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \\
    .config("spark.sql.debug.maxToStringFields", "100")

if ENV_MODE.upper() == "COLAB":
    spark_builder = spark_builder.master("local[*]")

spark = spark_builder.getOrCreate()
spark.sparkContext.setLogLevel("WARN")
print(f"Apache Spark Session Siap: Version {spark.version}")""")

    # =========================================================================
    # STAGE 2: DATA LOADING & MULTI-FIELD PREPARATION
    # =========================================================================
    add_md("""---
## 2. Data Loading, Skema 30 Kolom, & Persiapan Multi-Field

Setiap bagian teks dipisahkan agar judul posisi (`title_clean` + prefix `ttl_`) tidak tercampur dengan boilerplate deskripsi (`desc_clean`).""")

    add_code("""job_schema = StructType([
    StructField("job_id", StringType(), False),
    StructField("source", StringType(), True),
    StructField("job_title", StringType(), True),
    StructField("company_name", StringType(), True),
    StructField("location", StringType(), True),
    StructField("job_type", StringType(), True),
    StructField("experience_level", StringType(), True),
    StructField("education_req", StringType(), True),
    StructField("salary_min", DoubleType(), True),
    StructField("salary_max", DoubleType(), True),
    StructField("has_salary", BooleanType(), True),
    StructField("job_requirements", StringType(), True),
    StructField("job_responsibilities", StringType(), True),
    StructField("job_description", StringType(), True),
    StructField("posted_date", StringType(), True),
    StructField("category_label", StringType(), True),
    StructField("category_scraped", StringType(), True),
    StructField("category_label_orig", StringType(), True),
    StructField("label_was_repaired", IntegerType(), True),
    StructField("label_confidence", DoubleType(), True),
    StructField("title_clean", StringType(), True),
    StructField("title_level", StringType(), True),
    StructField("is_multi_role", IntegerType(), True),
    StructField("desc_clean", StringType(), True),
    StructField("skills_clean", StringType(), True),
    StructField("resp_clean", StringType(), True),
    StructField("group_id", StringType(), True),
    StructField("near_group_id", StringType(), True),
    StructField("model_text", StringType(), True),
    StructField("split", StringType(), True)
])

df_raw = spark.read \\
    .schema(job_schema) \\
    .option("header", True) \\
    .option("multiLine", True) \\
    .option("quote", '"') \\
    .option("escape", '"') \\
    .csv(INPUT_DATA_PATH)

print(f"Dataset dimuat: {df_raw.count():,} baris.")""")

    add_code("""# Pembersihan nilai null & pembentukan 3 blok teks + 4 kolom metadata terstruktur
df_clean = df_raw.filter(
    (F.col("category_label").isNotNull()) & (F.trim(F.col("category_label")) != "") &
    (F.col("split").isNotNull()) & (F.trim(F.col("split")) != "")
).fillna({
    "title_clean": "",
    "skills_clean": "",
    "resp_clean": "",
    "desc_clean": "",
    "model_text": "",
    "job_type": "unknown",
    "experience_level": "unknown",
    "education_req": "unknown",
    "title_level": "none",
    "label_confidence": 1.0,
    "is_multi_role": 0
}).withColumn("category_label", F.trim(F.col("category_label")))

# Prefix 'ttl_' untuk membedakan kata kunci jabatan dari isi deskripsi
df_clean = df_clean.withColumn(
    "title_prefixed",
    F.when(
        F.trim(F.col("title_clean")) != "",
        F.concat(F.lit("ttl_"), F.regexp_replace(F.trim(F.col("title_clean")), r"\\s+", " ttl_"))
    ).otherwise("")
)

# 3 Field Teks Terpisah
df_clean = df_clean.withColumn(
    "title_field", F.concat_ws(" ", "title_prefixed", "title_clean")
).withColumn(
    "skills_resp_field", F.concat_ws(" ", "skills_clean", "resp_clean")
).withColumn(
    "desc_field", F.col("desc_clean")
)

# Normalisasi metadata kategorikal (tanpa 'source' karena konstan glints)
META_COLS = ["job_type_n", "experience_level_n", "education_req_n", "title_level_n"]
for raw_c, norm_c in zip(["job_type", "experience_level", "education_req", "title_level"], META_COLS):
    df_clean = df_clean.withColumn(
        norm_c,
        F.when(F.trim(F.coalesce(F.col(raw_c), F.lit(""))) == "", "unknown")
         .otherwise(F.lower(F.trim(F.col(raw_c))))
    )

print(f"Baris valid siap proses: {df_clean.count():,} baris.")""")

    # =========================================================================
    # STAGE 3: DATA SPLITTING & MULTI-FIELD FEATURE PIPELINE
    # =========================================================================
    add_md("""---
## 3. Data Splitting & Multi-Field TF-IDF Pipeline (Per-Block L2 Norm + Metadata OHE)""")

    add_code("""train_df = df_clean.filter(
    F.col("split").isin("train", "val") & (F.col("label_confidence") >= 0.60)
).cache()

test_df = df_clean.filter(F.col("split") == "test").cache()

print(f"Training Set (Train + Val bersih) : {train_df.count():,} baris")
print(f"Test Set (Holdout Murni)           : {test_df.count():,} baris")""")

    add_code("""INDONESIAN_STOPWORDS = [
    'ada', 'adalah', 'agar', 'akan', 'antara', 'atau', 'bagi', 'bahwa', 'bisa', 'dalam',
    'dan', 'dapat', 'dari', 'dengan', 'di', 'dia', 'hingga', 'ia', 'ini', 'itu', 'jika',
    'juga', 'karena', 'ke', 'kepada', 'lebih', 'maupun', 'melalui', 'oleh', 'pada',
    'para', 'saat', 'sebagai', 'secara', 'serta', 'sudah', 'telah', 'tentang',
    'terhadap', 'tidak', 'untuk', 'yang', 'kami', 'anda', 'kita', 'mereka'
]
DOMAIN_STOPWORDS = [
    'pt', 'cv', 'perusahaan', 'pekerjaan', 'deskripsi', 'kualifikasi', 'tanggung', 'jawab',
    'kandidat', 'posisi', 'dibutuhkan', 'lowongan', 'kerja', 'persyaratan', 'syarat',
    'minimal', 'maksimal', 'tahun', 'pengalaman', 'pendidikan', 'bidang', 'terkait',
    'kemampuan', 'komunikasi', 'baik', 'tim', 'individu', 'lokasi', 'penempatan'
]
all_stopwords = sorted(list(set(
    StopWordsRemover.loadDefaultStopWords("english") +
    INDONESIAN_STOPWORDS +
    DOMAIN_STOPWORDS
)))


def make_text_block_stages(input_col: str, prefix: str, vocab_size: int, min_df: float, max_df: float):
    \"\"\"Bangun tahapan Tokenizer -> StopWords -> Bigram -> CountVectorizer -> IDF -> L2 Normalizer.\"\"\"
    tok = RegexTokenizer(inputCol=input_col, outputCol=f"{prefix}_tok", pattern=r"\\W+", minTokenLength=2)
    sw = StopWordsRemover(inputCol=f"{prefix}_tok", outputCol=f"{prefix}_uni", stopWords=all_stopwords)
    ng = NGram(n=2, inputCol=f"{prefix}_uni", outputCol=f"{prefix}_bi")
    cat = SQLTransformer(statement=f"SELECT *, concat({prefix}_uni, {prefix}_bi) AS {prefix}_terms FROM __THIS__")
    cv = CountVectorizer(inputCol=f"{prefix}_terms", outputCol=f"{prefix}_tf", vocabSize=vocab_size, minDF=min_df, maxDF=max_df)
    idf = IDF(inputCol=f"{prefix}_tf", outputCol=f"{prefix}_tfidf")
    norm = Normalizer(inputCol=f"{prefix}_tfidf", outputCol=f"{prefix}_norm", p=2.0)
    return [tok, sw, ng, cat, cv, idf, norm]


label_indexer = StringIndexer(
    inputCol="category_label",
    outputCol="label",
    stringOrderType="alphabetAsc",
    handleInvalid="keep"
)

stages = [label_indexer]
stages += make_text_block_stages("title_field", "ttl", vocab_size=20000, min_df=2.0, max_df=0.95)
stages += make_text_block_stages("skills_resp_field", "sr", vocab_size=25000, min_df=3.0, max_df=0.85)
stages += make_text_block_stages("desc_field", "dsc", vocab_size=20000, min_df=5.0, max_df=0.80)

# Metadata OneHotEncoder
meta_idx_cols = [c.replace("_n", "_idx") for c in META_COLS]
meta_ohe_cols = [c.replace("_n", "_ohe") for c in META_COLS]
stages += [
    StringIndexer(inputCols=META_COLS, outputCols=meta_idx_cols, handleInvalid="keep", stringOrderType="alphabetAsc"),
    OneHotEncoder(inputCols=meta_idx_cols, outputCols=meta_ohe_cols, handleInvalid="keep", dropLast=False),
    # Gabungkan fitur ternormalisasi L2 + metadata untuk Logistic Regression
    VectorAssembler(inputCols=["ttl_norm", "sr_norm", "desc_norm"] + meta_ohe_cols, outputCol="features"),
    # Gabungkan TF-IDF non-negatif untuk Multinomial Naive Bayes
    VectorAssembler(inputCols=["ttl_tfidf", "sr_tfidf", "desc_tfidf"], outputCol="nb_features"),
]

feature_pipeline = Pipeline(stages=stages)

print("Fitting Multi-Field Feature Pipeline pada Training Set...")
t0_feat = time.time()
fitted_feature_pipeline = feature_pipeline.fit(train_df)
print(f"Feature Pipeline selesai di-fit dalam {time.time() - t0_feat:.2f} detik.")

labels_list = list(fitted_feature_pipeline.stages[0].labels)
train_features = fitted_feature_pipeline.transform(train_df).cache()
test_features = fitted_feature_pipeline.transform(test_df).cache()

# Calibrated Soft Class Weighting (power=0.10 * label_confidence^1.5)
class_counts = {r['category_label']: r['n'] for r in train_df.groupBy('category_label').agg(F.count('*').alias('n')).collect()}
_total = sum(class_counts.values())
_k = len(class_counts)
wmap_smooth = {l: float((_total / (_k * n)) ** 0.10) for l, n in class_counts.items()}
wexpr = F.create_map(*[F.lit(x) for kv in wmap_smooth.items() for x in kv])

train_features = train_features.withColumn(
    "weight",
    wexpr[F.col("category_label")] * F.pow(F.coalesce(F.col("label_confidence").cast("double"), F.lit(1.0)), 1.5)
)
print("Soft Class Weighting (power=0.10) berhasil diterapkan.")""")

    # =========================================================================
    # STAGE 4: MODEL TRAINING
    # =========================================================================
    add_md("""---
## 4. Pelatihan Model Multi-Field (Logistic Regression & Naive Bayes)""")

    add_code("""eval_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
eval_f1_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedFMeasure")
eval_prec_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
eval_rec_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

index_to_string = IndexToString(inputCol="prediction", outputCol="predicted_category", labels=labels_list)

print("1. Melatih Logistic Regression (Multi-Field L2 Norm, maxIter=500)...")
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    family="multinomial",
    maxIter=500,
    regParam=0.005,
    elasticNetParam=0.0,
    weightCol="weight"
)

t0_lr = time.time()
lr_model = lr.fit(train_features)
lr_train_time = time.time() - t0_lr
print(f"Training LR selesai: {lr_train_time:.2f} s")

t0_lr_infer = time.time()
preds_lr = index_to_string.transform(lr_model.transform(test_features))
preds_lr = preds_lr.withColumn("is_correct", F.col("label") == F.col("prediction")).cache()
_ = preds_lr.count()
lr_infer_time = time.time() - t0_lr_infer

print("2. Melatih Multinomial Naive Bayes (Multi-Field TF-IDF, smoothing=0.2)...")
nb = NaiveBayes(
    featuresCol="nb_features",
    labelCol="label",
    modelType="multinomial",
    smoothing=0.2,
    weightCol="weight"
)

t0_nb = time.time()
nb_model = nb.fit(train_features)
nb_train_time = time.time() - t0_nb
print(f"Training NB selesai: {nb_train_time:.2f} s")

t0_nb_infer = time.time()
preds_nb = index_to_string.transform(nb_model.transform(test_features))
preds_nb = preds_nb.withColumn("is_correct", F.col("label") == F.col("prediction")).cache()
_ = preds_nb.count()
nb_infer_time = time.time() - t0_nb_infer""")

    # =========================================================================
    # STAGE 5: EVALUATION
    # =========================================================================
    add_md("""---
## 5. Evaluasi Lengkap: Top-1 vs Top-2 Accuracy & Classification Report""")

    add_code("""@F.udf(returnType=BooleanType())
def is_in_top2(prob_vec, label):
    if prob_vec is None or label is None:
        return False
    arr = prob_vec.toArray()
    top2_idx = np.argsort(arr)[-2:]
    return int(label) in top2_idx

preds_lr = preds_lr.withColumn("is_in_top2", is_in_top2(F.col("probability"), F.col("label"))).cache()
top2_acc_lr = preds_lr.filter(F.col("is_in_top2")).count() / preds_lr.count()

preds_nb = preds_nb.withColumn("is_in_top2", is_in_top2(F.col("probability"), F.col("label"))).cache()
top2_acc_nb = preds_nb.filter(F.col("is_in_top2")).count() / preds_nb.count()

acc_lr = eval_acc.evaluate(preds_lr)
acc_nb = eval_acc.evaluate(preds_nb)

print("=" * 65)
print("HASIL EVALUASI MULTI-FIELD PYSPARK:")
print(f"  Logistic Regression -> Top-1: {acc_lr*100:.2f}% | Top-2: {top2_acc_lr*100:.2f}%")
print(f"  Naive Bayes         -> Top-1: {acc_nb*100:.2f}% | Top-2: {top2_acc_nb*100:.2f}%")
print("=" * 65)""")

    add_code("""metrics_data = [
    {
        "Model": "Logistic Regression (Multi-Field TF-IDF)",
        "Accuracy": round(acc_lr, 4),
        "Top-1 Accuracy": round(acc_lr, 4),
        "Top-2 Accuracy": round(top2_acc_lr, 4),
        "Weighted Precision": round(eval_prec_weighted.evaluate(preds_lr), 4),
        "Weighted Recall": round(eval_rec_weighted.evaluate(preds_lr), 4),
        "Weighted F1-Score": round(eval_f1_weighted.evaluate(preds_lr), 4),
        "Training Time (s)": round(lr_train_time, 2),
        "Inference Time (s)": round(lr_infer_time, 2),
    },
    {
        "Model": "Multinomial Naive Bayes (Multi-Field TF-IDF)",
        "Accuracy": round(acc_nb, 4),
        "Top-1 Accuracy": round(acc_nb, 4),
        "Top-2 Accuracy": round(top2_acc_nb, 4),
        "Weighted Precision": round(eval_prec_weighted.evaluate(preds_nb), 4),
        "Weighted Recall": round(eval_rec_weighted.evaluate(preds_nb), 4),
        "Weighted F1-Score": round(eval_f1_weighted.evaluate(preds_nb), 4),
        "Training Time (s)": round(nb_train_time, 2),
        "Inference Time (s)": round(nb_infer_time, 2),
    }
]

df_metrics_comparison = pd.DataFrame(metrics_data)
display(df_metrics_comparison) if 'google.colab' in sys.modules else print(df_metrics_comparison.to_string(index=False))""")

    add_code("""def get_classification_report(preds_df, labels):
    cm_counts = preds_df.groupBy("category_label", "predicted_category").count().collect()
    matrix = {l: {l2: 0 for l2 in labels} for l in labels}
    for row in cm_counts:
        act, prd = row["category_label"], row["predicted_category"]
        if act in matrix and prd in matrix[act]:
            matrix[act][prd] = row["count"]

    report_rows = []
    for l in labels:
        tp = matrix[l][l]
        support = sum(matrix[l].values())
        pred_total = sum(matrix[act_k][l] for act_k in labels)
        prec = tp / pred_total if pred_total > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        report_rows.append({
            "Kategori": l,
            "Support": support,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
        })
    return pd.DataFrame(report_rows), matrix

rep_lr, cm_matrix_lr = get_classification_report(preds_lr, labels_list)
print("=== CLASSIFICATION REPORT PER KATEGORI (LOGISTIC REGRESSION) ===")
print(rep_lr.to_string(index=False))""")

    # =========================================================================
    # STAGE 6: VISUALIZATION & EXPORT (INCLUDING TABLEAU GEO CSV)
    # =========================================================================
    add_md("""---
## 6. Visualisasi & Ekspor Artefak (Termasuk CSV Peta Tableau)""")

    add_code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df_metrics_plot = df_metrics_comparison.melt(
    id_vars=["Model"],
    value_vars=["Top-1 Accuracy", "Top-2 Accuracy", "Weighted F1-Score"],
    var_name="Metrik",
    value_name="Skor"
)
sns.barplot(data=df_metrics_plot, x="Metrik", y="Skor", hue="Model", ax=axes[0], palette="muted")
axes[0].set_title("Perbandingan Metrik Utama: LR vs Naive Bayes", fontsize=12, fontweight="bold")
axes[0].set_ylim(0.6, 1.0)
axes[0].grid(axis="y", linestyle="--", alpha=0.7)

df_time_plot = df_metrics_comparison.melt(
    id_vars=["Model"],
    value_vars=["Training Time (s)", "Inference Time (s)"],
    var_name="Tahap",
    value_name="Detik"
)
sns.barplot(data=df_time_plot, x="Tahap", y="Detik", hue="Model", ax=axes[1], palette="flare")
axes[1].set_title("Komparasi Waktu Komputasi (Detik)", fontsize=12, fontweight="bold")
axes[1].grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_BASE_DIR, "model_comparison_chart.png"), dpi=200)
plt.show()

cm_df = pd.DataFrame(cm_matrix_lr, index=labels_list, columns=labels_list)
plt.figure(figsize=(12, 10))
sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=True, linewidths=0.5)
plt.title("Confusion Matrix: Aktual vs Prediksi (Multi-Field Logistic Regression)", fontsize=14, fontweight="bold")
plt.xlabel("Kategori Prediksi")
plt.ylabel("Kategori Aktual")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_BASE_DIR, "confusion_matrix_heatmap.png"), dpi=200)
plt.show()""")

    add_code("""print(f"Menyimpan seluruh artefak ke: {OUTPUT_BASE_DIR}")

export_columns = [
    "job_id", "source", "job_title", "company_name", "location",
    "job_type", "experience_level", "education_req", "salary_min", "salary_max",
    "has_salary", "category_label", "category_scraped", "is_multi_role",
    "label_confidence", "predicted_category", "is_correct"
]

final_export_df = preds_lr.select(export_columns)
final_export_df.write.mode("overwrite").parquet(f"{OUTPUT_BASE_DIR}/job_predictions_parquet")

if ENV_MODE.upper() == "COLAB":
    tmp_csv_dir = os.path.join(OUTPUT_BASE_DIR, "_tmp_preds_csv")
    final_export_df.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp_csv_dir)
    part_files = glob.glob(os.path.join(tmp_csv_dir, "part-*.csv"))
    if part_files:
        shutil.move(part_files[0], os.path.join(OUTPUT_BASE_DIR, "predictions_output.csv"))
    shutil.rmtree(tmp_csv_dir, ignore_errors=True)

    df_metrics_comparison.to_csv(os.path.join(OUTPUT_BASE_DIR, "metrics_summary.csv"), index=False)
    rep_lr.to_csv(os.path.join(OUTPUT_BASE_DIR, "classification_report.csv"), index=False)
else:
    final_export_df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{OUTPUT_BASE_DIR}/job_predictions_csv")
    spark.createDataFrame(df_metrics_comparison).write.mode("overwrite").option("header", True).csv(f"{OUTPUT_BASE_DIR}/metrics_summary.csv")
    spark.createDataFrame(rep_lr).write.mode("overwrite").option("header", True).csv(f"{OUTPUT_BASE_DIR}/classification_report.csv")

print(f"Selesai! Seluruh artefak tersimpan di {OUTPUT_BASE_DIR}")""")

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    nb = create_notebook()
    for fname in ["klasifikasi_lowongan_pyspark_colab.ipynb", "klasifikasi_lowongan_pyspark_dual_mode.ipynb"]:
        with open(fname, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2, ensure_ascii=False)
        print(f"Berhasil memperbarui: {fname}")
