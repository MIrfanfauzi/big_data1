# Error Diagnosis & Feature Signal Analysis

**Scope:** Quantitative diagnosis of the remaining **20.84%** classification errors (**3,519 / 16,882** test rows; **79.16%** Top-1 Accuracy, **90.11%** Top-2 Accuracy) from the current PySpark Logistic Regression model (`output_job_classification/predictions_output.csv` joined 1:1 on `job_id` with `merged_jobs_clean_v2.csv`).  
**Reproducibility:** `python scripts/analyze_errors.py`

---

## 1. Per-Class Recall & F1 Bottlenecks

The 13 classes show a stark split between well-separated verticals (Education F1=0.9343, Hospitality & F&B F1=0.8964, Finance & Accounting F1=0.8860) and four primary bottleneck classes:

| Category | Support | Precision | Recall | F1-Score | FN (Errors) | % of All Errors | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Other** *(bottleneck)* | 445 | 0.3009 | **0.1528** | **0.2027** | 377 | 10.7% | 158 |
| **Customer Service** *(bottleneck)* | 371 | 0.5912 | **0.5418** | **0.5654** | 170 | 4.8% | 139 |
| **IT & Engineering** *(bottleneck)* | 1,358 | 0.6324 | **0.6524** | **0.6423** | 472 | 13.4% | 515 |
| **Design & Media** *(bottleneck)* | 478 | 0.7372 | **0.6046** | **0.6644** | 189 | 5.4% | 103 |
| Operations & Logistics | 1,040 | 0.7109 | 0.6856 | 0.6980 | 327 | 9.3% | 290 |
| Manufacturing | 1,678 | 0.7105 | 0.7020 | 0.7062 | 500 | 14.2% | 480 |
| Marketing | 1,586 | 0.7903 | 0.8386 | 0.8137 | 256 | 7.3% | 353 |
| Admin & HR | 1,386 | 0.8001 | 0.8319 | 0.8157 | 233 | 6.6% | 288 |
| Sales & Business | 3,028 | 0.8263 | 0.8418 | 0.8340 | 479 | 13.6% | 536 |
| Healthcare | 818 | 0.8385 | 0.9010 | 0.8686 | 81 | 2.3% | 142 |
| Finance & Accounting | 1,417 | 0.8727 | 0.8998 | 0.8860 | 142 | 4.0% | 186 |
| Hospitality & F&B | 2,469 | 0.8870 | 0.9060 | 0.8964 | 232 | 6.6% | 285 |
| Education | 808 | 0.9444 | 0.9245 | 0.9343 | 61 | 1.7% | 44 |

### Key Slice Observations
- **Repaired / medium-confidence labels:** `label_was_repaired=1` (17.0% of test, n=2,864) has a **23.60%** error rate vs **20.28%** for `label_was_repaired=0`.
- **Multi-role postings:** `is_multi_role=1` (7.9% of test, n=1,326) actually has a *lower* error rate (**16.06%**) than `is_multi_role=0` (**21.25%**).
- **Confidence bands:** `0.60–0.79` (48.4% of test, error 20.16%), `0.80–0.99` (17.0%, error 23.60%), `1.00` (34.7%, error 20.44%).

---

## 2. Top Misclassified Pairs

The top 3 symmetric confused pairs alone account for **808 errors (22.97% of all 3,519 errors)**:

| Symmetric Pair (A <-> B) | Total Errors | % of All Errors | A -> B | B -> A |
|---|---:|---:|---:|---:|
| **IT & Engineering <-> Manufacturing** | **337** | **9.58%** | 147 | 190 |
| **Marketing <-> Sales & Business** | **247** | **7.02%** | 114 | 133 |
| **Manufacturing <-> Operations & Logistics** | **224** | **6.37%** | 100 | 124 |
| Hospitality & F&B <-> Other | 179 | 5.09% | 45 | 134 |
| IT & Engineering <-> Sales & Business | 147 | 4.18% | 89 | 58 |
| Design & Media <-> Marketing | 100 | 2.84% | 67 | 33 |
| Hospitality & F&B <-> Sales & Business | 95 | 2.70% | 61 | 34 |
| Design & Media <-> IT & Engineering | 94 | 2.67% | 52 | 42 |
| Other <-> Sales & Business | 88 | 2.50% | 59 | 29 |
| Finance & Accounting <-> Sales & Business | 87 | 2.47% | 39 | 48 |

### `Other` Class Breakdown (FN = 377, FP = 158)
`Other` is a residual catch-all category with severe recall loss (15.28%):
- **Actual `Other` predicted elsewhere (FN=377):** `Hospitality & F&B` 134 (35.5%), `Sales & Business` 59 (15.6%), `Manufacturing` 36 (9.5%), `Admin & HR` 30 (8.0%), `Healthcare` 29 (7.7%), `IT & Engineering` 28 (7.4%).
- **Other classes predicted as `Other` (FP=158):** `Hospitality & F&B` 45 (28.5%), `Sales & Business` 29 (18.4%), `Admin & HR` 19 (12.0%), `IT & Engineering` 17 (10.8%), `Healthcare` 17 (10.8%), `Manufacturing` 13 (8.2%).

---

## 3. Structured Metadata Predictive Signal

Global association with `category_label` on the test set (n=16,882):

| Metadata Field | Unique Values | Unknown/None Rate | Cramer's V | Mutual Info | Notes |
|---|---:|---:|---:|---:|---|
| `education_req` | 3 | 61.7% | **0.2780** | **0.0760** | Strongest global metadata signal |
| `experience_level` | 4 | 51.4% | **0.1938** | **0.0578** | Strongest for Ops vs Manufacturing |
| `job_type` | 5 | 10.1% | 0.1407 | 0.0308 | Useful for internships/part-time |
| `title_level` | 5 | 80.3% | 0.1370 | 0.0369 | High missingness, helpful when present |
| `source` | 1 | 0.0% | **0.0000** | **0.0000** | Constant (`glints` across all 78,604 rows) |

### Pairwise Signal Within Confused Pairs
- **Manufacturing vs IT & Engineering (n=3,036):**
  - `education_req`: **Cramer's V = 0.2055** (`high_school` n=650 -> 74.9% Manufacturing).
  - `experience_level`: **Cramer's V = 0.1820** (`3-5` n=114 -> 76.3% Manufacturing).
  - `job_type` (0.0880), `title_level` (0.0100).
- **Sales & Business vs Marketing (n=4,614):**
  - `experience_level`: **Cramer's V = 0.2203** (`0-1` n=531 -> 50.7% Sales vs 65.6% base rate).
  - `title_level`: **Cramer's V = 0.1807** (`intern` n=91 -> 23.1% Sales / 76.9% Marketing).
  - `education_req`: **Cramer's V = 0.1634** (`high_school` n=1,363 -> 54.4% Sales).
  - `job_type`: **Cramer's V = 0.1260** (`internship` n=69 -> 27.5% Sales / 72.5% Marketing).
- **Operations & Logistics vs Manufacturing (n=2,718):**
  - `experience_level`: **Cramer's V = 0.3212** (`3-5` n=210 -> 58.6% Operations & Logistics vs 38.3% base rate).
  - `education_req`: **Cramer's V = 0.2284** (`diploma` n=179 -> 67.6% Operations & Logistics).
  - `job_type`: **Cramer's V = 0.1957** (`part_time` n=55 -> 78.2% Operations & Logistics).

---

## 4. Boilerplate Dilution & Controlled Feature Ablation

### Text Field Length & Sparsity (Test Set)
- `title_clean`: 0.0% empty | mean **3.0 tokens** (median 3.0, p90 5.0) — ultra-dense signal.
- `skills_clean`: 48.0% empty | mean **4.8 tokens** (median 4.0, p90 12.0).
- `resp_clean`: 48.5% empty | mean **68.5 tokens** (median 20.0, p90 212.0).
- `desc_clean`: 0.0% empty | mean **74.9 tokens** (median 28.0, p90 221.0) — ~25x longer than `title_clean`, diluting title tokens when concatenated into a single TF-IDF matrix.

### Controlled Ablation (`train+val` with `label_confidence >= 0.60`, n=61,722 -> `test`, n=16,882; LogReg `C=2.0`)

| Feature Configuration | Top-1 Acc | Top-2 Acc | Weighted F1 | Macro F1 | `Other` F1 | `CustSvc` F1 | `IT&Eng` F1 | `Design` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Concatenated Single TF-IDF (word 1–2) | 0.8075 | 0.9103 | 0.7983 | 0.7401 | 0.1614 | 0.5759 | 0.6567 | 0.6430 |
| 2. Separated Fields (word 1–2 weighted) | 0.8180 | **0.9165** | 0.8107 | 0.7562 | 0.1750 | 0.6021 | **0.6775** | 0.6967 |
| **3. Separated + Title (`word 1–2` + `char_wb 3–5`)** | **0.8184** | 0.9154 | **0.8115** | **0.7589** | **0.1895** | **0.6170** | 0.6742 | **0.7087** |
| 4. Separated + Title `char_wb` + All Metadata (w=0.8) | 0.8165 | 0.9158 | 0.8098 | 0.7563 | 0.1849 | 0.5988 | 0.6713 | 0.7094 |

### Key Takeaways
1. **Separating text fields beats single-vector concatenation by +1.05 pp Top-1 (80.75% -> 81.80%) and +0.0161 Macro F1**, with massive gains on `Design & Media` (+0.0537 F1), `Customer Service` (+0.0262 F1), and `IT & Engineering` (+0.0208 F1). Down-weighting `desc_clean` (w=0.6, `min_df=5`, `max_df=0.75`) prevents 75-token boilerplate descriptions from drowning out 3-token job titles.
2. **Adding `char_wb` (3–5) n-grams on `title_clean`** further lifts Macro F1 to **0.7589** (+0.0188 vs baseline) and boosts `Other` (+0.0281 F1), `Customer Service` (+0.0411 F1), and `Design & Media` (+0.0657 F1) by capturing subword/bilingual Indonesian-English morphology.
3. **Naively adding all metadata at weight 0.8 slightly regresses Top-1 (-0.19 pp vs #3)** because `source` is constant (`glints`), `title_level` is 80.3% unknown, and high-missingness categoricals add noise when weighted heavily.

---

## 5. Recommendations for `ai-engineer`

1. **Replace single `boosted_text` TF-IDF with separate per-field vectorizers** (`FeatureUnion` / `ColumnTransformer` or PySpark multi-column `CountVectorizer` + `IDF` + `VectorAssembler` with per-block `Normalizer(p=2.0)`):
   - `title_clean`: word (1–2) + `char_wb` (3–5), `min_df=2`, highest block weight (~1.6–1.8).
   - `skills_clean + resp_clean`: word (1–2), `min_df=3`, `max_df=0.85`, medium weight (~1.1).
   - `desc_clean`: word (1–2), `min_df=5`, `max_df=0.75`, lower weight (~0.5–0.6) to curb boilerplate dilution.
2. **Selectively include only high-signal metadata with low weight (~0.2–0.3) or tree/stacking meta-features**:
   - Keep `education_req` (Cramer's V=0.2780), `experience_level` (V=0.1938, V=0.3212 on Ops vs Mfg), and `job_type` (V=0.1407).
   - **Drop `source`** (constant `glints` across all 78,604 rows) and be cautious with `title_level` (80.3% unknown).
3. **Address `Other` & `Customer Service` recall**:
   - Consider calibrated probability thresholds or a slightly stronger class-weight exponent on `Customer Service` / `Design & Media` (while avoiding over-predicting `Other`, which is inherently noisy and overlaps heavily with `Hospitality & F&B`).
