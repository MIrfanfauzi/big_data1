"""Structured analytical content in Indonesian for the Job Market Classification dashboard.

Contains non-emoji constants and helper accessors grounded in the PySpark evaluation
artifacts (`output_job_classification/metrics_summary.csv`, `classification_report.csv`,
and `predictions_output.csv`).
"""

from __future__ import annotations

from typing import Any

BASELINE_ACCURACY: float = 0.7032

PROJECT_GOAL: dict[str, Any] = {
    "title": "Tujuan Proyek: Klasifikasi Otomatis & Pemetaan Pasar Kerja Indonesia",
    "summary": (
        "Proyek ini membangun pipeline klasifikasi Big Data berbasis Multi-Field TF-IDF "
        "untuk mengklasifikasikan 78.604 lowongan kerja berbahasa Indonesia dan Inggris "
        "ke dalam 13 kategori industri standar secara otomatis, membandingkan performa "
        "Logistic Regression (Multi-Field TF-IDF) terhadap Complement Naive Bayes dan "
        "Multinomial Naive Bayes, serta memetakan sebaran permintaan tenaga kerja dan gaji di Indonesia."
    ),
    "highlights": [
        {
            "label": "Skala Dataset",
            "value": "78.604 lowongan (16.882 data uji)",
            "detail": "Lowongan bilingual Indonesia-Inggris dengan pemisahan train+val (61.722) dan test (16.882) bebas kebocoran data.",
        },
        {
            "label": "Arsitektur Fitur",
            "value": "Multi-Field TF-IDF + Title Char N-Gram + Metadata",
            "detail": "Pemisahan bobot judul (word + char_wb 3-5), keahlian/tanggung jawab, deskripsi, dan metadata terstruktur.",
        },
        {
            "label": "Komparasi Model",
            "value": "Logistic Regression vs Complement & Multinomial NB",
            "detail": "Evaluasi trade-off akurasi Top-1 (81,53% vs 78,51% / 77,43%) dan kecepatan latih (157,87 dtk vs 0,90 / 0,58 dtk).",
        },
        {
            "label": "Pemetaan Geospasial",
            "value": "Peta Interaktif & Ekspor Tableau",
            "detail": "Normalisasi lokasi ke level provinsi/kota Indonesia untuk analisis volume, kategori dominan, dan gaji.",
        },
    ],
}

TOP1_VS_TOP2_EXPLANATION: dict[str, Any] = {
    "title": "Mengapa Melaporkan Prediksi Utama (Top-1) dan Rekomendasi Top-2?",
    "summary": (
        "Banyak lowongan kerja modern bersifat hybrid atau multi-role (mencakup lebih dari satu "
        "fungsi kerja sekaligus), sehingga satu label tunggal sering kali tidak cukup mewakili "
        "cakupan peran sebenarnya."
    ),
    "metrics": [
        {
            "name": "Prediksi Utama (Top-1)",
            "lr_score": "81,53%",
            "nb_score": "78,51% (CNB) / 77,43% (MNB)",
            "meaning": (
                "Mengukur ketepatan model saat hanya memilih 1 kategori dengan probabilitas tertinggi. "
                "Cocok untuk kategorisasi otomatis tunggal di portal lowongan."
            ),
        },
        {
            "name": "Rekomendasi Top-2",
            "lr_score": "91,41%",
            "nb_score": "89,25% (CNB) / 89,44% (MNB)",
            "meaning": (
                "Mengukur apakah kategori sebenarnya termasuk dalam 2 prediksi probabilitas tertinggi. "
                "Sangat relevan untuk lowongan hybrid (misalnya Sales-Marketing atau IT-Manufacturing) "
                "agar sistem tetap memberikan rekomendasi kategori yang tepat."
            ),
        },
    ],
    "takeaway": (
        "Selisih +9,88 poin persentase pada Logistic Regression (dari 81,53% ke 91,41%) membuktikan "
        "bahwa ketika prediksi pertama meleset pada peran lintas-fungsi, kategori yang benar hampir "
        "selalu berada di peringkat kedua."
    ),
}

ANALYTICAL_CONCLUSIONS: list[dict[str, str]] = [
    {
        "id": "title_boosting_l2",
        "title": "1. Multi-Field TF-IDF & Title Char N-Gram Meningkatkan Akurasi +11,21%",
        "metric": "70,32% -> 81,53% (+11,21 poin persentase)",
        "summary": (
            "Pemisahan blok TF-IDF untuk judul (word 1-2 + char_wb 3-5), keahlian/tanggung jawab, "
            "deskripsi, dan metadata terstruktur mendorong akurasi Top-1 Logistic Regression dari "
            "baseline 70,32% (dan model L2 sebelumnya 79,16%) menjadi 81,53% (Weighted F1-Score 80,89%)."
        ),
        "implication": (
            "Memisahkan representasi judul dan keahlian mencegah teks boilerplate deskripsi panjang "
            "mengaburkan sinyal semantik utama pada judul lowongan."
        ),
    },
    {
        "id": "lr_vs_nb_tradeoff",
        "title": "2. Trade-Off Akurasi vs Kecepatan: Logistic Regression vs Naive Bayes",
        "metric": "LR 81,53% (157,87 dtk) vs CNB 78,51% (0,90 dtk) / MNB 77,43% (0,58 dtk)",
        "summary": (
            "Logistic Regression (Multi-Field TF-IDF) unggul +3,02 poin atas Complement NB pada Top-1 "
            "(81,53% vs 78,51%) dan +2,16 poin pada Top-2 (91,41% vs 89,25%) dengan inferensi 0,15 detik. "
            "Sebaliknya, Complement NB dan Multinomial NB melatih jauh lebih cepat (0,90 dan 0,58 detik)."
        ),
        "implication": (
            "Gunakan Logistic Regression untuk produksi dan kualitas klasifikasi terbaik, sementara "
            "Complement/Multinomial Naive Bayes ideal untuk eksperimen cepat atau pembaruan berlatensi rendah."
        ),
    },
    {
        "id": "other_and_multirole_bottleneck",
        "title": "3. Bottleneck Kelas 'Other' (F1 17,97%) & Peningkatan Peran Teknis",
        "metric": "Other F1: 17,97% (Support 445) | Manufacturing <-> IT: 302 kesalahan",
        "summary": (
            "Kategori dengan kosakata spesifik mencetak F1 tertinggi: Education (94,39%), "
            "Hospitality & F&B (91,06%), Healthcare (90,32%), dan Finance & Accounting (90,22%). "
            "Pemisahan fitur juga menaikkan F1 Design & Media (70,55%), Manufacturing (74,23%), dan "
            "IT & Engineering (67,03%), serta menekan misklasifikasi dua arah Manufacturing <-> IT menjadi "
            "302 kasus (turun dari 337). Kelas 'Other' tetap rendah (F1 17,97%, Precision 32,93%, Recall 12,36%) "
            "karena sifatnya yang heterogen."
        ),
        "implication": (
            "Kualitas dataset dapat ditingkatkan lebih lanjut dengan memecah kelas 'Other' ke sub-kategori "
            "spesifik serta memperkaya label pada peran teknis lintas-industri."
        ),
    },
    {
        "id": "top2_solves_overlap",
        "title": "4. Rekomendasi Top-2 (91,41%) Mengatasi Irisan Sales, Marketing, dan CS",
        "metric": "Top-2 Accuracy: 91,41% (LR) / 89,25% (CNB) / 89,44% (MNB)",
        "summary": (
            "Pada data uji (16.882 lowongan, termasuk 1.326 lowongan multi-role), kesalahan "
            "klasifikasi utama masih terkonsentrasi pada kategori yang secara bisnis berdekatan, seperti "
            "Sales & Business <-> Marketing (213 kasus, turun dari 247) dan Customer Service (F1 59,48%, "
            "naik dari 56,54%) yang sering tumpang tindih dengan peran komersial dan operasional."
        ),
        "implication": (
            "Menampilkan 2 rekomendasi kategori teratas (Top-2) mencapai cakupan 91,41%, sehingga "
            "memberikan pengalaman pencarian dan penandaan lowongan yang jauh lebih akurat."
        ),
    },
]

MAP_AND_TABLEAU_GUIDE: dict[str, Any] = {
    "title": "Panduan Peta Indonesia di Streamlit & Ekspor ke Tableau Desktop",
    "streamlit_map": {
        "heading": "Cara Kerja Peta Indonesia di Streamlit",
        "steps": [
            "Setiap nilai lokasi mentah pada data prediksi dinormalisasi ke provinsi, kota bersih, serta koordinat lintang (lat) dan bujur (lon) Indonesia.",
            "Lokasi yang tidak spesifik (misalnya 'Indonesia', 'Remote', atau kosong) dipetakan ke titik fallback terstandar agar tidak menghasilkan nilai 'Unknown' yang memecah visualisasi.",
            "Peta interaktif menampilkan agregasi per wilayah: total lowongan (ukuran titik), kategori dominan (warna), akurasi prediksi, dan rata-rata batas gaji maksimum.",
        ],
    },
    "tableau_desktop": {
        "heading": "Cara Memuat location_map_tableau.csv di Tableau Desktop",
        "csv_path": "output_job_classification/location_map_tableau.csv",
        "steps": [
            "Unduh atau buka file output_job_classification/location_map_tableau.csv melalui tombol ekspor pada tab Peta Indonesia & Tableau.",
            "Di Tableau Desktop, pilih Connect -> To a File -> Text File, lalu pilih location_map_tableau.csv.",
            "Pastikan kolom lat memiliki Geographic Role: Latitude dan kolom lon memiliki Geographic Role: Longitude.",
            "Seret lon ke Columns dan lat ke Rows, lalu gunakan province, total_jobs (Size), top_category (Color), serta accuracy_pct dan avg_salary_max (Tooltip/Detail).",
        ],
    },
}


def get_analytical_summary() -> dict[str, Any]:
    """Return all analytical insight sections as a single structured dictionary."""
    return {
        "baseline_accuracy": BASELINE_ACCURACY,
        "project_goal": PROJECT_GOAL,
        "top1_vs_top2_explanation": TOP1_VS_TOP2_EXPLANATION,
        "analytical_conclusions": ANALYTICAL_CONCLUSIONS,
        "map_and_tableau_guide": MAP_AND_TABLEAU_GUIDE,
    }
