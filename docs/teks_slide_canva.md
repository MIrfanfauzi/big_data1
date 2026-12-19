# Teks Slide Presentasi — Kelompok 12

Teks siap tempel ke Canva. Setiap slide berisi **Judul**, **Isi**, dan **Visual** (gambar yang dipakai).
Semua angka sudah dicocokkan dengan laporan akhir (Bab 1–5). Gambar ada di
`12_Final_Report/02_Final_Report/LaTeX_Source/gambar/`.

Catatan umum untuk Canva:
- Hapus tulisan "Arowwai Industries" dan ikon ☰ (sisa template).
- Satu slide = satu pesan. Kalau teks tidak muat, potong — jangan kecilkan huruf di bawah ±20 pt.

---

## Slide 1 — Judul

**Judul:**
KLASIFIKASI KATEGORI LOWONGAN PEKERJAAN BERDASARKAN INFORMASI TEKS MENGGUNAKAN TF-IDF DAN PERBANDINGAN LOGISTIC REGRESSION DAN NAIVE BAYES

**Isi:**
Kelompok 12
Muhammad Irfan Fauzi (20230140136)
Muhammad Ridho Rizqulloh (20230140131)

---

## Slide 2 — 1. Apa Masalah yang Diangkat?

**Judul:** 1. APA MASALAH YANG DIANGKAT?

**Isi (kalimat besar di tengah):**
> Kategori bidang pekerjaan pada lowongan kerja online **tidak bisa diandalkan**: lowongan dengan fungsi yang sama bisa tercatat di kategori yang berbeda.

**Isi (bukti dari data kami — 78.604 lowongan dari Glints, JobStreet, Karirhub):**
- **12.637 label (16,1%)** ternyata keliru dan harus diperbaiki.
- **1.091 kelompok iklan kembar** (isi sama) diberi label yang **saling bertentangan**.
- **IT & Engineering** tercatat **13.140** lowongan — seharusnya hanya **6.705**.

**Isi (contoh, kotak kecil di bawah):**
Satu fungsi pekerjaan, banyak nama:
Social Media Officer · Digital Marketing Specialist · Admin Sosial Media
→ seharusnya satu kategori yang sama: **Marketing**.

---

## Slide 3 — 2. Apa Penyebab Masalah Tersebut?

**Judul:** 2. APA PENYEBAB MASALAH TERSEBUT?

**Isi (4 kotak bernomor, tetap pakai desainmu):**

**01 Tiap portal punya cara mengelompokkan sendiri**
Glints, JobStreet, dan Karirhub memakai daftar kategori yang berbeda, sehingga saat digabung tidak ada satu standar.

**02 Judul ditulis bebas, dalam dua bahasa**
Perusahaan menamai jabatan sesukanya, mencampur bahasa Indonesia dan Inggris.

**03 Satu lowongan merangkap beberapa peran**
4.283 lowongan menggabungkan dua peran (mis. "SPG / SPB"); teknisi bisa masuk IT maupun Manufacturing, sales dan marketing sering digabung.

**04 Jumlahnya terlalu banyak untuk dicek manual**
Puluhan ribu iklan baru dari banyak portal — memeriksa dan memberi label satu per satu tidak realistis, dan aturan kata kunci sederhana mudah keliru.

---

## Slide 4 — 3. Apa Dampak Jika Tidak Diselesaikan?

**Judul:** 3. APA DAMPAK JIKA MASALAH TIDAK DISELESAIKAN?

**Isi (3 kolom, tetap pakai desainmu):**

**Pencari kerja**
Lowongan yang relevan berpotensi tidak muncul saat mereka memfilter berdasarkan kategori.

**Perusahaan / rekruter**
Iklan berpotensi tidak sampai ke pelamar yang tepat karena tercatat di kategori yang salah.

**Analisis pasar kerja**
Hitungan lowongan per bidang dan per provinsi menjadi bias — misalnya kebutuhan tenaga IT terlihat **hampir 2× lipat** dari sebenarnya, karena tercampur juru masak, tenaga penjualan, dan operator pabrik.

**Catatan kaki kecil:**
Dampak pada pencari kerja dan rekruter adalah implikasi; dampak pada analisis pasar kerja terukur dari data.

---

## Slide 5 — 4. Solusi: Gambaran Besar

**Judul:** 4. APA SOLUSI UNTUK MENYELESAIKAN MASALAH TERSEBUT?

**Isi (kalimat pembuka):**
Membangun **klasifikasi otomatis** yang memberi kategori secara konsisten berdasarkan isi teks lowongan — bukan bergantung pada label bawaan tiap portal.

**Isi (4 langkah horizontal, ringkas):**
1. **Gabung & bersihkan data** — 3 portal → 78.604 baris, 13 kategori, label diperbaiki.
2. **Olah & latih model** — PySpark MLlib (pembanding) dan Multi-Field TF-IDF (model utama).
3. **Simpan artefak** — hasil evaluasi disimpan di HDFS.
4. **Sajikan** — dashboard Streamlit daring + peta provinsi.

**Visual:** `arsitektur_sistem.png`

⚠️ **Wajib perbaiki di diagram sebelum dipakai:**
- "lowongan Glints 78.604 baris" → **"lowongan 3 portal, 78.604 baris"**
- "baseline: 74,35%" → **"baseline E1: 77,59%"** (angka 74,35% tidak ada di laporan)

---

## Slide 6 — Solusi Kunci 1: Data Bersih & Pembagian yang Adil

**Judul:** SOLUSI 1 — DATA BERSIH & PENGUJIAN YANG JUJUR

**Isi:**
- **Perbaikan label:** 12.637 label (16,1%) diperbaiki dengan aturan berbasis domain.
- **Pembersihan teks:** huruf kecil, hapus URL/HTML, pertahankan istilah seperti C++ dan C#, buang kata henti.
- **Pembagian per kelompok judul:** judul yang sama selalu berada di satu bagian saja.
  Latih 49.534 · Validasi 12.188 · Uji 16.882

**Kenapa penting (kotak sorotan):**
Pada percobaan awal (E1), **37,33% data uji** punya judul yang sama persis dengan data latih — model seperti "sudah melihat kunci jawaban", sehingga skornya terlalu optimistis. Pembagian per kelompok judul menutup celah ini.

**Visual (opsional, kecil):** `s1_alur_integrasi_dataset.png`

---

## Slide 7 — Solusi Kunci 2: Multi-Field TF-IDF

**Judul:** SOLUSI 2 — MULTI-FIELD TF-IDF

**Isi (tantangan teknis, kotak di atas):**
Kenapa teks lowongan sulit diklasifikasikan?
- **Deskripsi penuh teks umum (boilerplate):** profil perusahaan, tunjangan, dan ajakan melamar muncul di semua kategori.
- **Judul pendek, deskripsi panjang:** judul rata-rata 3 kata, deskripsi 75 kata. Jika digabung, kata jabatan "kalah suara".

**Isi (jawaban kami):**
Alih-alih menggabung semua teks jadi satu, setiap kolom diolah terpisah dan diberi bobot sesuai seberapa informatifnya.

**Isi (tabel/bar bobot):**

| Blok fitur | Bobot |
|---|---:|
| Judul (kata) | 1,8 |
| Judul (potongan huruf 3–5 karakter, untuk variasi ejaan) | 1,2 |
| Keahlian + tanggung jawab | 1,1 |
| Deskripsi | 0,55 |
| Metadata (tipe kerja, pengalaman, pendidikan, dll.) | 0,25 |

**Kalimat penutup:**
Judul diberi bobot tertinggi, deskripsi terendah → deskripsi panjang tidak lagi menenggelamkan kata jabatan.
Model yang dibandingkan: **Logistic Regression**, **Complement Naive Bayes**, **Multinomial Naive Bayes**.

---

## Slide 8 — 5. Hasil: Performa Model

**Judul:** 5. HASIL YANG DICAPAI — PERFORMA MODEL

**Isi (tabel):**

| Tahap / Model | Akurasi | Top-2 | Weighted F1 |
|---|---:|---:|---:|
| E2 — PySpark, judul + LR | 76,75% | – | 76,98% |
| **E3 — Logistic Regression (Multi-Field)** | **81,53%** | **91,41%** | **80,89%** |
| E3 — Complement Naive Bayes | 78,51% | 89,25% | 77,30% |
| E3 — Multinomial Naive Bayes | 77,43% | 89,44% | 76,90% |

**Poin di bawah tabel:**
- Multi-Field TF-IDF menaikkan akurasi **+4,78 poin** (76,75% → 81,53%) pada data uji yang sama (16.882 lowongan).
- **Top-2 91,41%:** jika tebakan pertama meleset, kategori yang benar hampir selalu ada di urutan kedua.
- **Trade-off:** Logistic Regression paling akurat (latih ±158 detik); Naive Bayes sedikit lebih rendah tapi latih < 1 detik.

**Visual (opsional):** `s2_progres_eksperimen.png`

---

## Slide 9 — Hasil: Per Kategori & Kesalahan

**Judul:** HASIL PER KATEGORI — MANA YANG MUDAH, MANA YANG SULIT

**Isi (dua kolom):**

**Paling akurat (F1)**
- Education — 94,4%
- Hospitality & F&B — 91,1%
- Healthcare — 90,3%
- Finance & Accounting — 90,2%

→ Kosakatanya khas (guru, perawat, akuntan, barista).

**Paling sulit**
- Other — 18,0%
- Customer Service — 59,5%
- IT & Engineering — 67,0%

**Pasangan yang paling sering tertukar:**
- IT & Engineering ↔ Manufacturing — 302 kasus
- Marketing ↔ Sales & Business — 213 kasus
- Manufacturing ↔ Operations & Logistics — 198 kasus

**Kotak sorotan:**
Kelas *Other* lemah bukan murni salah model: 56% isinya berasal dari kategori asli "Services Industry" (waiter, barista, office boy) yang di data lain diberi label Hospitality & F&B. Model mengikuti pola mayoritas — labelnya yang tidak konsisten.

**Visual:** `s3_f1_per_kelas.png` atau `s3_confusion_matrix.png`

---

## Slide 10 — Hasil: Dashboard & Peta Pasar Kerja

**Judul:** HASIL — DASHBOARD ANALITIK DARING

**Isi:**
Dashboard Streamlit dengan 5 tab: Ringkasan · Peta Indonesia · Confusion Matrix · Pasar & Gaji · Audit Data

**Temuan peta:**
- Lowongan tersebar di 37 provinsi, tetapi terpusat di Jawa–Bali.
- Jakarta 29,2% · Jawa Barat 13,9% · Jawa Timur 10,7% · Banten 9,7% · Bali 9,2%
- Lima provinsi ini = lebih dari 72% seluruh lowongan.

**Link:** bigdata1-fc2cxkyhsbasxy2cwlvij2.streamlit.app (bisa dijadikan QR code di Canva)

**Visual:** `s4_dashboard_peta.png` (+ `s4_dashboard_ringkasan.png` bila muat)

---

## Slide 11 — Kesimpulan & Keterbatasan

**Judul:** KESIMPULAN

**Isi (kiri — kesimpulan):**
1. Kategori lowongan dari 3 portal memang tidak konsisten (16,1% label keliru); data berhasil digabung, dibersihkan, dan dibagi tanpa kebocoran.
2. Klasifikasi otomatis dapat memberi kategori yang konsisten: dengan memisahkan judul dari deskripsi (Multi-Field TF-IDF), akurasi mencapai **81,53%** (Top-2 **91,41%**).
3. Logistic Regression terbaik; Naive Bayes jauh lebih cepat dengan akurasi sedikit di bawahnya.
4. Hasil tersaji di dashboard daring beserta peta sebaran lowongan per provinsi.

**Isi (kanan — keterbatasan & saran):**
- Label belum divalidasi manusia → validasi manual & pecah kelas *Other*.
- Model utama dipilih tanpa set validasi terpisah → angka bisa sedikit optimistis.
- Spark & HDFS masih di satu mesin → uji di klaster multi-node.
- Coba model berbahasa Indonesia seperti IndoBERT untuk kategori yang sering tertukar.

---

## Slide 12 — Penutup

**Judul:** TERIMA KASIH

**Isi:**
Demo dashboard: bigdata1-fc2cxkyhsbasxy2cwlvij2.streamlit.app
Kode: github.com/Ridhorizqullah/big_data

---

## Slide Cadangan (taruh setelah slide 12, buka hanya jika ditanya)

- **Cadangan A — Alur penggabungan & pembersihan:** `s1_alur_integrasi_dataset.png`
- **Cadangan B — Alur preprocessing PySpark:** `s1_alur_preprocessing.png`
- **Cadangan C — Enam pipeline PySpark (E1/E2):** `s2_f1_enam_pipeline.png`

---

## Siap Ditanya Penguji (bukan untuk slide)

| Kemungkinan pertanyaan | Jawaban singkat |
|---|---|
| "Dashboard bilang naik +11,21% dari 70,32%, laporan bilang +4,78?" | Angka 70,32% adalah konstanta lama di kode dashboard, bukan baseline laporan. Pembanding yang sah adalah E2 (76,75%) karena data ujinya sama. |
| "Kenapa E1 (77,59%) lebih tinggi dari E2 (76,75%)?" | Data uji E1 lebih mudah: 37,33% judulnya sudah muncul di data latih. E2 tidak punya kebocoran itu. |
| "Katanya PySpark, kok model utama scikit-learn?" | PySpark dipakai untuk E1–E2 (pipeline & pembanding). Multi-Field dibangun dengan scikit-learn; memindahkannya ke PySpark ada di saran pengembangan. |
| "Datanya dari mana? Dua atau tiga sumber?" | Tiga portal: Glints, JobStreet, Karirhub. |
| "Kenapa ada Top-2?" | Banyak lowongan merangkap dua fungsi; Top-2 cocok untuk fitur rekomendasi kategori. |
