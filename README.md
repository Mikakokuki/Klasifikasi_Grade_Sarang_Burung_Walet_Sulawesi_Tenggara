# Klasifikasi Grade Sarang Burung Walet Sulawesi Tenggara

Klasifikasi Grade Sarang Burung Walet Sulawesi Tenggara Menggunakan Gaussian Process dan AdaBoost dengan Forward Chaining dan Certainty Factor.

**Demo online:** [Buka aplikasi di Streamlit](https://klasifikasigradesarangburungwaletsulawesitenggara.streamlit.app/)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://klasifikasigradesarangburungwaletsulawesitenggara.streamlit.app/)

Proyek UAS Kecerdasan Buatan (EEA63032). Sistem terdiri dari lima komponen yang bekerja bersama:

| Komponen | Berkas |
|---|---|
| 1. Analisis masalah | bagian pendahuluan paper |
| 2. Model ML (Gaussian Process vs AdaBoost, validasi silang, confusion matrix, presisi/recall/F1) | `train.py` |
| 3. AI klasik (Forward Chaining + Certainty Factor, 10 aturan) | `rules.py` |
| 4. Etika dan keberlanjutan | bagian etika paper |
| 5. Aplikasi | `app.py` (Streamlit) |

## Cara menjalankan

Cara tercepat: buka [demo online](https://klasifikasigradesarangburungwaletsulawesitenggara.streamlit.app/). Jika aplikasi sedang "tidur", klik tombol untuk membangunkannya dan tunggu beberapa saat.

Untuk menjalankan di komputer sendiri:

```bash
pip install -r requirements.txt
python train.py          # melatih model, menulis semua angka ke results/ dan model ke models/
streamlit run app.py     # membuka aplikasi
```

## Alur sistem

```
input sarang -> model ML (prediksi grade + probabilitas)
                    |  grade dan probabilitas menjadi FAKTA (CF = probabilitas)
                    v
input kondisi -> Forward Chaining + CF -> rekomendasi penanganan + nilai CF
```

Karena CF fakta `grade` diambil dari probabilitas model, ketidakyakinan model ikut menurunkan CF rekomendasi.

## Data

| Berkas | Baris | Keterangan |
|---|---|---|
| `data/data_latih_train.csv` | 300 | 100 per grade. Dipakai untuk validasi silang dan penyetelan parameter. |
| `data/data_uji_test_asli_sultra.csv` | 30 | Data asli Sultra. Hanya dipakai untuk evaluasi akhir. |

Kolom: `bentuk` (kode 1–3), `berat_gram`, `warna` (kode 1–3), `kebersihan_persen`, `kadar_air_persen`, `grade` (A/B/C).

ISI SEBELUM DIKUMPULKAN: sumber dan lisensi data latih, cara pengambilan data uji, siapa yang menentukan label grade, arti kode `bentuk` dan `warna`, serta pernyataan bahwa data tidak memuat data pribadi (UU No. 27 Tahun 2022).

## Hasil (dari `results/`)

Semua angka di paper dan poster harus dikutip dari berkas di folder `results/`:

- `metrics.csv`: akurasi, presisi, recall, F1 macro (validasi silang dan uji asli Sultra)
- `per_kelas_uji.csv`: presisi/recall/F1 per kelas pada data uji
- `cm_*.png`: confusion matrix
- `pentingnya_fitur.csv`, `ablasi_warna.csv`: analisis ketergantungan model pada kolom `warna`
- `parameter_terbaik.json`

## Pernyataan penggunaan AI (lengkapi sebelum dikumpulkan)

- Alat: Claude (Anthropic)
- Bagian yang dibantu: kerangka skrip pelatihan, modul aturan, aplikasi Streamlit
- Cara memeriksa hasil: skrip dijalankan sendiri, angka dibandingkan dengan keluaran `results/`, aturan dan nilai CF disusun ulang dari wawancara pakar. TULIS DI SINI apa yang benar-benar Anda periksa dan ubah.
