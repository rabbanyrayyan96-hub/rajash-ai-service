# RAJASH AI Service

Layanan AI (FastAPI) untuk **Depot Air Minum Isi Ulang RAJASH (Banda Aceh)**, bagian dari Capstone Project Asah 2026 (Tim **A26-CS148**, jalur Next-Gen AI Engineer). Layanan ini dipanggil oleh backend Laravel (+ MySQL) via REST API JSON.

## 1. Rumusan Masalah
1. Pemilik depot belum punya perkiraan volume penjualan harian, sehingga perencanaan stok air, tenaga kerja, dan operasional bersifat tebakan.
2. Pencatatan pemasukan, pengeluaran, dan piutang (`Belum Bayar`) masih manual, sehingga sulit mendapat gambaran arus kas dan prioritas tindakan.

**Solusi:** (a) model *machine learning time-series* untuk memprediksi **total galon** dan **jumlah transaksi** harian, dan (b) modul *Generative AI* (Google Gemini) yang menyusun ringkasan kondisi, analisis arus kas, peringatan piutang, dan rekomendasi aksi dalam Bahasa Indonesia.

## 2. Atribusi Dataset
- File: `Data_Gabungan_Rajash.xlsx` (sheet `Pemasukan`, `Pengeluaran`, `Kamus_Data`).
- Sumber: pencatatan transaksi Depot Air Minum Isi Ulang RAJASH (mitra UMKM Capstone Asah 2026), digabung dengan data **sintetis** untuk melengkapi periode yang tidak tercatat. Kolom `Sumber_Data` menandai tiap baris sebagai `Real` atau `Sintetis`.
- Data bersifat internal mitra dan tidak disertakan dalam repositori ini.

## 3. Preprocessing
Data: **2026-04-23 s/d 2026-10-23** (184 hari). Train: 2026-04-30 s/d 2026-09-17 (141 hari); Test: 2026-09-18 s/d 2026-10-23 (36 hari, sumber: {'Real': 36}).

1. Normalisasi nama kolom, parsing tanggal, dan penggunaan `Nama_Bersih` untuk nama pelanggan.
2. **Baris placeholder** (`RO_Jumlah = 0` dan `BS_Jumlah = 0`) tidak dihitung sebagai transaksi.
3. `Kupon` (gratis, Total = Rp0) tetap dihitung sebagai volume galon dan transaksi, karena barang fisik tetap keluar.
4. Pengeluaran **non-operasional** (pinjaman, angsuran rumah, sumbangan; `Flag_Non_Operasional`) dikeluarkan dari analisis biaya operasional. Placeholder `Tidak Ada` bernilai Rp0.
5. Agregasi harian: `jumlah_transaksi`, `total_galon` (RO + BS), `pendapatan`, `piutang_baru`, `pengeluaran`. Tanggal kosong diisi 0 agar deret waktu kontinyu.
6. Fitur: `lag_1, lag_2, lag_3, lag_7, rolling_mean_3, rolling_mean_7, day_of_week, is_weekend`. Rolling mean memakai `shift(1)` agar bebas *data leakage*.
7. **Chronological split** 80% awal untuk train dan 20% akhir untuk test, tanpa shuffle. Model terbaik di-*refit* pada seluruh data untuk produksi.

## 4. Perbandingan Model
Metrik dihitung pada data test. MAPE hanya pada hari dengan nilai aktual > 0, SMAPE disertakan sebagai pembanding yang aman terhadap hari 0. Model terbaik dipilih berdasarkan **MAE** terendah (RMSE sebagai pemutus seri). Baris *Baseline* hanya pembanding dan tidak ikut seleksi.

### Target: `total_galon`

| Model | MAE | RMSE | MAPE_% | SMAPE_% | Tipe |
|---|---|---|---|---|---|
| Ridge | 11.193 | 13.459 | 17.143 | 16.585 | ML |
| Baseline Mean Train | 11.217 | 13.471 | 17.496 | 16.670 | Baseline |
| RandomForest | 12.224 | 14.588 | 18.993 | 17.993 | ML |
| XGBoost | 13.007 | 15.990 | 20.506 | 19.064 | ML |
| Baseline Naive (lag_7) | 14.014 | 16.976 | 21.084 | 20.576 | Baseline |
| LightGBM | 14.531 | 17.867 | 22.761 | 21.131 | ML |

**Model terbaik (produksi): Ridge**

### Target: `jumlah_transaksi`

| Model | MAE | RMSE | MAPE_% | SMAPE_% | Tipe |
|---|---|---|---|---|---|
| Ridge | 3.504 | 4.225 | 21.146 | 18.747 | ML |
| Baseline Mean Train | 3.541 | 4.140 | 21.239 | 18.956 | Baseline |
| RandomForest | 3.700 | 4.614 | 23.021 | 19.489 | ML |
| XGBoost | 3.976 | 4.994 | 24.561 | 20.628 | ML |
| LightGBM | 3.990 | 4.944 | 24.652 | 20.818 | ML |
| Baseline Naive (lag_7) | 4.167 | 4.922 | 23.409 | 22.151 | Baseline |

**Model terbaik (produksi): Ridge**

### Interpretasi Hasil
- `total_galon`: MAE model terbaik **11.19** vs baseline rata-rata **11.22** (lebih baik 0.2%).
- `jumlah_transaksi`: MAE model terbaik **3.50** vs baseline rata-rata **3.54** (lebih baik 1.1%).

Autokorelasi volume harian pada data ini sangat rendah (mendekati 0), sehingga model berbasis lag hanya sedikit lebih baik dari (atau setara dengan) tebakan rata-rata historis. Model ini sebaiknya dipakai sebagai estimasi tingkat permintaan harian, bukan peramal lonjakan. Akurasi diharapkan membaik seiring bertambahnya data `Real`.

## 5. Menjalankan Layanan
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="isi_api_key_anda"      # jangan di-commit ke GitHub
uvicorn main:app --host 0.0.0.0 --port 8000
```
Dokumentasi interaktif: `http://localhost:8000/docs`

Variabel opsional: `GEMINI_MODEL` (default `gemini-3.8-flash`) dan `MODEL_ARTIFACTS_PATH` (default `model_artifacts.joblib`).

## 6. Dokumentasi API

### `GET /health`
```json
{"status": "ok", "model_loaded": true, "nama_model": {"total_galon": "Ridge", "jumlah_transaksi": "Ridge"}, "genai_configured": true, "version": "1.0.0"}
```

### `POST /predict`
Kirim riwayat **minimal 7 hari terakhir** dan dapatkan prediksi 1-7 hari ke depan. Tanggal yang bolong di dalam rentang dianggap 0 transaksi. `jumlah_transaksi` = jumlah order yang benar-benar ada (RO + BS > 0).

Request:
```json
{
  "riwayat": [
    {"tanggal": "2026-10-17", "jumlah_transaksi": 28, "total_galon": 85.0},
    {"tanggal": "2026-10-18", "jumlah_transaksi": 22, "total_galon": 73.0},
    {"tanggal": "2026-10-19", "jumlah_transaksi": 12, "total_galon": 51.0},
    {"tanggal": "2026-10-20", "jumlah_transaksi": 23, "total_galon": 92.0},
    {"tanggal": "2026-10-21", "jumlah_transaksi": 16, "total_galon": 52.0},
    {"tanggal": "2026-10-22", "jumlah_transaksi": 14, "total_galon": 63.5},
    {"tanggal": "2026-10-23", "jumlah_transaksi": 21, "total_galon": 79.0}
  ],
  "horizon": 3
}
```
Response:
```json
{
  "status": "success",
  "nama_model": {"total_galon": "Ridge", "jumlah_transaksi": "Ridge"},
  "tanggal_terakhir_riwayat": "2026-10-23",
  "horizon": 3,
  "prediksi": [
    {"tanggal": "2026-10-24", "hari": "Sabtu", "total_galon": 71.8, "jumlah_transaksi": 20.9},
    {"tanggal": "2026-10-25", "hari": "Minggu", "total_galon": 70.1, "jumlah_transaksi": 19.7},
    {"tanggal": "2026-10-26", "hari": "Senin", "total_galon": 63.0, "jumlah_transaksi": 18.3}
  ]
}
```

### `POST /generate-insight`
Request:
```json
{
  "nama_depot": "Depot Air Minum Isi Ulang RAJASH",
  "rekap_pemasukan": {
    "periode": "2026-10-17 s/d 2026-10-23",
    "total_pemasukan": 2238000,
    "total_belum_dibayar_periode": 0,
    "total_galon": 495.5,
    "jumlah_transaksi": 136
  },
  "pengeluaran": [
    {"jenis": "Gaji Karyawan", "jumlah": 410000},
    {"jenis": "Bayar PDAM", "jumlah": 190000}
  ],
  "piutang": [
    {"nama_pelanggan": "Pelanggan A", "jumlah": 134000, "tanggal": "2026-09-02"}
  ],
  "prediksi": [
    {"tanggal": "2026-10-24", "hari": "Sabtu", "total_galon": 71.8, "jumlah_transaksi": 20.9}
  ]
}
```
Response:
```json
{
  "status": "success",
  "insight": {
    "ringkasan_kondisi": "...",
    "analisis_arus_kas": "...",
    "peringatan_piutang": "...",
    "rekomendasi_aksi": ["...", "...", "..."]
  }
}
```
Catatan: `total_pemasukan` adalah omzet (termasuk yang belum dibayar). Kas masuk nyata dihitung sebagai `total_pemasukan - total_belum_dibayar_periode`. Kirim hanya pengeluaran **operasional** pada field `pengeluaran`.

### Kode Error
| Kode | Arti |
|---|---|
| 422 | Validasi input gagal (mis. riwayat < 7 hari, nilai negatif) |
| 500 | Kesalahan saat prediksi |
| 502 | Gemini API gagal / respons tidak valid |
| 503 | Model belum dimuat atau `GEMINI_API_KEY` belum diset |

## 7. Catatan Integrasi Laravel
```php
$res = Http::timeout(30)->post(config('services.ai.url').'/predict', [
    'riwayat' => $riwayat7Hari,   // 7 hari: tanggal, jumlah_transaksi, total_galon
    'horizon' => 3,
]);
$prediksi = $res->json('prediksi');
```
- Beri *timeout* 30-60 detik untuk `/generate-insight` karena memanggil LLM.
- `/generate-insight` menerima array `prediksi` dari `/predict` apa adanya.
- Saat memakai ngrok, tambahkan header `ngrok-skip-browser-warning: true`.

## 8. Keterbatasan
- Dataset hanya mencakup ~6 bulan dan sebagian besar bersifat sintetis. Evaluasi test memakai periode data `Real` di akhir rentang.
- Prediksi adalah perkiraan statistik, bukan jaminan. Hari libur, cuaca, dan promosi belum dimodelkan.
- Insight Gemini adalah saran, bukan keputusan final.
