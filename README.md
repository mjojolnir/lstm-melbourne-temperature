# lstm-melbourne-temperature

# Prediksi Suhu Minimum Harian di Melbourne Menggunakan LSTM

**Nama:** Jonathan Raffael  
**NIM:** 2802455275  
**Kelas:** LC01 – Deep Learning  

---

## 1. Introduction

Data deret waktu (*time-series*) memiliki karakteristik ketergantungan urutan antar-observasi (*temporal dependency*), di mana nilai pada waktu saat ini dipengaruhi oleh pola dan tren di waktu sebelumnya. Model *Feedforward Neural Network* (FNN) konvensional kurang efektif menangani data semacam ini karena tidak memiliki mekanisme memori konteks.

**Long Short-Term Memory (LSTM)** adalah varian arsitektur *Recurrent Neural Network* (RNN) yang dirancang khusus dengan mekanisme gerbang (*forget, input, dan output gate*) serta *cell state*. Struktur ini mengatasi masalah *vanishing gradient* pada RNN standar, sehingga model mampu mempelajari pola jangka pendek maupun musiman jangka panjang (*long-term dependencies*) secara stabil. Proyek ini mendemonstrasikan implementasi model LSTM untuk memprediksi suhu minimum harian menggunakan Google Colab.

---

## 2. Case Description

Prediksi suhu udara minimum harian (*daily minimum temperature forecasting*) berperan penting dalam berbagai sektor, seperti perencanaan kebutuhan energi, penjadwalan pertanian, hingga mitigasi perubahan cuaca lokal.

* **Permasalahan:** Memprediksi suhu minimum pada hari ke-31 berdasarkan riwayat suhu harian selama 30 hari terakhir.
* **Pendekatan Model:** *Many-to-One LSTM Regression* dengan metode *sliding window* berukuran 30 hari (`WINDOW_SIZE = 30`).
* **Tujuan:** Membangun model sekuensial yang mampu menangkap pola siklus musiman tahunan secara akurat dan tergeneralisasi pada data uji yang belum pernah dilihat sebelumnya.

---

## 3. Data Description

Dataset yang digunakan adalah **Daily Minimum Temperatures in Melbourne, Australia (1981–1990)** yang bersumber dari *Australian Bureau of Meteorology*.

* **Jumlah Observasi:** 3.650 baris data harian (rentang 10 tahun) tanpa *missing values*.
* **Fitur:**
  * `Date`: Tanggal pencatatan harian (`1981-01-01` hingga `1990-12-31`).
  * `Temp`: Suhu minimum harian dalam satuan derajat Celcius (°C).
* **Karakteristik Data:** Data menunjukkan pola musiman (*seasonality*) tahunan yang sangat konsisten—suhu mencapai puncak tertinggi di awal/akhir tahun (musim panas Australia) dan turun ke titik terendah di pertengahan tahun (musim dingin Australia).

![Daily Minimum Temperatures in Melbourne](eda_temperature.png)

### Tahapan Preprocessing
1. **Chronological Split:** Data dibagi secara berurutan sebesar **80% data latih** (1981–1988) dan **20% data uji** (1989–1990) tanpa diacak untuk menjaga urutan waktu dan mencegah *data leakage*.
2. **Normalisasi:** Nilai suhu diskalakan ke rentang $[0, 1]$ menggunakan `MinMaxScaler` yang di-*fit* hanya pada data latih.
3. **Windowing:** Data diubah menjadi pasangan sekuens 3D `(samples, 30, 1)` sebagai input LSTM dan nilai hari ke-31 sebagai target output.

---

## 4. Performance Analysis

### A. Dinamika Pelatihan (Training vs. Validation Loss)

Model dilatih menggunakan *optimizer* **Adam**, fungsi kerugian **Mean Squared Error (MSE)**, *validation split* 10%, serta *callback* **EarlyStopping** (`patience=5`, `restore_best_weights=True`).

![Kurva Loss Pelatihan Model LSTM](training_loss.png)

* **Konvergensi Stabil:** *Training loss* turun tajam dari `0.022` pada epoch awal hingga stabil di kisaran `0.0097` sebelum berhenti otomatis pada epoch ke-23.
* **Tidak Terjadi Overfitting:** Kurva *validation loss* (`~0.0094`) bergerak sejajar dan sedikit berada di bawah *training loss*. Hal ini normal dan positif karena lapisan `Dropout(0.2)` hanya aktif mengacak neuron saat fase *training* (membuat *training loss* sedikit lebih tinggi), sementara seluruh neuron aktif penuh saat evaluasi validasi.

### B. Evaluasi Metrik pada Data Uji (1989–1990)

Setelah hasil prediksi dikembalikan ke skala asli (°C) menggunakan `inverse_transform`, performa model pada data uji adalah sebagai berikut:

| Metrik Evaluasi | Nilai | Interpretasi |
| :--- | :---: | :--- |
| **MAE** (*Mean Absolute Error*) | **1.8204 °C** | Rata-rata selisih absolut prediksi meleset sekitar 1,82 °C dari suhu aktual. |
| **RMSE** (*Root Mean Squared Error*) | **2.3226 °C** | Penalti deviasi kuadratik sedikit lebih tinggi dari MAE karena adanya fluktuasi harian ekstrem. |
| **R² Score** | **0.6797** | Model mampu menjelaskan **67,97%** variasi suhu harian pada data uji. |

### C. Perbandingan Suhu Aktual vs. Prediksi LSTM

![Perbandingan Suhu Aktual vs Prediksi LSTM](actual_vs_predicted.png)

* **Kekuatan Model:** Garis prediksi LSTM (merah putus-putus) mengikuti ritme naik-turun musiman data aktual (biru) dengan sangat presisi sepanjang periode 1989–1990, baik saat fase musim panas maupun musim dingin.
* **Limitasi yang Teramati:** Model cenderung menghaluskan (*smoothing*) lonjakan suhu ekstrem yang terjadi secara tiba-tiba dalam satu hari. Ini adalah perilaku wajar dari optimasi *MSE loss* pada data univariat karena model hanya mengandalkan histori suhu tanpa fitur meteorologi tambahan (seperti kelembapan, tekanan udara, atau kecepatan angin).

---

## 5. Coding

### Arsitektur Model
* `Input(shape=(30, 1))`
* `LSTM(50, activation='tanh')`
* `Dropout(0.2)`
* `Dense(1)`

### Akses Kode Sumber
* **Google Colab Notebook:** [Klik di sini untuk membuka di Google Colab](https://colab.research.google.com/drive/1d0d24f7HwDVgT3A0BLByEfx_68NA9AkK?usp=sharing)
* **File Notebook Repositori:** [`LSTM_Melbourne_Temperature.ipynb`](LSTM_DL_9_GSLC_2_Jonathan_Raffael.ipynb)
