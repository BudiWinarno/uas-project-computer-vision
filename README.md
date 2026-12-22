# Evaluasi Kinerja Metode PatchCore dengan Ekstraksi Fitur Berbasis CNN (ResNet18) untuk Deteksi Anomali pada Citra Cacat Permukaan Baja

## Deskripsi Proyek

Project ini merupakan tugas UAS Advance Computer Vision yang bertujuan mengevaluasi kinerja metode deteksi anomali (*anomaly detection*) pada citra cacat permukaan baja menggunakan ekstraksi fitur berbasis Convolutional Neural Network (CNN), yaitu ResNet18, dengan pendekatan PatchCore-inspired.

Penelitian menggunakan dataset **NEU-DET** yang terdiri dari enam kategori cacat permukaan baja. Eksperimen dilakukan untuk mengukur kemampuan model dalam membedakan pola visual berdasarkan fitur yang diekstraksi dari citra.

Selain mengukur performa deteksi, penelitian ini juga mengevaluasi efisiensi komputasi, meliputi waktu inferensi, throughput, dan penggunaan memori.

## Tujuan Penelitian

1. Membangun baseline anomaly detection menggunakan ekstraksi fitur CNN ResNet18.
2. Mengevaluasi kemampuan metode PatchCore-inspired dalam membedakan kategori cacat permukaan baja.
3. Mengukur performa model menggunakan ROC-AUC, Accuracy, Precision, Recall, F1-score, dan Confusion Matrix.
4. Mengevaluasi efisiensi komputasi berdasarkan waktu inferensi, FPS, dan penggunaan RAM.

## Dataset

Dataset yang digunakan adalah **NEU-DET (Northeastern University Surface Defect Database)**.

Dataset terdiri dari 1.800 citra dengan enam kategori cacat permukaan baja.

| Keterangan | Jumlah |
|---|---:|
| Total citra | 1.800 |
| Data training | 1.440 |
| Data validation | 360 |
| Jumlah kategori | 6 |
| Resolusi citra asli | 200 × 200 piksel |

### Kategori Cacat

1. Crazing
2. Inclusion
3. Patches
4. Pitted Surface
5. Rolled-in Scale
6. Scratches

Setiap kategori memiliki 240 citra training dan 60 citra validation.

## Metodologi

### 1. Ekstraksi Fitur Menggunakan ResNet18

ResNet18 digunakan sebagai ekstraktor fitur visual (*feature extractor*) dengan bobot pretrained ImageNet.

Konfigurasi:
- Ukuran input: 224 × 224 piksel.
- Model: ResNet18 pretrained ImageNet.
- Ekstraksi fitur: Layer 2.
- Bobot model dibekukan (*frozen weights*).
- Normalisasi menggunakan mean dan standar deviasi ImageNet.

### 2. Deteksi Anomali Menggunakan PatchCore-Inspired

Fitur hasil ekstraksi ResNet18 dibandingkan dengan fitur referensi yang disimpan dalam *memory bank*.

Tahapan proses:
1. Membaca dan melakukan preprocessing citra.
2. Mengekstraksi fitur menggunakan ResNet18.
3. Membentuk memory bank dari fitur citra referensi.
4. Melakukan pengurangan fitur menggunakan random sampling.
5. Menghitung jarak Euclidean menggunakan nearest neighbor.
6. Menghasilkan anomaly score.
7. Menghasilkan anomaly heatmap untuk visualisasi area yang menyimpang.

**Catatan:** Implementasi menggunakan pendekatan PatchCore-inspired, bukan implementasi lengkap PatchCore asli. Pengurangan memory bank dilakukan menggunakan random sampling, bukan greedy coreset selection.

### 3. Desain Eksperimen

Kategori `Inclusion` digunakan sebagai kelas referensi, bukan sebagai kelas baja normal.

| Data | Penggunaan |
|---|---|
| 192 citra training Inclusion | Memory bank |
| 48 citra training Inclusion | Kalibrasi threshold |
| 60 citra validation Inclusion | Data referensi |
| 300 citra validation dari lima kategori lainnya | Data anomali relatif |

Label evaluasi:
- `0` = Reference-like.
- `1` = Different-category anomaly.

Eksperimen ini mengukur perbedaan kategori cacat relatif terhadap Inclusion, bukan membedakan baja normal dengan baja cacat.

## Hasil Evaluasi Model

Evaluasi dilakukan terhadap 360 citra validation.

| Metrik | Hasil |
|---|---:|
| Accuracy | 91,39% |
| Precision | 98,91% |
| Recall | 90,67% |
| F1-score | 94,61% |
| ROC-AUC | 97,38% |

### Confusion Matrix

| Aktual / Prediksi | Reference | Anomaly |
|---|---:|---:|
| Reference | 57 | 3 |
| Anomaly | 28 | 272 |

Hasil menunjukkan bahwa model memiliki kemampuan pemisahan skor yang kuat pada skenario eksperimen ini. Namun, masih terdapat kesalahan prediksi berupa false positive dan false negative.

## Efisiensi Komputasi

Hasil benchmark berdasarkan eksekusi notebook:

| Parameter | Hasil |
|---|---:|
| Perangkat | CUDA GPU |
| Rata-rata waktu inferensi | 0,0079 detik/citra |
| Throughput | 126,68 FPS |
| Penggunaan RAM proses | 1.921,46 MB |
| Parameter ResNet18 | 683.072 |
| Ukuran memory bank | 0,49 MB |

Catatan: Penggunaan RAM merupakan penggunaan proses notebook secara keseluruhan, bukan hanya RAM yang digunakan model. Waktu inferensi diukur menggunakan CUDA GPU.

## Visualisasi Hasil

Notebook menghasilkan beberapa visualisasi untuk membantu analisis, antara lain:

- Contoh citra dari enam kategori cacat.
- Distribusi bounding box berdasarkan kategori cacat.
- Citra asli (*original image*).
- Peta panas anomali (*anomaly heatmap*).
- Gabungan citra dan peta panas (*anomaly overlay*).
- Confusion matrix.
- ROC curve.
- Detection rate per kategori.

## Teknologi yang Digunakan

- Python
- PyTorch
- Torchvision
- ResNet18
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Scikit-learn
- Pillow
- Google Colab

## Struktur Proyek

```text
Computer-Vision-Anomaly-Detection/
│
├── Computer_Vision_Anomaly_Detection_Permukaan_Baja_RestNet.ipynb
├── Presentasi_Anomaly_Detection_Permukaan_Baja_RestNet.pptx
└── README.md
```

Dataset NEU-DET disiapkan secara terpisah dan tidak termasuk dalam struktur repository ini.

## Cara Menjalankan Project

Project dikembangkan menggunakan Google Colab.

1. Buka Google Colab.
2. Upload file notebook ke Google Colab.
3. Siapkan dataset NEU-DET.
4. Sesuaikan lokasi dataset pada konfigurasi notebook.
5. Pastikan struktur folder dataset sesuai dengan path yang digunakan.
6. Jalankan seluruh cell notebook secara berurutan.
7. Amati hasil evaluasi dan visualisasi yang dihasilkan.

Contoh konfigurasi lokasi dataset:

```python
DATASET_PATH = "/content/drive/MyDrive/NEU-DET"
```

## Keterbatasan dan Pengembangan Selanjutnya

Beberapa keterbatasan dalam eksperimen ini:

- Dataset NEU-DET tidak memiliki kategori permukaan baja normal.
- Inclusion hanya digunakan sebagai kelas referensi.
- Pengurangan memory bank masih menggunakan random sampling.
- Heatmap belum dievaluasi menggunakan ground-truth mask pada tingkat piksel.
- Benchmark komputasi bergantung pada perangkat yang digunakan.

Pengembangan selanjutnya dapat dilakukan melalui:
1. Perbandingan dengan metode PaDiM dan EfficientAD.
2. Penggunaan strategi memory bank reduction yang lebih representatif.
3. Evaluasi lokalisasi anomali menggunakan anotasi bounding box.
4. Pengujian performa pada CPU dan GPU.
5. Pengembangan eksperimen menggunakan dataset yang memiliki kategori permukaan normal.

## Penulis

**Budi Winarno**

NIM: 251012000022

Project UAS Advance Computer Vision

---

*Project ini dibuat untuk keperluan akademik dan pembelajaran dalam bidang Computer Vision, khususnya deteksi anomali pada citra cacat permukaan baja.*
