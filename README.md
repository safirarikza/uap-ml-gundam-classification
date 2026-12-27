# Gundam Model Kit Classification (MobileNetV2 vs. ResNet50)

**Nama:** Safira Nur Fatma Rikza  
**NIM:** 202010370311479  
**Program Studi:** Informatika — Universitas Muhammadiyah Malang  

## Live Demo Link
- **Streamlit Community Cloud:** [Buka Aplikasi Streamlit](https://uap-ml-gundam-classification-safirarikza.streamlit.app)
- **GitHub Releases (Model Weights `v1.0.0`):** [Unduh Bobot v1.0.0](https://github.com/safirarikza/uap-ml-gundam-classification/releases/tag/v1.0.0)

## Project Description
Aplikasi klasifikasi citra model kit Gundam berbasis Convolutional Neural Network (CNN) menggunakan **MobileNetV2** dan **ResNet50** dengan antarmuka web Streamlit serta visualisasi **Grad-CAM** untuk membandingkan akurasi, F1-macro, dan kecepatan inferensi antar-arsitektur. Dataset hasil augmentasi terdiri dari **4.190 gambar** pada 3 kelas: `gundam_federation`, `parts_other`, dan `zeon_zaku_mecha`.

## Model Description
- **MobileNetV2 (`mobilenetv2_gundam_best.keras`):** Arsitektur CNN ringan berbasis *inverted residuals* dan *depthwise separable convolutions*, diunduh otomatis dari GitHub Releases `v1.0.0` saat aplikasi berjalan.
- **ResNet50 (`resnet50_gundam_best.keras`):** Arsitektur CNN 50 lapis berbasis *residual skip connections*, diunduh otomatis dari GitHub Releases `v1.0.0` saat aplikasi berjalan.
- **Explainable AI (Grad-CAM):** Menghasilkan *heatmap* aktivasi lapisan konvolusi terakhir (`app/gradcam.py`) dengan *overlay* yang dapat diatur intensitasnya (`alpha`) pada antarmuka `app/app.py`.

## Results and Analysis

| Model | Test Accuracy | F1-Macro | Inference Latency |
| --- | --- | --- | --- |
| MobileNetV2 | 0.7865 | 0.7746 | 81.23 ms/img |
| ResNet50 | 0.8371 | 0.7953 | 115.1 ms/img |

- **Perbandingan Singkat:** **ResNet50** unggul pada akurasi uji (0.8371 vs. 0.7865) dan F1-macro (0.7953 vs. 0.7746), sedangkan **MobileNetV2** lebih cepat dalam inferensi (81.23 ms/img vs. 115.1 ms/img).
- **Aset Visualisasi Metrik (`assets/metrics/`):**
  - **Confusion Matrix MobileNetV2:**
    ![Confusion Matrix MobileNetV2](assets/metrics/cm_mobilenetv2.png)
  - **Confusion Matrix ResNet50:**
    ![Confusion Matrix ResNet50](assets/metrics/cm_resnet50.png)
  - **Grafik Perbandingan Model:**
    ![Grafik Perbandingan Model](assets/metrics/model_comparison_curves.png)
  - Ringkasan Metrik JSON: `app/models/metrics_summary.json`

## Dataset Sources & Image Count Summary
Karena belum tersedia dataset gambar klasifikasi Gundam tunggal yang memenuhi syarat minimum modul UAP (**Image Data**, minimal **3 kelas target**, minimal **3.000–5.000 gambar**, dan **rasio augmentasi maksimal 1:4**), dataset disusun dengan menggabungkan beberapa proyek publik di **Roboflow Universe**:

### 1. Dataset Awal (Terverifikasi)
- **Gundam Identifier (`gundam-adqeg/gundam-identifier-maw5g`):** https://universe.roboflow.com/gundam-adqeg/gundam-identifier-maw5g/dataset/1 — **470 gambar**
- **Mechas (`yolo-hpcny/mechas`):** https://universe.roboflow.com/yolo-hpcny/mechas — **69 gambar**
- **Subtotal Dataset Awal:** **539 gambar asli**

### 2. Dataset Tambahan di Roboflow Universe
- **gunpla (`hotd-2/gunpla`):** https://universe.roboflow.com/hotd-2/gunpla — **213 gambar**
- **gundam_or_zaku_detection (`patrickwashere/gundam_or_zaku_detection`):** https://universe.roboflow.com/patrickwashere/gundam_or_zaku_detection — **198 gambar**
- **Mecha3 (`mecha2/mecha3`):** https://universe.roboflow.com/mecha2/mecha3 — **353 gambar**
- **Mecha2 (`mecha2/mecha2`):** https://universe.roboflow.com/mecha2/mecha2 — **250 gambar**
- **Gundam01 (`gundam-rmqip/gundam01-eazzy`):** https://universe.roboflow.com/gundam-rmqip/gundam01-eazzy — **105 gambar**
- **Gundam Characters (`sean-lee-7e7qm/gundam-characters`):** https://universe.roboflow.com/sean-lee-7e7qm/gundam-characters — **183 gambar**
- **gundam detection (`dio-dwi-iswoyo-qyzku/gundam-detection`):** https://universe.roboflow.com/dio-dwi-iswoyo-qyzku/gundam-detection *(jumlah aktual dicatat saat kompilasi dataset)*
- **gundam (`gundam-x1ta4/gundam-njzu0`):** https://universe.roboflow.com/gundam-x1ta4/gundam-njzu0 *(jumlah aktual dicatat saat kompilasi dataset)*
- **Subtotal 6 Dataset Tambahan Terhitung:** **1.302 gambar asli** *(belum termasuk `gundam-detection` dan `gundam-njzu0`)*

### 3. Rekap Jumlah Gambar
- **Total Gambar Asli Gabungan:** 1.841+ gambar asli *(sebelum deduplikasi/kurasi akhir)*
- **Dataset Final Teraugmentasi:** **4.190 gambar** (3 kelas: `gundam_federation`, `parts_other`, `zeon_zaku_mecha`)
- **Proyeksi Batas Atas Augmentasi 1:4** (referensi kalkulasi awal): 9.205 gambar

## Installation Steps
1. Clone repositori ini dan masuk ke folder proyek:
```bash
git clone https://github.com/safirarikza/uap-ml-gundam-classification.git
cd uap-ml-gundam-classification
```
2. Pasang dependensi:
```bash
pip install -r requirements.txt
```
3. Jalankan aplikasi Streamlit secara lokal:
```bash
streamlit run app/app.py
```