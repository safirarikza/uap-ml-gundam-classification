# uap-ml-gundam-classification
Klasifikasi Model Kit Gundam Menggunakan MobileNetV2 dan ResNet50 Berbasis Web dengan Grad-CAM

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
- **gundam detection (`dio-dwi-iswoyo-qyzku/gundam-detection`):** https://universe.roboflow.com/dio-dwi-iswoyo-qyzku/gundam-detection *(perlu dicek jumlah gambar aktual saat diunduh)*
- **gundam (`gundam-x1ta4/gundam-njzu0`):** https://universe.roboflow.com/gundam-x1ta4/gundam-njzu0 *(perlu dicek jumlah gambar aktual saat diunduh)*
- **Subtotal 6 Dataset Tambahan Terhitung:** **1.302 gambar asli** *(belum termasuk `gundam-detection` dan `gundam-njzu0`)*

### 3. Rekap Proyeksi Jumlah Gambar (Sebelum vs. Sesudah Augmentasi Maks. 1:4)
- **Total Gambar Asli Gabungan:** $539 + 1.302 =$ **1.841+ gambar asli** *(belum termasuk `gundam-detection` dan `gundam-njzu0`)*
- **Proyeksi Maksimal Augmentasi Rasio 1:4** (1 gambar asli $\rightarrow$ maksimal 4 gambar augmentasi, total maksimal 5x per gambar asli): $1.841 \times 5 =$ **9.205 gambar** *(memenuhi syarat minimum $\ge 3.000$ gambar; sesuaikan angkanya dengan hasil bersih setelah deduplikasi, pemetaan minimal 3 kelas, dan pembersihan file)*
