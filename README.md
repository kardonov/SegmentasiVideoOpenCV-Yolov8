# Segmentasi Video Instance — OpenCV + Streamlit

Aplikasi web untuk melakukan **segmentasi instance pada video**. Pengguna mengunggah video, setiap frame diproses dengan OpenCV (`cv2.dnn`) menggunakan model YOLOv8-seg berformat ONNX, lalu hasilnya berupa **video dengan mask transparan berwarna per kelas dan outline bercahaya (glow)** yang dapat diunduh.

## Fitur

- Unggah video (`mp4`, `avi`, `mov`, `mkv`, `webm`) dan pratinjau video asli.
- Inferensi memakai `cv2.dnn` — tidak memerlukan PyTorch saat aplikasi berjalan.
- Mask transparan, outline glow, dan warna berbeda untuk setiap kelas.
- Pengaturan lewat sidebar: confidence, IoU NMS, transparansi mask, kekuatan glow, ukuran input model, lebar maksimum video keluaran, pilihan kelas, dan label.
- Pratinjau frame langsung selama proses berjalan, dengan progress bar.
- Video hasil dikonversi ke H.264 (ffmpeg) agar bisa diputar di browser, lalu dapat diunduh lewat tombol **Unduh video hasil segmentasi**.

## Struktur Berkas

| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit: segmenter, render, dan antarmuka |
| `export_model.py` | Skrip sekali pakai untuk mengekspor YOLOv8-seg ke ONNX |
| `requirements.txt` | Daftar dependensi runtime |
| `yolov8n-seg.onnx` | Model hasil ekspor (dibuat pada langkah instalasi) |

## Instalasi

Disarankan memakai Python 3.9 atau lebih baru dan virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Menyiapkan model (sekali saja)

Ekspor memerlukan `ultralytics` dan `onnx`. Keduanya hanya dibutuhkan pada langkah ini, tidak untuk menjalankan aplikasi.

```bash
pip install ultralytics onnx
python export_model.py
```

Perintah di atas menghasilkan `yolov8n-seg.onnx` di folder kerja. Untuk akurasi lebih tinggi (dengan konsekuensi lebih lambat), ganti `yolov8n-seg.pt` di `export_model.py` dengan varian `s`, `m`, atau `l`, lalu sesuaikan **Path model ONNX** di sidebar aplikasi.

## Menjalankan

```bash
streamlit run app.py
```

Buka alamat yang ditampilkan di terminal (biasanya `http://localhost:8501`), lalu:

1. Pastikan **Path model ONNX** di sidebar menunjuk ke berkas model Anda.
2. Unggah video.
3. Atur parameter bila perlu.
4. Klik **Mulai segmentasi**.
5. Setelah selesai, putar hasilnya dan klik tombol unduh.

## Parameter di Sidebar

| Parameter | Keterangan |
|---|---|
| Path model ONNX | Lokasi berkas model |
| Ukuran input model | 320 / 480 / 640. Lebih kecil = lebih cepat, akurasi dapat turun |
| Confidence | Ambang skor deteksi. Naikkan untuk mengurangi deteksi keliru |
| IoU NMS | Ambang penggabungan kotak yang saling tumpang tindih |
| Transparansi mask | Seberapa pekat warna isi mask |
| Kekuatan glow | Intensitas cahaya di sekitar outline |
| Lebar maks. video keluaran | Video diperkecil bila lebih lebar dari nilai ini |
| Kelas yang disegmentasi | Pilihan dari 80 kelas COCO |
| Tampilkan label | Menampilkan nama kelas dan skor |

## Warna Kelas

| Kelas | Warna |
|---|---|
| person | Cyan |
| car | Ungu |
| motorcycle | Merah muda |
| bus, truck | Kuning |
| bicycle | Hijau |
| Kelas lain | Oranye |

Kelas yang dipilih secara bawaan: person, bicycle, car, motorcycle, bus, truck.

## Cara Kerja

1. **Letterbox** — frame diubah ke ukuran persegi sesuai input model dengan padding abu-abu.
2. **Inferensi** — `cv2.dnn.blobFromImage` lalu `net.forward()` menghasilkan prediksi (kotak, skor kelas, koefisien mask) dan prototype mask.
3. **Pasca-proses** — kandidat disaring dengan confidence, dibersihkan dengan `cv2.dnn.NMSBoxes` (per kelas), lalu mask dibentuk dari koefisien × prototype dengan sigmoid.
4. **Pemetaan ke frame asli** — padding letterbox dibuang, mask diubah ke ukuran frame, dan dipotong sesuai kotak deteksi.
5. **Render** — mask diisi warna transparan, kontur digambar dengan `cv2.findContours`/`drawContours`, lalu dikaburkan dengan `GaussianBlur` dan ditambahkan untuk efek glow.
6. **Penulisan video** — frame ditulis dengan `cv2.VideoWriter` lalu dikonversi ke H.264 dengan ffmpeg.

## Catatan dan Batasan

- Model memakai kelas COCO-80. Objek di luar daftar tersebut, misalnya becak motor atau tuk-tuk, tidak dikenali sebagai kelas sendiri. Untuk kelas khusus, latih model dengan dataset kustom lalu ekspor ke ONNX.
- Kecepatan bergantung pada CPU, ukuran input model, dan resolusi video. Bila terasa lambat, turunkan ukuran input ke 320 atau lebar video keluaran ke 640 px.
- Audio dari video asli tidak disertakan pada video hasil.
- Hasil disimpan di `st.session_state`; hasil hilang bila halaman ditutup atau video lain diunggah.
- Tombol unduh memakai `on_click="ignore"`, sehingga membutuhkan Streamlit 1.43 atau lebih baru.

## Pemecahan Masalah

| Masalah | Solusi |
|---|---|
| `Model ... tidak ditemukan` | Jalankan `python export_model.py` atau perbaiki path model di sidebar |
| Video hasil tidak bisa diputar di browser | ffmpeg tidak terdeteksi. Pastikan `imageio-ffmpeg` terpasang atau pasang ffmpeg di sistem. Berkas tetap dapat diunduh |
| Tidak ada objek tersegmentasi | Turunkan *Confidence* dan periksa pilihan kelas |
| Terlalu banyak deteksi keliru | Naikkan *Confidence* |
| Proses lambat | Turunkan ukuran input model dan lebar video keluaran |

## Penulis

Dicka Y Kardono, M.Kom. — Dosen dan Ketua Program Studi Informatika, Universitas Islam Darul 'Ulum (UNISDA) Lamongan.

- LinkedIn: <https://linkedin.com/in/dicka-kardonov>
- Portofolio Streamlit: <https://share.streamlit.io/user/kardonov>
