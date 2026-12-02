TROUBLESHOOTING FACE DETECTION

KESIMPULAN DARI DIAGNOSTIK:
- Webcam berfungsi dengan baik
- Wajah TERDETEKSI dengan backend mediapipe (confidence: 0.83) dan retinaface (confidence: 1.0)
- Backend opencv, dlib, mtcnn, dan ssd GAGAL mendeteksi wajah

KEMUNGKINAN PENYEBAB WAJAH TIDAK TERDETEKSI:

1. **PENCAHAYAAN KURANG**
   - Solusi: Pastikan ruangan cukup terang
   - Test: Lihat di log jika "Frame brightness" < 100

2. **POSISI WAJAH TIDAK FRONTAL**
   - Solusi: Hadapkan wajah langsung ke kamera (tidak miring)
   - Jarak optimal: 30-100 cm dari kamera

3. **FACE BOX TIDAK DITAMPILKAN DI GUI**
   - Solusi baru: GUI sekarang menampilkan green bounding box di sekitar wajah yang terdeteksi
   - Status akan berubah dari "Idle" menjadi "Menunggu deteksi wajah..." setelah 3 detik

4. **BACKEND MEDIAPIPE LAMBAT**
   - Solusi: Deteksi pertama kali lebih lambat (loading model)
   - Setelah itu, deteksi akan lebih cepat

FITUR BARU DI GUI:

1. GREEN BOUNDING BOX
   - Menunjukkan area wajah yang terdeteksi
   - Menampilkan confidence score (0-1)

2. STATUS DINAMIS
   - "Idle" -> "Menunggu deteksi wajah..." (setelah 3 detik)
   - "Deteksi berhasil" saat emosi terdeteksi

3. FACE EXTRACTION
   - Sekarang menggunakan DeepFace.extract_faces() untuk lebih akurat mendeteksi wajah
   - Menampilkan jumlah wajah terdeteksi di log

DEBUGGING TIPS:

1. Check log di terminal untuk melihat:
   - Berapa banyak wajah terdeteksi
   - Confidence score setiap wajah
   - Error yang terjadi saat analisis

2. Gunakan diagnose_face_detection.py untuk test berbagai backend:
   python diagnose_face_detection.py

3. Jika masih tidak terdeteksi:
   - Coba berbeda pencahayaan
   - Coba jarak yang berbeda (lebih dekat/lebih jauh)
   - Coba posisi wajah berbeda (frontal, tidak miring)
