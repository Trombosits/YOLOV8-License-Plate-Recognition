from ultralytics import YOLO
from sort.sort import *
from util import get_car, read_license_plate, write_csv # Pastikan nama fungsi benar
import util
import cv2
import numpy as np

result = {}
motion_tracker = Sort()

# Models
models = YOLO('yolov8n.pt') 
license_plate_detector = YOLO('./models/license_plate_detector.pt')

# Video
vid = cv2.VideoCapture('./cutsample.mov')
kendaraan = [2, 3, 5, 7]

frame_number = -1
ret = True

while ret:
    frame_number += 1
    ret, frame = vid.read()
    
    if not ret:
        break

    result[frame_number] = {}
    h_frame, w_frame, _ = frame.shape

    # --- 1. Deteksi Kendaraan ---
    detections = models(frame)[0]
    detections_ = []
    
    for detection in detections.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = detection
        if int(class_id) in kendaraan:
            detections_.append([x1, y1, x2, y2, score])
            
    print(f"Frame {frame_number} | Cars: {len(detections_)}", end=" | ")

    # --- 2. Track Kendaraan ---
    detections_np = np.asarray(detections_) if len(detections_) > 0 else np.empty((0, 5))
    track_id = motion_tracker.update(detections_np)

    # --- 3. Deteksi Plat Nomor ---
    plat_nomor_preds = license_plate_detector(frame)[0]
    print(f"Plates found: {len(plat_nomor_preds.boxes)}") # Log untuk cek model plat

    for plat_box in plat_nomor_preds.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = plat_box
        if score < 0.5 :
            continue
        
        # Penyocokan Plat Nomor ke Kendaraan
        xcar1, ycar1, xcar2, ycar2, car_id = get_car(plat_box, track_id)
        
        if car_id == -1:
            continue
            
        # --- 4. Cropping ---
        x1_crop, y1_crop = max(0, int(x1)), max(0, int(y1))
        x2_crop, y2_crop = min(w_frame, int(x2)), min(h_frame, int(y2))
        crop_plat_nomor = frame[y1_crop:y2_crop, x1_crop:x2_crop, :]

        if crop_plat_nomor.size == 0:
            continue

        # --- 5. Process Plat Nomor ---
        # 1. Lakukan enhancement/penajaman pada gambar berwarna (BGR) TERLEBIH DAHULU
        crop_plat_nomor = cv2.detailEnhance(crop_plat_nomor, sigma_s=10, sigma_r=0.15)
        
        # 2. Setelah tajam, baru ubah ke Grayscale untuk diproses OCR
        crop_gray = cv2.cvtColor(crop_plat_nomor, cv2.COLOR_BGR2GRAY)
        
        # Membaca plat nomor
        license_plate_text, license_plate_text_score = util.read_license_plate(crop_gray)

        if license_plate_text is not None:
            print(f"   >>> MATCH! Car {int(car_id)}: {license_plate_text}")
            result[frame_number][car_id] = {
                'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                'plat_nomor': {
                    'bbox': [x1, y1, x2, y2],
                    'text': license_plate_text,
                    'bbox_score': score,
                    'text_score': license_plate_text_score
                }
            }

# Tulis ke CSV setelah loop selesai
print("\nMenulis ke output.csv...")
write_csv(result, './output.csv')
print("Selesai!")