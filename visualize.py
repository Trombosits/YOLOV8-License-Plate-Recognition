import os
import cv2
import pandas as pd
import numpy as np

# --- 1. FUNGSI UTAMA ---
def parse_bbox(bbox_str):
    try:
        clean_str = str(bbox_str).replace('[', '').replace(']', '').replace(',', ' ').strip()
        return [float(x) for x in clean_str.split()]
    except:
        return [0.0, 0.0, 0.0, 0.0]

def draw_border(img, pt1, pt2, color=(0, 255, 0), thickness=4, length=30):
    x1, y1 = pt1
    x2, y2 = pt2
    # Top Left
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)
    # Top Right
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)
    # Bottom Left
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)
    # Bottom Right
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)
    return img

# --- 2. LOAD DATA ---
results = pd.read_csv('./output_interpolated.csv')
video_path = './cutsample.mov'
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
output_path = './out_final_fixed.avi'
out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'MJPG'), fps, (width, height))

# --- 3. PRE-PROCESS PLAT TERBAIK (Sama seperti sebelumnya) ---
license_plate_cache = {}
car_ids = np.unique(results['car_id'])

for car_id in car_ids:
    car_data = results[(results['car_id'] == car_id) & (results['plat_nomor'] != '0')]
    if not car_data.empty:
        # Ambil baris dengan skor tertinggi
        best_row = car_data.loc[car_data['license_number_score'].idxmax()]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(best_row['frame_nmr']))
        ret, frame_temp = cap.read()
        if ret:
            l_x1, l_y1, l_x2, l_y2 = map(int, parse_bbox(best_row['license_plate_bbox']))
            crop = frame_temp[l_y1:l_y2, l_x1:l_x2]
            if crop.size > 0:
                # Resize ke tinggi standar (misal 80px) agar tidak terlalu besar
                new_h = 80
                new_w = int(crop.shape[1] * new_h / crop.shape[0])
                license_plate_cache[car_id] = {
                    'crop': cv2.resize(crop, (new_w, new_h)),
                    'number': str(best_row['plat_nomor'])
                }

# --- 4. RENDER VIDEO DENGAN PERBAIKAN OVERLAY ---
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
frame_nmr = 0

while True:
    ret, frame = cap.read()
    if not ret: break

    df_frame = results[results['frame_nmr'] == frame_nmr]
    
    for _, row in df_frame.iterrows():
        # A. Gambar Bounding Box Mobil
        c_x1, c_y1, c_x2, c_y2 = map(int, parse_bbox(row['car_bbox']))
        draw_border(frame, (c_x1, c_y1), (c_x2, c_y2))

        # B. Gambar Plat Kecil di Mobil
        l_x1, l_y1, l_x2, l_y2 = map(int, parse_bbox(row['license_plate_bbox']))
        cv2.rectangle(frame, (l_x1, l_y1), (l_x2, l_y2), (0, 0, 255), 2)

        # C. Logika Overlay Plat & Teks (Floating UI)
        car_id = row['car_id']
        if car_id in license_plate_cache:
            data = license_plate_cache[car_id]
            crop_img = data['crop']
            text_str = data['number']
            
            h_crop, w_crop, _ = crop_img.shape
            
            # Tentukan posisi: Di atas mobil dengan jarak 120px
            # Gunakan penanganan batas layar agar koordinat tidak negatif
            y_start = max(50, c_y1 - h_crop - 60) 
            x_center = int((c_x1 + c_x2) / 2)
            x_start = max(10, x_center - int(w_crop / 2))
            x_end = x_start + w_crop
            
            # Pastikan tidak keluar batas kanan/bawah frame
            if x_end < width and (y_start + h_crop + 40) < height:
                # 1. Gambar Background Putih untuk teks di atas crop plat
                cv2.rectangle(frame, (x_start, y_start - 35), (x_end, y_start), (255, 255, 255), -1)
                
                # 2. Tulis Nomor Plat
                cv2.putText(frame, text_str, (x_start + 5, y_start - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                # 3. Tempel Crop Plat
                frame[y_start : y_start + h_crop, x_start : x_end] = crop_img
                
                # 4. Gambar border tipis di sekeliling overlay supaya manis
                cv2.rectangle(frame, (x_start, y_start - 35), (x_end, y_start + h_crop), (0, 255, 0), 2)

    out.write(frame)
    frame_nmr += 1

cap.release()
out.release()
print(f"Selesai! Video disimpan di: {output_path}")