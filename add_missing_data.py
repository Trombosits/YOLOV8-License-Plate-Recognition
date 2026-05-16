import csv
import numpy as np
from scipy.interpolate import interp1d

def interpolate_bounding_boxes(data):
    # Ekstraksi data dari CSV
    # Kita perlu membersihkan string '[...]' menjadi list float
    frame_numbers = np.array([int(row['frame_nmr']) for row in data])
    car_ids = np.array([int(float(row['car_id'])) for row in data])
    
    def parse_bbox(bbox_str):
        # Menangani format '[1.1, 2.2, 3.3, 4.4]' atau '1.1 2.2 3.3 4.4'
        clean_str = bbox_str.replace('[', '').replace(']', '').replace(',', ' ')
        return list(map(float, clean_str.split()))

    car_bboxes = np.array([parse_bbox(row['car_bbox']) for row in data])
    license_plate_bboxes = np.array([parse_bbox(row['license_plate_bbox']) for row in data])

    interpolated_data = []
    unique_car_ids = np.unique(car_ids)
    
    for car_id in unique_car_ids:
        # Filter data berdasarkan car_id tertentu
        car_mask = car_ids == car_id
        car_frame_numbers = frame_numbers[car_mask]
        
        # Ambil semua frame yang tercatat untuk mobil ini (untuk pengecekan nanti)
        frame_numbers_present = [int(row['frame_nmr']) for row in data if int(float(row['car_id'])) == car_id]
        
        car_bboxes_specific = car_bboxes[car_mask]
        lp_bboxes_specific = license_plate_bboxes[car_mask]

        first_frame = car_frame_numbers[0]
        last_frame = car_frame_numbers[-1]

        car_bboxes_interp_list = []
        lp_bboxes_interp_list = []

        for i in range(len(car_frame_numbers)):
            frame_number = car_frame_numbers[i]
            curr_car_bbox = car_bboxes_specific[i]
            curr_lp_bbox = lp_bboxes_specific[i]

            if i > 0:
                prev_frame_number = car_frame_numbers[i-1]
                prev_car_bbox = car_bboxes_interp_list[-1]
                prev_lp_bbox = lp_bboxes_interp_list[-1]

                if frame_number - prev_frame_number > 1:
                    # Terjadi gap frame, lakukan interpolasi linear
                    frames_gap = frame_number - prev_frame_number
                    x = np.array([prev_frame_number, frame_number])
                    x_new = np.linspace(prev_frame_number, frame_number, num=frames_gap, endpoint=False)
                    
                    # Interpolasi BBox Mobil
                    interp_func_car = interp1d(x, np.vstack((prev_car_bbox, curr_car_bbox)), axis=0, kind='linear')
                    interpolated_car_bboxes = interp_func_car(x_new)
                    
                    # Interpolasi BBox Plat Nomor
                    interp_func_lp = interp1d(x, np.vstack((prev_lp_bbox, curr_lp_bbox)), axis=0, kind='linear')
                    interpolated_lp_bboxes = interp_func_lp(x_new)

                    car_bboxes_interp_list.extend(interpolated_car_bboxes[1:])
                    lp_bboxes_interp_list.extend(interpolated_lp_bboxes[1:])

            car_bboxes_interp_list.append(curr_car_bbox)
            lp_bboxes_interp_list.append(curr_lp_bbox)

        # Susun kembali ke dalam list of dictionary
        for i in range(len(car_bboxes_interp_list)):
            current_f = first_frame + i
            row = {
                'frame_nmr': str(current_f),
                'car_id': str(car_id),
                'car_bbox': f"[{' '.join(map(str, car_bboxes_interp_list[i]))}]",
                'license_plate_bbox': f"[{' '.join(map(str, lp_bboxes_interp_list[i]))}]"
            }

            if current_f in frame_numbers_present:
                # Ambil data asli jika ada
                original_row = [p for p in data if int(p['frame_nmr']) == current_f and int(float(p['car_id'])) == car_id][0]
                row['license_plate_bbox_score'] = original_row.get('license_plate_bbox_score', '0')
                row['plat_nomor'] = original_row.get('plat_nomor', '0')
                row['license_number_score'] = original_row.get('license_number_score', '0')
            else:
                # Data hasil interpolasi (isikan 0 atau default)
                row['license_plate_bbox_score'] = '0'
                row['plat_nomor'] = '0'
                row['license_number_score'] = '0'

            interpolated_data.append(row)

    return interpolated_data

# --- Eksekusi ---
input_file = 'output.csv' # Nama file dari main.py
output_file = 'output_interpolated.csv'

try:
    with open(input_file, 'r') as file:
        reader = csv.DictReader(file)
        data = list(reader)

    interpolated_data = interpolate_bounding_boxes(data)

    # Header yang sesuai dengan util.write_csv
    header = ['frame_nmr', 'car_id', 'car_bbox', 'license_plate_bbox', 
              'license_plate_bbox_score', 'plat_nomor', 'license_number_score']

    with open(output_file, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(interpolated_data)
        
    print(f"Interpolasi selesai! File disimpan di: {output_file}")

except FileNotFoundError:
    print(f"Error: File {input_file} tidak ditemukan. Jalankan main.py terlebih dahulu.")