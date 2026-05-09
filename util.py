import easyocr
import re

# Initialize the OCR reader
reader = easyocr.Reader(['en'], gpu=False)

def write_csv(results, output_path):
    # PERBAIKAN: Gunakan mode 'w' (write), bukan nama file di dalam parameter mode
    with open(output_path, 'w') as f:
        f.write('frame_nmr,car_id,car_bbox,license_plate_bbox,license_plate_bbox_score,plat_nomor,license_number_score\n')

        for frame_number in results.keys():
            for car_id in results[frame_number].keys():
                data = results[frame_number][car_id]
                # Pastikan key 'text' ada di dalam plat_nomor
                if 'car' in data and 'plat_nomor' in data:
                    f.write('{},{},[{} {} {} {}],[{} {} {} {}],{},{},{}\n'.format(
                        frame_number,
                        car_id,
                        data['car']['bbox'][0], data['car']['bbox'][1], data['car']['bbox'][2], data['car']['bbox'][3],
                        data['plat_nomor']['bbox'][0], data['plat_nomor']['bbox'][1], data['plat_nomor']['bbox'][2], data['plat_nomor']['bbox'][3],
                        data['plat_nomor']['bbox_score'],
                        data['plat_nomor']['text'],
                        data['plat_nomor']['text_score'])
                    )

def license_complies_format(text):
    if len(text) < 3 or len(text) > 10:
        return False
    
    # Regex yang lebih fleksibel untuk TNKB Indonesia
    pattern = r'^[A-Z0-9]{1,2}[0-9A-Z]{1,4}[A-Z0-9]{0,3}$'
    
    if re.match(pattern, text):
        return True
    return False

def read_license_plate(crop_plat_nomor):
    detections = reader.readtext(crop_plat_nomor)

    for detection in detections:
        bbox, text, score = detection
        
        # Bersihkan teks dari simbol sampah
        text = "".join(re.findall(r'[A-Z0-9]', text.upper()))
        
        if license_complies_format(text):
            return text, score

    return None, None

def get_car(platnomor, track_id):
    x1, y1, x2, y2, score, class_id = platnomor
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    for j in range(len(track_id)):
        xcar1, ycar1, xcar2, ycar2, car_id = track_id[j]
        if xcar1 < center_x < xcar2 and ycar1 < center_y < ycar2:
            return track_id[j]

    return -1, -1, -1, -1, -1