import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import time
import datetime
import os

# --- НАЛАШТУВАННЯ ---
VIDEO_SOURCE = 'parking1.mp4'

model = YOLO('yolov8s.pt')

def mouse_event(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
        pass 

cv2.namedWindow('Smart Parking System')
cv2.setMouseCallback('Smart Parking System', mouse_event)

cap = cv2.VideoCapture(VIDEO_SOURCE)
fps = cap.get(cv2.CAP_PROP_FPS) 

with open("coco.txt", "r") as my_file:
    class_list = my_file.read().split("\n")

# --- КООРДИНАТИ ---
area1=[(52,364),(26,428),(70, 428),(89,364)]
area2=[(103,363),(86,428),(137,427),(146,358)]
area3=[(159,354),(150,427),(204,425),(203,353)]
area4=[(217,352),(219,422),(273,418),(261,347)]
area5=[(274,345),(286,417),(338,415),(321,345)]
area6=[(336,343),(357,410),(409,408),(382,340)]
area7=[(396,338),(426,404),(479,399),(439,334)]
area8=[(458,333),(494,397),(543,390),(495,330)]
area9=[(511,327),(557,388),(603,383),(549,324)]
area10=[(564,323),(615,381),(654,372),(596,315)]
area11=[(616,316),(666,369),(703,363),(642,312)]
area12=[(674,311),(730,360),(764,355),(707,308)]

areas = [area1, area2, area3, area4, area5, area6, area7, area8, area9, area10, area11, area12]

excel_data = [] 
frame_counter = 0
paused = False 
heatmap_mode = False 

# --- АНАЛІТИЧНІ ЗМІННІ ---
spot_usage_total = [0] * 12    
spot_current_timer = [0.0] * 12 

print(f"Початок роботи.")
print(f" [P] - Пауза")
print(f" [H] - Увімкнути/Вимкнути ТЕПЛОВУ КАРТУ")
print(f" [Esc] - Вихід")

# Читаємо перший кадр для ініціалізації
ret, frame = cap.read()
if ret:
    frame = cv2.resize(frame, (1020, 500))
    current_frame = frame.copy() # Зберігаємо поточний кадр

while True:
    # 1. ЧИТАННЯ КАДРУ (Тільки якщо не пауза)
    if not paused:
        ret, frame_read = cap.read()
        if not ret:
            break # Кінець відео
        current_frame = cv2.resize(frame_read, (1020, 500))
    
    # Працюємо завжди з копією поточного кадру
    frame = current_frame.copy()
    overlay = frame.copy() 

    # 2. ДЕТЕКЦІЯ
    results = model.predict(frame, verbose=False)
    px = pd.DataFrame(results[0].boxes.data).astype("float")

    counts = [0] * 12
    
    for index, row in px.iterrows():
        x1, y1, x2, y2, _, d = map(int, row[:6])
        if 'car' in class_list[d]:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            for i, area in enumerate(areas):
                if cv2.pointPolygonTest(np.array(area, np.int32), (cx, cy), False) >= 0:
                    counts[i] = 1 
                    break

    occupied = sum(counts)
    free = 12 - occupied

    # 3. ОБНОВЛЕННЯ ТАЙМЕРІВ (Тільки якщо не пауза)
    if not paused:
        frame_counter += 1 
        for i in range(12):
            if counts[i] == 1:
                spot_current_timer[i] += (1.0 / fps) if fps > 0 else 0.033
                spot_usage_total[i] += 1
            else:
                spot_current_timer[i] = 0

    # 4. ВІЗУАЛІЗАЦІЯ
    if heatmap_mode:
        # --- HEATMAP MODE ---
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        max_usage = max(spot_usage_total) if max(spot_usage_total) > 0 else 1
        
        for i, area in enumerate(areas):
            heat_ratio = spot_usage_total[i] / max_usage
            b = int(255 * (1 - heat_ratio))
            g = int(255 * (1 - abs(heat_ratio - 0.5) * 2))
            r = int(255 * heat_ratio)
            
            cv2.fillPoly(frame, [np.array(area, np.int32)], (b, g, r))
            cx, cy = np.mean(area, axis=0).astype(int)
            cv2.putText(frame, f"{int(heat_ratio*100)}%", (cx-15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
        cv2.putText(frame, "ANALYTICS MODE: HEATMAP", (350, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

    else:
        # --- NORMAL MODE ---
        for i, count in enumerate(counts):
            if count == 1:
                color = (0, 0, 255) 
                # Таймер
                mins = int(spot_current_timer[i] // 60)
                secs = int(spot_current_timer[i] % 60)
                timer_text = f"{mins}:{secs:02}"
                
                cx, cy = np.mean(areas[i], axis=0).astype(int)
                cv2.putText(frame, timer_text, (cx-15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            else:
                color = (0, 255, 0) 

            cv2.polylines(frame, [np.array(areas[i], np.int32)], True, color, 2)

        # Панель статусів
        if free == 0:
            status_color = (0, 0, 255)
            status_text = "FULL!"
            if not paused and frame_counter % 150 == 0:
                filename_img = f"FULL_PARKING_{datetime.datetime.now().strftime('%H-%M-%S')}.jpg"
                cv2.imwrite(filename_img, frame)
                print(f"📸 Увага! Парковка забита. Фото: {filename_img}")
        elif free <= 3:
            status_color = (0, 255, 255)
            status_text = "WARN"
        else:
            status_color = (0, 255, 0)
            status_text = "OK"

        cv2.rectangle(frame, (0, 0), (280, 100), (0, 0, 0), -1) 
        cv2.putText(frame, f"FREE: {free}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        cv2.putText(frame, f"BUSY: {occupied}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, status_text, (180, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

    # --- ГОДИННИКИ ТА СТАТУС ПАУЗИ (ПРАВИЙ ВЕРХНІЙ КУТ) ---
    msec = cap.get(cv2.CAP_PROP_POS_MSEC)
    video_timestamp = str(datetime.timedelta(seconds=int(msec / 1000)))
    real_time_now = datetime.datetime.now().strftime("%H:%M:%S")

    # Якщо пауза, робимо чорну панель довшою, щоб вліз напис PAUSED
    box_height = 115 if paused else 80
    
    cv2.rectangle(frame, (700, 0), (1020, box_height), (0, 0, 0), -1) 
    
    # 1. LIVE TIME
    cv2.putText(frame, f"LIVE: {real_time_now}", (710, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    # 2. REC TIME
    cv2.putText(frame, f"REC:  {video_timestamp}", (710, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    
    # 3. PAUSED STATUS (Тільки якщо пауза)
    if paused:
        cv2.putText(frame, "STATUS: PAUSED", (710, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2) # Червоний колір

    # ЗБІР ДАНИХ
    if not paused and frame_counter % 30 == 0:
        excel_data.append({
            "Час відео": video_timestamp,
            "Реальний час": real_time_now,
            "Вільні місця": free,
            "Зайняті": occupied,
            "Статус": "КРИТИЧНО" if free <= 2 else "НОРМА"
        })

    cv2.imshow("Smart Parking System", frame)
    
    # ОБРОБКА КЛАВІШ
    key = cv2.waitKey(1) & 0xFF
    
    if key == 27: # Esc
        break
    elif key == ord('p'): 
        paused = not paused 
        if paused: print("⏸ ПАУЗА")
        else: print("▶ ПРОДОВЖУЄМО")
    elif key == ord('h'): 
        heatmap_mode = not heatmap_mode 
        print(f"Heatmap: {heatmap_mode}")

cap.release()
cv2.destroyAllWindows()

# ==========================================
#      ЗБЕРЕЖЕННЯ EXCEL
# ==========================================
print("Відео завершено. Генерую детальний звіт...")

if len(excel_data) > 0:
    report_num = 1
    while True:
        filename = f"CameraReport{report_num}.xlsx"
        if not os.path.exists(filename):
            break
        report_num += 1
    
    df = pd.DataFrame(excel_data)
    writer = pd.ExcelWriter(filename, engine='xlsxwriter')
    df.to_excel(writer, sheet_name='Parking_Analytics', index=False, startrow=3)
    workbook = writer.book
    worksheet = writer.sheets['Parking_Analytics']
    
    # Стилі
    title_format = workbook.add_format({'bold': True, 'font_size': 24, 'font_color': 'white','bg_color': '#1f4e78', 'align': 'center', 'valign': 'vcenter', 'border': 1})
    header_format = workbook.add_format({'bold': True, 'font_size': 14, 'bg_color': '#d9d9d9','align': 'center', 'valign': 'vcenter', 'border': 1})
    data_format = workbook.add_format({'font_size': 12, 'align': 'center', 'valign': 'vcenter'})
    critical_format = workbook.add_format({'font_size': 12, 'align': 'center', 'font_color': '#9c0006', 'bg_color': '#ffc7ce'})
    good_format = workbook.add_format({'font_size': 12, 'align': 'center', 'font_color': '#006100', 'bg_color': '#c6efce'})

    worksheet.merge_range('A1:E2', f"ЗВІТ КАМЕРИ #{report_num}", title_format)
    for col_num, value in enumerate(df.columns.values):
        worksheet.write(3, col_num, value, header_format)
        
    worksheet.set_column('A:B', 20)
    worksheet.set_column('C:D', 18)
    worksheet.set_column('E:E', 25)
    worksheet.set_default_row(25)
    worksheet.set_row(3, 30)
    
    worksheet.conditional_format(f'E5:E{len(df)+4}', {'type': 'text', 'criteria': 'containing', 'value': 'КРИТИЧНО', 'format': critical_format})
    worksheet.conditional_format(f'E5:E{len(df)+4}', {'type': 'text', 'criteria': 'containing', 'value': 'НОРМА', 'format': good_format})
    worksheet.set_column('A:D', 20, data_format)

    writer.close()
    print(f"✅ УСПІХ! Створено звіт: {filename}")
else:
    print("Даних не зібрано.")

input("Натисни Enter щоб вийти...")