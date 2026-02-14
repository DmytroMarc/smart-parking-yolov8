import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import time

# Загрузка модели YOLO. yolov8s.pt - файл, содержащий предобученные веса модели YOLO.
model = YOLO('yolov8s.pt')

# Функция обработки событий мыши для определения цвета (RGB) при наведении курсора.
def RGB(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE :  
        colorsBGR = [x, y]  # Здесь можно дописать код для определения цвета в формате RGB на основе координат x и y.
        print(colorsBGR)

# Создание окна с именем 'RGB' и привязка функции обработки событий мыши к этому окну.
cv2.namedWindow('RGB')
cv2.setMouseCallback('RGB', RGB)

# Загрузка видеофайла 'parking1.mp4'.
cap = cv2.VideoCapture('parking1.mp4')

# Чтение файла с классами объектов COCO (Common Objects in Context).
my_file = open("coco.txt", "r")
data = my_file.read()
class_list = data.split("\n")

# Задание координат области на видео, предположительно обозначающей парковочное место.
area9 = [(511,327),(557,388),(603,383),(549,324)]

# Основной цикл обработки кадров видео.
while True:    
    ret, frame = cap.read()  # Считывание кадра из видеопотока.
    if not ret:
        break  # Выход из цикла, если видеопоток закончился.
    
    frame = cv2.resize(frame, (1020,500))  # Изменение размера кадра.

    results = model.predict(frame)  # Предсказание объектов на кадре с помощью модели YOLO.
    a = results[0].boxes.data  # Получение координат обнаруженных объектов.
    px = pd.DataFrame(a).astype("float")  # Преобразование координат в DataFrame.

    list9 = []  # Список для хранения объектов в области 9.

    # Обработка каждого обнаруженного объекта.
    for index, row in px.iterrows():
        x1 = int(row[0])
        y1 = int(row[1])
        x2 = int(row[2])
        y2 = int(row[3])
        d = int(row[5])
        c = class_list[d]

        # Проверка, является ли объект машиной.
        if 'car' in c:
            cx = int(x1 + x2) // 2
            cy = int(y1 + y2) // 2

            # Проверка, находится ли центр объекта в области 9.
            results9 = cv2.pointPolygonTest(np.array(area9, np.int32), ((cx, cy)), False)
            if results9 >= 0:
               cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
               cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
               list9.append(c)  
    
    a9 = len(list9)  # Количество машин в области 9.
  
    # Отображение области 9 на видео и вывод числа машин в этой области.
    if a9 == 1:
        cv2.polylines(frame, [np.array(area9, np.int32)], True, (0, 0, 255), 2)
        cv2.putText(frame, str('9'), (591, 398), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 1)
    else:
        cv2.polylines(frame, [np.array(area9, np.int32)], True, (0, 255, 0), 2)
        cv2.putText(frame, str('9'), (591, 398), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)

    # Отображение кадра с обработанными данными.
    cv2.imshow("RGB", frame)

    # Выход из цикла при нажатии клавиши 'Esc'.
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Освобождение ресурсов и закрытие окон OpenCV.
cap.release()
cv2.destroyAllWindows()
