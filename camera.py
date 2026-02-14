import cv2

cv2.namedWindow('Camera')
cap = cv2.VideoCapture(0)

while True:    
    ret, frame = cap.read() 
    if not ret:
        break  
    
    frame = cv2.resize(frame, (1368,768)) 
    cv2.imshow('Camera', frame)  # Отображение кадра в окне 'Camera'
    
    # Добавьте какую-то логику для завершения цикла, например, нажатие клавиши 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
