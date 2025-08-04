import cv2
from mtcnn import MTCNN
import time

cap = cv2.VideoCapture(0)
detector = MTCNN()

prev_frame_time = 0
new_frame_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # for calculating the fps 

    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time != 0 else 0
    prev_frame_time = new_frame_time

    frame = cv2.resize(frame, (320, 240))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(rgb_frame)   
    
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
   
    for result in results:
        x, y, w, h = result['box']
        x2, y2 = x + w, y + h
        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)

        # for facial marking 
        for key, point in result['keypoints'].items():
            cv2.circle(frame, point, 2, (0, 255, 0), 2)

    cv2.imshow('MTCNN Face detection', frame)
  
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
