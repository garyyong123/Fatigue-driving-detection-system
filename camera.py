import cv2
import numpy as np
import keras
import time
import os
import winsound 
import threading
import mediapipe as mp
 
MODEL_PATH = 'model/eye_model.keras'    
IMG_SIZE = (24, 24)                   
CLOSED_LIMIT = 15     
CLASSES = ['awake', 'sleepy']

model = None

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
EYE_INDICES = set(LEFT_EYE + RIGHT_EYE)

def play_beep():
    winsound.Beep(1000, 1000)

def predict_eye(eye_img):
   
    global model
    eye_img = cv2.resize(eye_img, IMG_SIZE)         
    eye_img = eye_img / 255.0                       
    eye_img = np.reshape(eye_img, (1, 24, 24, 1))    
    
    prediction = model.predict(eye_img, verbose=0) 
    index = np.argmax(prediction)                    
    confidence = prediction[0][index]                
 
    return CLASSES[index], confidence
 

def start_camera_detection():
    global model, MODEL_PATH
    
    if model is None:
        print(f"LOADING MODEL FROM: {MODEL_PATH} ...")
        if not os.path.exists(MODEL_PATH):
            print(f"MODEL FILE NOT FOUND AT {MODEL_PATH}")
            return
        model = keras.models.load_model(MODEL_PATH)
        print("MODEL LOADED SUCCESSFULLY")

    cap = cv2.VideoCapture(0) 

    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,  
        max_num_faces=1,          
        min_detection_confidence=0.5,  
        min_tracking_confidence=0.5) 
 
    if not cap.isOpened():
        print("CAN'T OPEN CAMERA！")
        return
 
    print("CAMERA OPENED！")
    print("PRESS Q TO EXITS")
 
    closed_count = 0        
    alert_active = False
    alert_start_time = 0   
    ALERT_DURATION = 3.0
    MARGIN = 20    
 
    while True:
        sucess, frame = cap.read()  
 
        if not sucess:
            print("CAN'T READ CAMERA")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)    
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        eye_status = 'missing' 

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape
                landmarks = face_landmarks.landmark
                for idx, landmark in enumerate(face_landmarks.landmark):
                    if idx in EYE_INDICES:
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                
                lx = [int(landmarks[i].x * w) for i in LEFT_EYE]
                ly = [int(landmarks[i].y * h) for i in LEFT_EYE]
                ly_min, ly_max = max(0, min(ly) - MARGIN), min(h, max(ly) + MARGIN)
                lx_min, lx_max = max(0, min(lx) - MARGIN), min(w, max(lx) + MARGIN)
                left_eye_crop = gray[ly_min:ly_max, lx_min:lx_max]
                
                rx = [int(landmarks[i].x * w) for i in RIGHT_EYE]
                ry = [int(landmarks[i].y * h) for i in RIGHT_EYE]
                ry_min, ry_max = max(0, min(ry) - MARGIN), min(h, max(ry) + MARGIN)
                rx_min, rx_max = max(0, min(rx) - MARGIN), min(w, max(rx) + MARGIN)
                right_eye_crop = gray[ry_min:ry_max, rx_min:rx_max]  

                if left_eye_crop.size > 0 and right_eye_crop.size > 0:
                    left_status, l_conf = predict_eye(left_eye_crop)
                    right_status, r_conf = predict_eye(right_eye_crop)
                    print(f"Left: {left_status}({l_conf:.2f}) | Right: {right_status}({r_conf:.2f})")
                    eye_status = 'sleepy' if left_status == 'sleepy' or right_status == 'sleepy' else 'awake'
                else:
                    eye_status = 'missing'
    
        if eye_status == 'sleepy' or eye_status == 'missing':
            closed_count = min(closed_count + 1, CLOSED_LIMIT + 15)
        else:
            closed_count = max(0, closed_count - 2)
 
        if closed_count >= CLOSED_LIMIT:
            if not alert_active:
                alert_start_time = time.time()
            alert_active = True 

        if alert_active:
            time_elapsed = time.time() - alert_start_time
            if time_elapsed > ALERT_DURATION and closed_count == 0:
                alert_active = False
 
        cv2.rectangle(frame, (0, 0), (350, 90), (0, 0, 0), -1)

        
    
        status_color = (0, 255, 0) if eye_status == 'awake' else (0, 165, 255)
        status_text  = 'STATUS: AWAKE' if eye_status == 'awake' else 'STATUS: SLEEPY'
        cv2.putText(frame, status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, status_color, 2)
    
        cv2.putText(frame, f'DANGER FRAMES: {closed_count}/{CLOSED_LIMIT}',
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
 
        if alert_active:

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

            if not any(t.name == 'beep' for t in threading.enumerate()):
                t = threading.Thread(target=play_beep, name='beep', daemon=True)
                t.start()

            cv2.putText(frame, '⚠ DROWSY ALERT!',
                       (frame.shape[1]//2 - 180, frame.shape[0]//2),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       1.5, (255, 255, 255), 3)
            cv2.putText(frame, 'Please take a rest!',
                       (frame.shape[1]//2 - 150, frame.shape[0]//2 + 50),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       1.0, (255, 255, 255), 2)


        cv2.imshow('Fatigue Detection', frame)
 
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
 
   
    cap.release()
    cv2.destroyAllWindows()
    print("CAMERA CLOSED")
    
if __name__ == '__main__':
    start_camera_detection()
 
