import cv2
import numpy as np
import keras
import time
import os
import winsound 
import threading
 
MODEL_PATH = 'model/eye_model.keras'    
IMG_SIZE = (24, 24)                   
CLOSED_LIMIT = 30     
CLASSES = ['awake', 'sleepy']

model = None

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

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
 
    if not cap.isOpened():
        print("CAN'T OPEN CAMERA！")
        return
 
    print("CAMERA OPENED！")
    print("PRESS Q TO EXITS")
 
    closed_count = 0        
    alert_active = False
    alert_start_time = 0   
    ALERT_DURATION = 3.0    
 
    while True:
        ret, frame = cap.read()  
 
        if not ret:
            print("CAN'T READ CAMERA")
            break
 
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
 
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,    
            minNeighbors=3,
            minSize=(80, 80)
        )

        eye_status = 'awake'  

        if len(faces) == 0:
            eye_status = 'missing' 

        else:
            for (x, y, w, h) in faces:
    
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
                roi_gray  = gray[y:y+h//2, x:x+w]
                roi_color = frame[y:y+h//2, x:x+w]
    
                eyes = eye_cascade.detectMultiScale(
                    roi_gray,
                    scaleFactor=1.1,
                    minNeighbors=1,
                    minSize=(30, 30)
                )
    
                if len(eyes) > 0:
                    sleepy_eyes = 0 
        
                    for (ex, ey, ew, eh) in eyes:
        
                        cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
        
                        eye_img = roi_gray[ey:ey+eh, ex:ex+ew]
        
                        status, confidence = predict_eye(eye_img)
        
                        label = f"{status} {confidence:.0%}"
                        cv2.putText(roi_color, label,
                                (ex, ey - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 0), 1)
        
                        if status == 'sleepy':
                            sleepy_eyes += 1
        
                    if sleepy_eyes > 0:
                        eye_status = 'sleepy'
                
                else:
                    eye_status = 'sleepy'
    
        if eye_status == 'sleepy'or eye_status == 'missing':
            closed_count += 1
        else:
            if not alert_active or (time.time() - alert_start_time > ALERT_DURATION):
                closed_count = 0
                alert_active = False
 
        if closed_count >= CLOSED_LIMIT:
            if not alert_active:
                alert_start_time = time.time()
            alert_active = True 
 
        cv2.rectangle(frame, (0, 0), (350, 90), (0, 0, 0), -1)

        if len(faces) == 0:
            cv2.putText(frame, 'NO FACE DETECTED',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 165, 255), 2)
 
        else:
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
 
