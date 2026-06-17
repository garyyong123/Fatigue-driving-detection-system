import cv2
import numpy as np
import keras
import time
import os
import winsound 
import threading
import mediapipe as mp

#config
MODEL_PATH = 'model/eye_model.keras'    
IMG_SIZE = (24, 24)                   
CLOSED_LIMIT = 15     
CLASSES = ['awake', 'sleepy']

model = None


#initial Mediapipe's drawing tools and face mesh detection 
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

#key points for left and right eyes in Mediapipe 
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
EYE_INDICES = set(LEFT_EYE + RIGHT_EYE) #convert to set improves search speed.


#sound an alarm
def play_beep():
    winsound.Beep(1000, 1000)


#preprocessing and predict of extracted eyes
def predict_eye(eye_img):
   
    global model
    eye_img = cv2.resize(eye_img, IMG_SIZE)  #resize       
    eye_img = eye_img / 255.0    #rescale the pixel                   
    eye_img = np.reshape(eye_img, (1, 24, 24, 1)) #adjust dimension to match model input    
    
    #Disabling verbose to prevent excessive prediction logs
    prediction = model.predict(eye_img, verbose=0) 
    index = np.argmax(prediction) #get the category index with highest probability                   
    confidence = prediction[0][index] #get prediction confidence
 
    return CLASSES[index], confidence
 
#activate the camera for real time fatigue detection
def start_camera_detection():
    global model, MODEL_PATH
    
    #load model
    if model is None:
        print(f"Loading model from: {MODEL_PATH} ...")
        if not os.path.exists(MODEL_PATH):
            print(f"Error: Unable to find model file at {MODEL_PATH}")
            return
        model = keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")

    #init camara
    cap = cv2.VideoCapture(0) 

    #mediapipe config
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,  #video streaming mode
        max_num_faces=1, #max face number is 1   
        min_detection_confidence=0.5,  # only largest than 50% will detect as face 
        min_tracking_confidence=0.5) #if lest than 50% will restart detect face  
 
    if not cap.isOpened():
        print("Error: Unable to access the camera.")
        return
 
    print("Camera is now open!")
    print("Press q to shut off camera.")
    
    #state tracking variables
    closed_count = 0 #frame count for consecutive closed eyes or missing eyes     
    alert_active = False #alarm active or not
    alert_start_time = 0   #alarm start time
    ALERT_DURATION = 3.0 #the min time of alarm will sound
    MARGIN = 20    #outer margins when cropping eye image
    
    #read and process video frames
    while True:
        sucess, frame = cap.read()  
 
        if not sucess:
            print("Error: Unable to read the camera.")
            break
        
        #grayscale images are used for model input, RGB images are used for Mediapipe processing.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)    
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        eye_status = 'missing' 

        #if dectect a face
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape
                landmarks = face_landmarks.landmark
                #draw green key points around the eyes in the picture.
                for idx, landmark in enumerate(face_landmarks.landmark):
                    if idx in EYE_INDICES:
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                
                #cropping the left eye area
                lx = [int(landmarks[i].x * w) for i in LEFT_EYE]
                ly = [int(landmarks[i].y * h) for i in LEFT_EYE]
                ly_min, ly_max = max(0, min(ly) - MARGIN), min(h, max(ly) + MARGIN)
                lx_min, lx_max = max(0, min(lx) - MARGIN), min(w, max(lx) + MARGIN)
                left_eye_crop = gray[ly_min:ly_max, lx_min:lx_max]
                
                #cropping the right eye area
                rx = [int(landmarks[i].x * w) for i in RIGHT_EYE]
                ry = [int(landmarks[i].y * h) for i in RIGHT_EYE]
                ry_min, ry_max = max(0, min(ry) - MARGIN), min(h, max(ry) + MARGIN)
                rx_min, rx_max = max(0, min(rx) - MARGIN), min(w, max(rx) + MARGIN)
                right_eye_crop = gray[ry_min:ry_max, rx_min:rx_max]  

                #if the captured image is valid, then use it in the model for prediction.
                if left_eye_crop.size > 0 and right_eye_crop.size > 0:
                    left_status, l_conf = predict_eye(left_eye_crop)
                    right_status, r_conf = predict_eye(right_eye_crop)
                    print(f"Left: {left_status}({l_conf:.2f}) | Right: {right_status}({r_conf:.2f})")#testing only
                    #if any one eye detects drowsiness, the overall state is considered drowsy.
                    eye_status = 'sleepy' if left_status == 'sleepy' or right_status == 'sleepy' else 'awake'
                else:
                    eye_status = 'missing'

        #fatigue state logical judgment
        if eye_status == 'sleepy' or eye_status == 'missing':
            #the count for closed eyes/loss has increased; an upper limit has been set to prevent the value from becoming too large.
            closed_count = min(closed_count + 1, CLOSED_LIMIT + 15)
        else:
            #reduce the count of eyes closed while eyes are open 
            closed_count = max(0, closed_count - 2)

        #reaching the eye-closing threshold triggers an alarm.
        if closed_count >= CLOSED_LIMIT:
            if not alert_active:
                alert_start_time = time.time()
            alert_active = True 

        #the alarm has continued for more than the set time and the current eye-closed count has reached zero will close the alarm 
        if alert_active:
            time_passed = time.time() - alert_start_time
            if time_passed > ALERT_DURATION and closed_count == 0:
                alert_active = False
 
        #draw a black background box in the upper left corner to display the text.
        cv2.rectangle(frame, (0, 0), (350, 90), (0, 0, 0), -1)

        
        #displays current eye status (green for alertness, orange for drowsiness).
        status_color = (0, 255, 0) if eye_status == 'awake' else (0, 165, 255)
        status_text  = 'STATUS: AWAKE' if eye_status == 'awake' else 'STATUS: SLEEPY'
        cv2.putText(frame, status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, status_color, 2)

        #displays the cumulative progress of dangerous frames.
        cv2.putText(frame, f'DANGER FRAMES: {closed_count}/{CLOSED_LIMIT}',
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

        #full-screen red and text prompts when in alarm mode
        if alert_active:

            overlay = frame.copy()
            #draw a semi-transparent red mask
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

            #if already sound will not sound again
            if not any(t.name == 'beep' for t in threading.enumerate()):
                t = threading.Thread(target=play_beep, name='beep', daemon=True)
                t.start()

            #warning text is displayed in the center of the screen.
            cv2.putText(frame, '⚠ DROWSY ALERT!',
                       (frame.shape[1]//2 - 180, frame.shape[0]//2),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       1.5, (255, 255, 255), 3)
            cv2.putText(frame, 'Please take a rest!',
                       (frame.shape[1]//2 - 150, frame.shape[0]//2 + 50),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       1.0, (255, 255, 255), 2)

        #display window
        cv2.imshow('Fatigue Detection', frame)
 
        #press q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
 
    #release resources and exit        
    cap.release()
    cv2.destroyAllWindows()
    print("Camera has been shut off.")
    
if __name__ == '__main__':
    start_camera_detection()
 
