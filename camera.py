import cv2
import numpy as np
import keras
import time
import os
import winsound 
import threading
import mediapipe as mp
from PIL import Image, ImageTk

#Configurations for global constants
IMG_SIZE = (24, 24)                   
CLOSED_LIMIT = 15     
CLASSES = ['awake', 'sleepy']



#Initialize Mediapipe's drawing tools and face mesh detection 
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

#Setup key points for left and right eye boundary in Mediapipe 
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
EYE_INDICES = set(LEFT_EYE + RIGHT_EYE) #Convert coordinates to a set to improve search speed.


#Function to sound an alarm of 1000Hz for 1 second when fatigue is detected
def play_beep():
    winsound.Beep(1000, 1000)


class FatigueDetector: 

    def __init__(self,model_path):
        #Load model but if model does not exist, print error message
        print(f"LOADING MODEL FROM: {model_path} ...")
        if not os.path.exists(model_path):
            print(f"MODEL FILE NOT FOUND AT {model_path}")
            return
        self.model = keras.models.load_model(model_path)
        print("MODEL LOADED SUCCESSFULLY")
        
        #Connect to device webcam (0 is for default webcam, change if using external camera)
        self.cap = cv2.VideoCapture(0) 

        #mediapipe config
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,  #Video streaming mode
            max_num_faces=1, #Only one face is detected at a time   
            min_detection_confidence=0.5,  # Only when the program is more than 50% sure a face is detected will it detect a face
            min_tracking_confidence=0.5) #If not sure, the program will restart face detection
        
        #state tracking variables
        self.closed_count = 0 #Frame count for consecutive closed eyes or missing eyes     
        self.alert_active = False #Alarm active or not
        self.alert_start_time = 0   #Alarm start time
        self.ALERT_DURATION = 3.0 #The minimum amount of time the alarm will sound (3 seconds)
        self.MARGIN = 20    #Include 20 pixels of outer margins when cropping eye image

    #Function to accept a crop image of eyes for preprocessing and prediction
    def predict_eye(self,eye_img):
        eye_img = cv2.resize(eye_img, IMG_SIZE)  #Resize to 24x24 pixels as required by the model input   
        eye_img = eye_img / 255.0    #Rescale the pixel                   
        eye_img = np.reshape(eye_img, (1, 24, 24, 1)) #Adjust dimension to match model input    
        
        #Feed eye image to the neural network and disable verbose to prevent excessive prediction logs
        prediction = self.model.predict(eye_img, verbose=0) 
        index = np.argmax(prediction) #Get the category index with highest probability                   
        confidence = prediction[0][index] #Get prediction confidence score for the predicted category
    
        return CLASSES[index], confidence
    
    #Activate the camera for real time fatigue detection
    def process_frame(self):
        if not self.cap.isOpened():
            return None
    
        #Capture a frame from the webcam
    
        sucess, frame = self.cap.read()  

        if not sucess:
            return None
            
        
        #Convert frame data into grayscale images which are used for model input, then convert the BGR video frames to RGB images which are passed to Mediapipe for processing.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)    
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)


        #Set default eye status to missing, which will be updated if a face is detected and valid eye crops are obtained.
        eye_status = 'missing' 

        #If a face is detected, the program will attempt to extract the eye regions and make predictions. If no face is detected, the eye status remains 'missing'.
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                #Extract the height and width of the frame to calculate the actual pixel coordinates of the facial landmarks.
                h, w, _ = frame.shape
                landmarks = face_landmarks.landmark
                #Draw green key points around the coordinates of the eyes according to the set of key eye points.
                for idx, landmark in enumerate(face_landmarks.landmark):
                    if idx in EYE_INDICES:
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                
                #Crop the left eye area
                lx = [int(landmarks[i].x * w) for i in LEFT_EYE]
                ly = [int(landmarks[i].y * h) for i in LEFT_EYE]
                ly_min, ly_max = max(0, min(ly) - self.MARGIN), min(h, max(ly) + self.MARGIN)
                lx_min, lx_max = max(0, min(lx) - self.MARGIN), min(w, max(lx) + self.MARGIN)
                left_eye_crop = gray[ly_min:ly_max, lx_min:lx_max]
                
                #Crop the right eye area
                rx = [int(landmarks[i].x * w) for i in RIGHT_EYE]
                ry = [int(landmarks[i].y * h) for i in RIGHT_EYE]
                ry_min, ry_max = max(0, min(ry) - self.MARGIN), min(h, max(ry) + self.MARGIN)
                rx_min, rx_max = max(0, min(rx) - self.MARGIN), min(w, max(rx) + self.MARGIN)
                right_eye_crop = gray[ry_min:ry_max, rx_min:rx_max]  


                #Verify that the cropped eye images are not empty before making predictions. If either eye crop is empty, the eye status will be set to 'missing'.
                if left_eye_crop.size > 0 and right_eye_crop.size > 0:
                    left_status, l_conf = self.predict_eye(left_eye_crop)
                    right_status, r_conf = self.predict_eye(right_eye_crop)
                    
                    #If any one eye is detected as sleepy, the overall state is considered sleepy.
                    eye_status = 'sleepy' if left_status == 'sleepy' or right_status == 'sleepy' else 'awake'
                else:
                    eye_status = 'missing'

        #Update the count of consecutive closed/missing eye frames based on the current eye status. If the eye status is 'sleepy' or 'missing', the count increases, otherwise it decreases. An upper limit is set for the count to prevent it from becoming too large.
        if eye_status == 'sleepy' or eye_status == 'missing':
            self.closed_count = min(self.closed_count + 1, CLOSED_LIMIT + 15)
        else:
            self.closed_count = max(0, self.closed_count - 2)

        #Reaching the eye-closing threshold triggers an alarm.
        if self.closed_count >= CLOSED_LIMIT:
            if not self.alert_active:
                self.alert_start_time = time.time()
            self.alert_active = True 

        #Only when the alarm has been active for more than the set time (3 seconds) and the current eye-closed count has reached zero, will the alarm close
        if self.alert_active:
            time_passed = time.time() - self.alert_start_time
            if time_passed > self.ALERT_DURATION and self.closed_count == 0:
                self.alert_active = False

        #Draw a black background box in the upper left corner to display text.
        cv2.rectangle(frame, (0, 0), (350, 90), (0, 0, 0), -1)

        
        #Display current eye status (green for alertness, orange for drowsiness, and red for missing face).
        if eye_status == "awake":
            status_color = (0, 255, 0) 
            status_text  = 'STATUS: AWAKE'    
        elif eye_status == 'sleepy':
            status_color = (0, 165, 255)
            status_text  = 'STATUS: SLEEPY'
        else:
            status_color = (0, 0, 255)
            status_text  = 'STATUS: MISSING'

        #Put text on the frame
        cv2.putText(frame, status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, status_color, 2)

        #Displays the cumulative progress of dangerous frames.
        cv2.putText(frame, f'DANGER FRAMES: {self.closed_count}/{CLOSED_LIMIT}',
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

        #Full-screen turns red and warning text appears when in alarm mode
        if self.alert_active:

            overlay = np.zeros_like(frame)
            #Draw a semi-transparent red mask over the entire screen to create a strong visual alert effect when the alarm is active.
            overlay[:] = (0, 0, 255) 
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

            #If alarm is already active another alarm will not sound again to prevent overlap
            if not any(t.name == 'beep' for t in threading.enumerate()):
                t = threading.Thread(target=play_beep, name='beep', daemon=True)
                t.start()
            if eye_status != 'missing':

                #Warning text is displayed in the center of the screen.
                cv2.putText(frame, '⚠ DROWSY ALERT!',
                        (frame.shape[1]//2 - 180, frame.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (255, 255, 255), 3)
                cv2.putText(frame, 'Please take a rest!',
                        (frame.shape[1]//2 - 150, frame.shape[0]//2 + 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
            else:

                #If the face is missing, a different warning message is displayed
                cv2.putText(frame, '⚠ Face Missing!',
                        (frame.shape[1]//2 - 180, frame.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (255, 255, 255), 3)
                cv2.putText(frame, 'Dangerous!',
                        (frame.shape[1]//2 - 150, frame.shape[0]//2 + 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
                
        #Display window in GUI
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        return imgtk
    
            
    #Release resources (close camera) and exit        
    def release(self):
        if self.cap:
            self.cap.release()
        
