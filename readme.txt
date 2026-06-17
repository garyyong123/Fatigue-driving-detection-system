README
	The Fatigue Detection System is designed to detect fatigue in real life, such as while studying. 
	The program will sound an alarm when the user is detected to be sleepy or asleep.
	
	The model in this project is trained from scratch using the MRL Eye Dataset, sourced from Kaggle. 
	Dataset Link: [MRL Eye Dataset](https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset/data)
	The dataset contains thousands of images of human eyes under various lighting conditions, categorized into `awake` and `sleepy` (closed) states.
	
REQUIREMENTS
	(1) Make sure you have Python 3.11 or 3.12 installed, as well as:
		Create a virtual environment:
			python -3.12 -m venv fatigue_env
		Activate the virtual environment:
			fatigue_env\Scripts\activate
		Install dependencies:
			pip install mediapipe==0.10.13 opencv-python tensorflow protobuf==4.25.3
			
	(2) Ensure your project directory looks like this:
		Fatigue-driving-detection-system/
			data/				#Dataset folder (can be downloaded from the link above)
				train/
					awake/
					sleepy/
				val/
					awake/
					sleepy/
				test/
					awake/
					sleepy/
			model/				#Where the trained model is saved
				eye_model.keras
			main.py
			camera.py
			train_model.py
			ui.py
			eye.gif				#Asset

HOW TO RUN
	python main.py
	
HOW TO USE
	(1)Start Detection:
		A window will open showing the webcam feed.
		If drowsiness is detected for 15 consecutive frames (danger frames), an alarm will sound.
		The alarm will only shut off when the danger frames decrease to 0.
		Press Q to close detection.
	(2)Train Model:
		This is required before starting the detection process.
		The process may take 30 minutes to an hour depending on the user's computer.
		The trained model will be saved as eye_model.keras
	(3)Exit:
		Closes the program.