import os
import camera
import train_model
import ui

def check_model_exists():
    if os.path.exists('model/eye_model.keras'):
        return 'model/eye_model.keras'
    else:
        return None

def start_detection(model_path):
    print("\nStarting camera detection...")
    print("Press q to close detection.")
 
    camera.MODEL_PATH = model_path 
    camera.start_camera_detection()
 
def start_training():
    
    if not os.path.exists('data'):
        print("\nError: File not found.")
        print("Make sure the dataset path is correct: ")
        print("  data/train/awake/")
        print("  data/train/sleepy/")
        return
 
    print("\n🚀 Starting Training...")
    train_model.start_train_process()
    

def main():
    model_path = check_model_exists()
 
    if model_path:
        print(f"\nFound model: {model_path}")
    else:
        print("\nError: Model not found!")
        print("Please train the model first.")
 
    while True:
        ui.GUI()

if __name__ == '__main__':
    main()
