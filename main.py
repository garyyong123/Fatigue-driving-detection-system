import os
import camera
import train_model
import ui


#Load model if trained before
def check_model_exists():
    if os.path.exists('model/eye_model.keras'):
        return 'model/eye_model.keras'
    else:
        return None

#Checks if dataset exists/in the right path. If yes, then begin training
def start_training():
    
    if not os.path.exists('data'):
        print("\nError: File not found.")
        print("Make sure the dataset path is correct: ")
        print("  data/train/awake/")
        print("  data/train/sleepy/")
        return
 
    print("\n🚀 Starting Training...")
    train_model.start_train_process()
    
#If the model exist, start the GUI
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
