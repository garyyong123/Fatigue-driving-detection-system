import os
import sys
import camera
import train_model


def check_model_exists():
    if os.path.exists('model/eye_model.keras'):
        return 'model/eye_model.keras'
    else:
        return None
 

def print_banner():
    print("=" * 50)
    print("   Fatigue Driving Detection System")
    print("=" * 50)

def print_menu():
    
    print("  1. START DETECT")
    print("  2. TRAIN MODEL")
    print("  3. EXITS")
    print("-" * 30)

def start_detection(model_path):
    print("\n🚀 Start camera detection...")
    print("Press q to close detection")
 
    camera.MODEL_PATH = model_path 
    camera.start_camera_detection()
 
def start_training():
    
    if not os.path.exists('data'):
        print("\n❌ Can't found the file")
        print("make sure the dataset path is correct: ")
        print("  data/train/awake/")
        print("  data/train/sleepy/")
        return
 
    print("\n🚀 Start Training...")
    train_model.start_train_process()
    

def main():
    print_banner()
 
    model_path = check_model_exists()
 
    if model_path:
        print(f"\n✅ found model: {model_path}")
    else:
        print("\n⚠️  can't found model!")
        print("please select 2 to train model first")
 
    while True:
        print_menu()
 
        choice = input("Please enter (1/2/3): ").strip()
 
        if choice == '1':
            if not model_path:
                print("\n❌ No model found. Please train the model first! (Option 2)）")
            else:
                start_detection(model_path)
 
        elif choice == '2':
            confirm = input("\nAre you sure you want to start training? This will take a considerable amount of time (y/n):").strip().lower()
            if confirm == 'y':
                start_training()
                model_path = check_model_exists()
                if model_path:
                    print(f"\n✅ Model training complete: {model_path}")
            else:
                print("training cancelled")
 
        elif choice == '3':
            print("\n👋 Bye!")
            sys.exit(0)
 
        else:
            print("\n❌ Invalid option. Please enter 1, 2, or 3.")

if __name__ == '__main__':
    main()