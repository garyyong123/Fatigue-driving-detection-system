# Fatigue Detection System

The purpose of this program is used to detect fatigue in real life, which can be used for different situations. For example, when driving or studying. The program will sound an alarm when the user is detected to be sleepy or asleep.

---

## Dataset

The model in this project is trained from scratch using the **MRL Eye Dataset**, sourced from Kaggle. 

* **Dataset Link:** [MRL Eye Dataset on Kaggle](https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset/data)

The dataset contains thousands of images of human eyes under various lighting conditions, categorized into `awake` and `sleepy` (closed) states.

---

## How to Run

### 1. Prerequisites
Make sure you have **Python 3.11 or 3.12** installed, along with the following required libraries:
```bash
pip install tensorflow keras opencv-python numpy matplotlib
```


### 2. Project Structure
Ensure your project directory looks like this:

```text
Fatigue-driving-detection-system/
│
├── data/                  # Dataset folder (Must contain 'train', 'val', 'test')
│   ├── train/
│   │   ├── awake/
│   │   └── sleepy/
│   └── ...
│
├── model/                 # Where the trained model is saved
│   └── eye_model.keras    
│
├── main.py                # The main entry point (CLI Menu)
├── camera.py              # Camera detection and logic module
└── train_model.py         # Neural network training module
```
