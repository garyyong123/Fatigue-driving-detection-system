# Fatigue Detection System

This program is designed to detect fatigue in real life, which can be used for different situations. For example, when driving or studying. The program will sound an alarm when the user is detected to be sleepy or asleep.



## Dataset

The model in this project is trained from scratch using the **MRL Eye Dataset**, sourced from Kaggle. 

* **Dataset Link:** [MRL Eye Dataset](https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset/data)

The dataset contains thousands of images of human eyes under various lighting conditions, categorized into `awake` and `sleepy` (closed) states.



## Model Experiments

We trained and compared 6 different model architectures to find the best balance 
between accuracy and efficiency.

| # | Architecture | Params | Test Acc | Test Loss | Conclusion |
|---|-------------|--------|----------|-----------|------------|
| Model 1 | Lightweight (16→34) | 75,108 | 97.92% | 0.0539 | ❌ Underfitting: not enough filters to learn the features |
| Model 2 | Balanced (32→64) | 150,274 | 98.37% | 0.0444 | ✅ Best simple model, good accuracy without extra complexity |
| Model 3 | Heavy (64→128) | 337,026 | 98.29% | 0.0471 | ❌ Bigger is not always better, scored lower than Model 2 despite more parameters |
| Model 4 | Triple Conv (32→64→128) | 109,442 | 98.12% | 0.0509 | ❌ Too many pooling layers, image shrinks to 1×1 and loses information |
| Model 5 | Balanced + BatchNorm (32→64) | 150,658 | 98.34% | 0.0457 | ✅ Training became more stable after adding BatchNormalization |
| Model 6 | Balanced + BatchNorm + ReduceLR (32→64) | 150,658 | **98.56%** | **0.0398** | 🥇 Slightly better than Model 5, selected as final model |

### Final Model Selected: Model 6
- **Architecture**: Conv2D(32) → BatchNorm → MaxPool → Conv2D(64) → BatchNorm → MaxPool → Dense(128) → Dense(2)
- **Test Accuracy**: 98.56%
- **Test Loss**: 0.0398
- **Reason**: Highest accuracy and lowest loss among all models. BatchNormalization stabilizes training and ReduceLROnPlateau fine-tunes the learning rate automatically.

### Key Findings
- **Model 1**: Too lightweight, underfitting
- **Model 3**: More parameters did **not** improve accuracy (98.29% < 98.37%)
- **Model 4**: Triple convolution made the feature map too small (1×1 after pooling), losing critical spatial information
- **Model 5 vs Model 6**: Same architecture and same number of parameters. The small difference in accuracy (0.22%) is likely just random variation since we did not fix a random seed. ReduceLROnPlateau was never triggered during training, so both models behaved the same way.
- **Model 6**: Selected as final model due to marginally better metrics, and ReduceLROnPlateau provides a safety net if training runs longer



## How to Run

### 1. Prerequisites
Make sure you have **Python 3.11 or 3.12** installed, and also create a virtual environment(venv), along with the following required libraries:

#### Create the virtual environment:
```bash
python -m venv fatigue_env
```
#### Activate the virtual environment(Windows):
```bash
fatigue_env\Scripts\activate
```
#### Install dependencies:
```bash
pip install mediapipe==0.10.13 opencv-python tensorflow protobuf==4.25.3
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
│   ├── val/
│   │   ├── awake/
│   │   └── sleepy/
│   └── test/
│       ├── awake/
│       └── sleepy/
│
├── model/                 # Where the trained model is saved
│   └── eye_model.keras    
│
├── main.py                # The main entry point (CLI Menu)
├── camera.py              # Camera detection and logic module
└── train_model.py         # Neural network training module
```

### 3. How to Run
```bash
python main.py
```

### 4. During Detection
- A window will open showing the webcam feed
- **Blue box** = detected face
- **Green box** = detected eyes
- If drowsiness is detected for **30 consecutive frames**, an alarm will sound
- Press **Q** to exit detection
