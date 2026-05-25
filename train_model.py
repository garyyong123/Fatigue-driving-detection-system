import tensorflow as tf
import keras
import numpy as np
import matplotlib.pyplot as plt
import os

def start_train_process():
    DATASET_PATH = 'data'
    MODEL_SAVE_PATH = 'model/eye_model.keras'
    IMG_SIZE = (24, 24)
    BATCH_SIZE = 32
    EPOCHS = 10

    if not os.path.exists(DATASET_PATH):
        print("FILE DOESN'T EXIST")
        return

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        brightness_range=[0.8,1.2]
    )
    
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255
    )
    
    train_data = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'train'),   
        target_size=IMG_SIZE,                 
        color_mode='grayscale',               
        classes=['awake', 'sleepy'],          
        class_mode='categorical',             
        batch_size=BATCH_SIZE,                
        shuffle=True,                         
    )

    val_data = test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'val'),
        target_size=IMG_SIZE,
        color_mode='grayscale',
        classes=['awake', 'sleepy'],
        class_mode='categorical',
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    test_data = test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'test'),
        target_size=IMG_SIZE,
        color_mode='grayscale',
        classes=['awake', 'sleepy'],
        class_mode='categorical',
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print(f"\nTRAIN DATASET: {train_data.samples} PICTURE")
    print(f"VAL DATASET: {val_data.samples} PICTURE")
    print(f"TEST DATASET: {test_data.samples} PICTURE")
    print(f"CLASS: {train_data.class_indices}")

    print("\nBUILDING MODEL")

    model = keras.Sequential([
        keras.Input(shape=(24, 24, 1)),
        keras.layers.Conv2D(32, (3,3), activation='relu', kernel_initializer='he_normal'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D(2, 2),
    
        keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D(2, 2),

        keras.layers.Flatten(),
    
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.5),      
    
        keras.layers.Dense(2, activation='softmax')
    ])

    model.summary() 

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_accuracy',     
        patience=4,                 
        restore_best_weights=True   
    )

    reduce_lrate = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=2, 
        min_lr=0.00001,
        verbose=1
    )

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\nSTART TRAINING...")

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[early_stop, reduce_lrate]
    )

    print("\nTESTING MODEL...")
    test_loss, test_acc = model.evaluate(test_data)
    print(f"\nTEST ACCURACY: {test_acc:.4f}")
    print(f"TEST LOST: {test_loss:.4f}")

    os.makedirs('model', exist_ok=True) 
    model.save(MODEL_SAVE_PATH)
    print(f"\nMODEL SAVED TO {MODEL_SAVE_PATH}")

    plt.figure(figsize=(12, 4))
    

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train_accuracy')
    plt.plot(history.history['val_accuracy'], label='val_accuracy')
    plt.title('change of accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('accuracy')
    plt.legend()
    

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('change of loss')
    plt.xlabel('Epoch')
    plt.ylabel('loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('model/training_history.png')    
    print("plot of traning saved to: model/training_history.png")
 

if __name__ == '__main__':
    start_train_process()
