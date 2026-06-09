import tensorflow as tf
import keras
import numpy as np
import matplotlib.pyplot as plt
import os

def start_train_process():
    #train data config
    DATASET_PATH = 'data' # data folder 
    MODEL_SAVE_PATH = 'model/eye_model.keras' # save the model after train
    IMG_SIZE = (24, 24) # resampling size image
    BATCH_SIZE = 32 
    EPOCHS = 10 # train time

    #check the data folder exists or not
    if not os.path.exists(DATASET_PATH):
        print("FILE DOESN'T EXIST")
        return

    #train data augentation (only in train data)
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255, #let pixel value to 0-1
        rotation_range=20, #random rotation(max degree is 20)
        zoom_range=0.2, # random zoom in or zoom out (range is 20%)
        brightness_range=[0.8,1.2] #random change the brightness (range is 20%)
    )
    
    #test data and validation data only need rescale the pixel no need augmentation
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255
    )
    
    #load training set data from directory
    train_data = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'train'),   
        target_size=IMG_SIZE,                 
        color_mode='grayscale', #convert to grayscale to reduce computational load.           
        classes=['awake', 'sleepy'],          
        class_mode='categorical', # the category label type is one-hot encoded            
        batch_size=BATCH_SIZE,                
        shuffle=True, #shuffle data set                   
    )
    #load validation set data from directory
    val_data = test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'val'),
        target_size=IMG_SIZE,
        color_mode='grayscale',
        classes=['awake', 'sleepy'],
        class_mode='categorical',
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    #load testing set data from directory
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

    #building Convolutional Neural Network(CNN) model architecture
    model = keras.Sequential([
        keras.Input(shape=(24, 24, 1)),
        #first convolutional layer to extracting basic features such as edges
        keras.layers.Conv2D(32, (3,3), activation='relu', kernel_initializer='he_normal'),
        keras.layers.BatchNormalization(), #batch normalization accelerates convergence speed.
        keras.layers.MaxPooling2D(2, 2),#max pooling layer reduces dimension

        #second convolutional layer to extracting more specific features
        keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal'),
        keras.layers.BatchNormalization(), 
        keras.layers.MaxPooling2D(2, 2),

        #flattens a multi dimensional feature map into a one dimensional vector
        keras.layers.Flatten(),

        keras.layers.Dense(128, activation='relu'), # 128 neurons fully connected to the flattened features 
        keras.layers.Dropout(0.5), #random disconnect 50% of neurons to prevent overfitting
    
        keras.layers.Dense(2, activation='softmax') # 2 nodes for 'awake' and 'sleepy' output probability distribution 
    ])

    #printing model architecture and parameter count
    model.summary() 

    #if validation accuracy no improve for 4 consecutive epochs, stop training and restore optimal weights
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_accuracy',     
        patience=4,                 
        restore_best_weights=True   
    )
    #if validation loss no improve for 2 consecutive epochs, reduce 50% learning rate  
    reduce_lrate = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=2, 
        min_lr=0.00001,
        verbose=1
    )
    #Compile the model, configure the optimizer and loss function
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\nSTART TRAINING...")
    # execute model training
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[early_stop, reduce_lrate]
    )

    print("\nTESTING MODEL...")
    #test model using testing data set
    test_loss, test_acc = model.evaluate(test_data)
    print(f"\nTEST ACCURACY: {test_acc:.4f}")
    print(f"TEST LOST: {test_loss:.4f}")

    #save model to directory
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
