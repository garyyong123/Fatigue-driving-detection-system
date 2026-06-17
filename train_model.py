import tensorflow as tf
import keras
import numpy as np
import matplotlib.pyplot as plt
import os

def start_train_process():

    DATASET_PATH = 'data' # Data folder 
    MODEL_SAVE_PATH = 'model/eye_model.keras' # Save the model after train

    #Images will be resized to 24×24 pixels. Training runs in batches of 32 images, for a maximum of 10 rounds (epochs).
    IMG_SIZE = (24, 24)
    BATCH_SIZE = 32 
    EPOCHS = 10

    #Check whether the data folder exists or not
    if not os.path.exists(DATASET_PATH):
        print("Error: Unable to find data folder.")
        return

    #Data augmentation used only for training data
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(

        #let pixel value to 0-1 to prevent overflow
        rescale=1./255,

        #Randomly rotate (maximium 20 degrees), zoom (up to 20%), and change brightness (up to 20%)of the training images to increase data diversity
        rotation_range=20,
        zoom_range=0.2,
        brightness_range=[0.8,1.2]
    )
    
    #Data used for testing is only rescaled since non-modified images helps with proper evaluation
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255
    )
    
    #load training set data from directory
    train_data = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'train'),   
        target_size=IMG_SIZE,                 
        color_mode='grayscale', #Since only eye shape matters, we convert images to grayscale to reduce computational load.           
        classes=['awake', 'sleepy'], #Specify the labels and their order
        class_mode='categorical', # The category label type is one-hot encoded, meaning awake is [1, 0] and sleepy is [0, 1]         
        batch_size=BATCH_SIZE,
        shuffle=True, #Shuffle data set                   
    )


    #Load validation set data from directory (already given from dataset), which will be used after every epoch
    #to monitor whether the model is actually learning or just memorizing the training data (overfitting)
    val_data = test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'val'),
        target_size=IMG_SIZE,
        color_mode='grayscale',
        classes=['awake', 'sleepy'],
        class_mode='categorical',
        batch_size=BATCH_SIZE,
        shuffle=False
    )


    #Load testing set data from directory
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

    #Building Convolutional Neural Network(CNN) model architecture
    #Sequential model means the layers are stacked in order, where the output of one layer is the input of the next layer
    model = keras.Sequential([

        #The input layer defines the shape of the input data, which is 24x24 pixels with 1 color channel (grayscale)
        keras.Input(shape=(24, 24, 1)),

        #first layer uses 32 filters of size 3x3 to find basic features of the eye images, such as edges and corners.
        #if filter detects a feature, it will output a high value, otherwise low value.
        #relu converts all values below 0 to 0, and keeps all values above 0 unchanged, which helps the model learn complex patterns.
        #he_normal sets the starting weights of the filters in a way that helps the model learn faster and more effectively.
        keras.layers.Conv2D(32, (3,3), activation='relu', kernel_initializer='he_normal'),

        #After the first layer, the output can be quite varied, and some values can be very high or very low, which can make training unstable.
        #Batch normalization normalizes the output of the convolutional layer, which helps stabilize and speed up the training process by keeping the output values in a reasonable range.
        keras.layers.BatchNormalization(),

        #Shrinks the feature maps from the convolutional layer by taking the maximum value (most notable features) in each 2x2 block, which helps reduce computational load
        keras.layers.MaxPooling2D(2, 2),

        #Second convolutional layer to extract more specific features. Similar to the first layer.
        keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal'),
        keras.layers.BatchNormalization(), 
        keras.layers.MaxPooling2D(2, 2),

        #Flattens the multi dimensional feature map into a one dimensional vector so only one output value per feature is left
        keras.layers.Flatten(),

        #Combine all the detected features to make the final prediction. 128 neurons are used to learn complex combinations of features
        #Some neurons may rely on another to make a prediction. Dropout forces the model to learn independently by diconnecting 50% of the neurons randomly during training.
        keras.layers.Dense(128, activation='relu'), # 128 neurons fully connected to the flattened features 
        keras.layers.Dropout(0.5),
    
        # Two nodes are left to output the probability of each class (awake or sleepy). 
        #Both probabilities will add up to 1, and the class with higher probability will be the model's prediction.
        keras.layers.Dense(2, activation='softmax') 
    ])

    #printing model architecture and parameter count
    model.summary() 

    #If validation accuracy does not improve for 4 consecutive epochs, training will stop early and restore best weights found
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_accuracy',     
        patience=4,                 
        restore_best_weights=True   
    )
    #If validation loss does not improve for 2 consecutive epochs, reduce 50% learning rate so the model can fine tune the weights with smaller steps to find a better solution. The learning rate will not be reduced below 0.00001 to prevent it from becoming too small and stopping learning.
    reduce_lrate = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=2, 
        min_lr=0.00001,
        verbose=1
    )

    #Compile the model, meaning define how it will be trained, configure the optimizer and loss function
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'] #Display accuracy during training and testing
    )

    print("\nSTARTING TRAINING...")
    # Execute model training
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[early_stop, reduce_lrate]
    )

    print("\nTESTING MODEL...")
    # Test model using testing data set
    test_loss, test_acc = model.evaluate(test_data)
    print(f"\nTEST ACCURACY: {test_acc:.4f}")
    print(f"TEST LOSS: {test_loss:.4f}")

    #After training, save model to directory
    os.makedirs('model', exist_ok=True) 
    model.save(MODEL_SAVE_PATH)
    print(f"\nMODEL SAVED TO {MODEL_SAVE_PATH}")


    #Create and save a plot to visualize the change of accuracy and loss during training.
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
    print("plot of training saved to: model/training_history.png")
 

if __name__ == '__main__':
    start_train_process()
