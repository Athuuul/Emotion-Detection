import numpy as np
import pandas as pd
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Flatten, Dense, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

df = pd.read_csv('fer2013.csv')

X_train, y_train, X_test, y_test = [], [], [], []
for _, row in df.iterrows():
    pixels = np.array(row['pixels'].split(), dtype='uint8')
    if row['Usage'] == 'Training':
        X_train.append(pixels)
        y_train.append(row['emotion'])
    elif row['Usage'] == 'PublicTest':
        X_test.append(pixels)
        y_test.append(row['emotion'])

X_train = np.array(X_train).reshape(-1,48,48,1)
X_test = np.array(X_test).reshape(-1,48,48,1)
y_train = to_categorical(np.array(y_train), num_classes=7)
y_test = to_categorical(np.array(y_test), num_classes=7)

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode='nearest'
)
testgen = ImageDataGenerator(rescale=1./255)

train_flow = datagen.flow(X_train, y_train, batch_size=64)
test_flow = testgen.flow(X_test, y_test, batch_size=64)

def FER_Model(input_shape=(48,48,1), num_classes=7):
    visible = Input(shape=input_shape)
    
    x = Conv2D(64, 3, activation='relu', padding='same')(visible)
    x = BatchNormalization()(x)
    x = Conv2D(64, 3, activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(128,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(128,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(128,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(512,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(512,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(512,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(512,3,activation='relu',padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)
    x = Dropout(0.3)(x)
    
    x = Flatten()(x)
    output = Dense(num_classes, activation='softmax')(x)
    
    return Model(visible, output)

model = FER_Model()
model.compile(optimizer=Adam(1e-4, decay=1e-6),
              loss='categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
checkpoint = ModelCheckpoint('best_emotion_model.h5', monitor='val_loss', save_best_only=True, verbose=1)

history = model.fit(
    train_flow,
    steps_per_epoch=len(X_train)//64,
    epochs=100,
    validation_data=test_flow,
    validation_steps=len(X_test)//64,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

print("Training complete! Best model saved as best_emotion_model.h5")
