import os
import json
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

TRAIN_DIR = "data/train"
VAL_DIR = "data/val"      
TEST_DIR = "data/test"
OUTPUT_MODEL = "models/fernet.h5"
LABELS_JSON = "models/labels.json"
IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 40
SEED = 42

os.makedirs(os.path.dirname(OUTPUT_MODEL), exist_ok=True)

train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2  
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='training',
    seed=SEED
)

val_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='validation',
    seed=SEED
)

test_datagen = ImageDataGenerator(rescale=1.0/255.0)
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    shuffle=False
)

idx2label = {v: k for k, v in train_generator.class_indices.items()}
with open(LABELS_JSON, 'w') as f:
    json.dump(idx2label, f, indent=2)
print("Saved label mapping:", idx2label)

labels_array = train_generator.classes
classes = np.unique(labels_array)
class_weights_list = compute_class_weight(class_weight='balanced', classes=classes, y=labels_array)
class_weights = dict(zip(classes, class_weights_list))

model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.25),

    Conv2D(64, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.3),

    Conv2D(128, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.3),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(len(classes), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    class_weight=class_weights
)

loss, acc = model.evaluate(test_generator)
print(f"Test accuracy: {acc:.4f}")

model.save(OUTPUT_MODEL)
print("Model saved to", OUTPUT_MODEL)
