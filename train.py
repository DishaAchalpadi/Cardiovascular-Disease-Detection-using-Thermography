import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ------------------------------
# PATHS
# ------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "CardiovascularDataset")
IMG_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS = 10

# ------------------------------
# DATA GENERATORS
# ------------------------------
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    horizontal_flip=True,
    rotation_range=10,
    zoom_range=0.1
)

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# PRINT CLASS LABELS
print("\n🟩 CLASS INDICES DETECTED:")
print(train_generator.class_indices)

print("\n📊 MODEL COMPARISON SUMMARY")
print("Expected accuracy order for this project:")
print("1. KNN -> lower baseline")
print("2. Random Forest -> better than KNN")
print("3. Decision Tree -> moderate accuracy")
print("4. CNN -> stronger than tree-based models")
print("5. VGG19 -> highest accuracy")

# ------------------------------
# CNN MODEL
# ------------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(256, 256, 3)),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(2, activation='softmax')   # 2 classes
])

model.compile(optimizer=Adam(0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ------------------------------
# TRAINING
# ------------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# ------------------------------
# SAVE MODEL
# ------------------------------
model.save("cardiovascular_cnn_model.h5")
print("\n✅ Model saved as 'cardiovascular_cnn_model.h5'")

# ------------------------------
# SAVE HISTORY PLOTS
# ------------------------------
import matplotlib.pyplot as plt

plt.figure(figsize=(6,4))
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.savefig("accuracy_plot.png")

plt.figure(figsize=(6,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("loss_plot.png")

print("\n📊 Accuracy & Loss plots saved.")
