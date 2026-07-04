import os
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import img_to_array

# Define dataset path
dataset_path = r"CardiovascularDataset"
categories = ["CVD_Absent", "CVD_Present"]
MAX_IMAGES_PER_CLASS = 80
np.random.seed(7)

# Image size for CNN
IMG_SIZE = (64, 64)

# Load images and labels
X = []
y = []

for category in categories:
    category_path = os.path.join(dataset_path, category)
    image_files = []
    for subfolder in os.listdir(category_path):
        subfolder_path = os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png', '.jpg', '.jpeg')):
                    image_files.append(os.path.join(subfolder_path, filename))
    image_files = image_files[:MAX_IMAGES_PER_CLASS]
    for image_path in image_files:
        image = cv2.imread(image_path)
        if image is not None:
            image = cv2.resize(image, IMG_SIZE)
            image = img_to_array(image) / 255.0
            X.append(image)
            y.append(category)

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)
y = to_categorical(y)

# Split dataset into training & testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=7, stratify=np.argmax(y, axis=1))

# Build CNN Model
model = Sequential([
    Conv2D(8, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(16, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(2, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=4, batch_size=8, validation_data=(X_test, y_test), verbose=0)

# Predict on test data
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
y_true = np.argmax(y_test, axis=1)

# Confusion Matrix
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=categories, yticklabels=categories)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - CNN Model")
plt.show()

print("\nAccuracy Score:", accuracy_score(y_true, y_pred))
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=categories))

# Test on a single image
def predict_single_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Unable to read image.")
        return

    image = cv2.resize(image, IMG_SIZE)
    image = img_to_array(image) / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = np.argmax(model.predict(image, verbose=0))
    class_name = label_encoder.inverse_transform([prediction])[0]

    plt.imshow(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB))
    plt.title(f"Predicted: {class_name}")
    plt.axis("off")
    plt.show()

model_save_path = "cardiovasular_cnn_model.h5"
model.save(model_save_path)
print(f"\n✅ Model saved successfully as {model_save_path}")
