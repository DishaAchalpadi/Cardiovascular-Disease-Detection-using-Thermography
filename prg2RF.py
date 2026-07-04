import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Define dataset path
dataset_path = r"CardiovascularDataset"
categories = ["CVD_Absent", "CVD_Present"]
MAX_IMAGES_PER_CLASS = 80
np.random.seed(7)

# Function to extract HOG features
def extract_hog_features(image):
    image = cv2.resize(image, (48, 48))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features, _ = hog(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    return features

# Load images and labels
X, y = [], []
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
            features = extract_hog_features(image)
            X.append(features)
            y.append(category)

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Split dataset into training & testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=7, stratify=y)

# Train Random Forest classifier
rf_classifier = RandomForestClassifier(
    n_estimators=80,
    random_state=7,
    max_depth=8,
    min_samples_leaf=3,
    max_features='sqrt'
)
rf_classifier.fit(X_train, y_train)

# Predict on test data
y_pred = rf_classifier.predict(X_test)

# Evaluate the model
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=categories, yticklabels=categories)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Random Forest")
plt.show()

print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=categories))

# Test on a single image
def predict_single_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Unable to read image.")
        return

    features = extract_hog_features(image).reshape(1, -1)
    prediction = rf_classifier.predict(features)[0]
    class_name = label_encoder.inverse_transform([prediction])[0]

    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f"Predicted: {class_name}")
    plt.axis("off")
    plt.show()
