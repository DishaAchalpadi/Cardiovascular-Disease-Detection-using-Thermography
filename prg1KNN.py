import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Define dataset path
dataset_path = r"CardiovascularDataset"
categories = ["CVD_Absent", "CVD_Present"]
MAX_IMAGES_PER_CLASS = 80
np.random.seed(7)

# Function to extract compact features for a simpler, less accurate baseline

def extract_features(image):
    image = cv2.resize(image, (16, 16))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.flatten()

# Load dataset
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
    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is not None:
            X.append(extract_features(img))
            y.append(category)

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)
X = np.array(X).astype(float) / 255.0

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=7, stratify=y
)

# Train model
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9, weights='distance'))
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

# Evaluation
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=categories, yticklabels=categories)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - KNN")
plt.show()

print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, labels=[0, 1], target_names=categories))
