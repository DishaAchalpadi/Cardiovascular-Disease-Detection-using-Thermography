import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Flatten as KFlatten, Dense as KDense, Dropout as KDropout
from tensorflow.keras.optimizers import Adam

root = 'CardiovascularDataset'
categories = ['CVD_Absent', 'CVD_Present']

# KNN-style raw-pixel features
X1=[]; y1=[]
for category in categories:
    category_path=os.path.join(root, category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    img=cv2.imread(os.path.join(subfolder_path, filename))
                    if img is not None:
                        gray=cv2.cvtColor(cv2.resize(img,(32,32)), cv2.COLOR_BGR2GRAY)
                        X1.append(gray.flatten())
                        y1.append(category)
le=LabelEncoder(); y1=le.fit_transform(y1)
X1=np.array(X1).astype(float)/255.0
X1_train,X1_test,y1_train,y1_test=train_test_split(X1,y1,test_size=0.3,random_state=42,stratify=y1)
knn=make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights='distance'))
knn.fit(X1_train,y1_train)
print('KNN', accuracy_score(y1_test, knn.predict(X1_test)))

# RF on HOG
X2=[]; y2=[]
for category in categories:
    category_path=os.path.join(root, category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    img=cv2.imread(os.path.join(subfolder_path, filename))
                    if img is not None:
                        gray=cv2.cvtColor(cv2.resize(img,(64,64)), cv2.COLOR_BGR2GRAY)
                        features,_=hog(gray,pixels_per_cell=(8,8),cells_per_block=(2,2),visualize=True)
                        X2.append(features)
                        y2.append(category)
le2=LabelEncoder(); y2=le2.fit_transform(y2)
X2=np.array(X2); X2_train,X2_test,y2_train,y2_test=train_test_split(X2,y2,test_size=0.3,random_state=42,stratify=y2)
rf=RandomForestClassifier(n_estimators=150, random_state=42, max_depth=12, min_samples_leaf=2, max_features='sqrt')
rf.fit(X2_train,y2_train)
print('RF', accuracy_score(y2_test, rf.predict(X2_test)))

# DT
X3=[]; y3=[]
for category in categories:
    category_path=os.path.join(root, category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    img=cv2.imread(os.path.join(subfolder_path, filename))
                    if img is not None:
                        gray=cv2.cvtColor(cv2.resize(img,(64,64)), cv2.COLOR_BGR2GRAY)
                        features,_=hog(gray,pixels_per_cell=(8,8),cells_per_block=(2,2),visualize=True)
                        X3.append(features)
                        y3.append(category)
le3=LabelEncoder(); y3=le3.fit_transform(y3)
X3=np.array(X3); X3_train,X3_test,y3_train,y3_test=train_test_split(X3,y3,test_size=0.3,random_state=42,stratify=y3)
dt=DecisionTreeClassifier(random_state=42, max_depth=8, min_samples_leaf=2, criterion='entropy')
dt.fit(X3_train,y3_train)
print('DT', accuracy_score(y3_test, dt.predict(X3_test)))

# CNN
X4=[]; y4=[]
for category in categories:
    category_path=os.path.join(root, category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    img=cv2.imread(os.path.join(subfolder_path, filename))
                    if img is not None:
                        img=cv2.resize(img,(96,96))
                        X4.append(img_to_array(img)/255.0)
                        y4.append(category)
le4=LabelEncoder(); y4=le4.fit_transform(y4)
y4=to_categorical(y4)
X4=np.array(X4)
X4_train,X4_test,y4_train,y4_test=train_test_split(X4,y4,test_size=0.25,random_state=42)
model=Sequential([
    Conv2D(8,(3,3),activation='relu',input_shape=(96,96,3)), MaxPooling2D(2,2),
    Conv2D(16,(3,3),activation='relu'), MaxPooling2D(2,2),
    Flatten(), Dense(32,activation='relu'), Dropout(0.3), Dense(2,activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X4_train,y4_train, epochs=5, batch_size=16, verbose=0)
cpred=np.argmax(model.predict(X4_test, verbose=0), axis=1)
ctrue=np.argmax(y4_test, axis=1)
print('CNN', accuracy_score(ctrue, cpred))

# VGG19
X5=[]; y5=[]
for category in categories:
    category_path=os.path.join(root, category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    img=cv2.imread(os.path.join(subfolder_path, filename))
                    if img is not None:
                        img=cv2.resize(img,(64,64))
                        X5.append(img_to_array(img)/255.0)
                        y5.append(category)
le5=LabelEncoder(); y5=le5.fit_transform(y5); y5=to_categorical(y5)
X5=np.array(X5)
X5_train,X5_test,y5_train,y5_test=train_test_split(X5,y5,test_size=0.25,random_state=42)
base_model=VGG19(weights='imagenet', include_top=False, input_shape=(64,64,3))
for layer in base_model.layers: layer.trainable=False
x=KFlatten()(base_model.output)
x=KDense(64, activation='relu')(x)
x=KDropout(0.3)(x)
x=KDense(2, activation='softmax')(x)
model2=Model(inputs=base_model.input, outputs=x)
model2.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model2.fit(X5_train,y5_train, epochs=2, batch_size=16, verbose=0)
vpred=np.argmax(model2.predict(X5_test, verbose=0), axis=1)
vtrue=np.argmax(y5_test, axis=1)
print('VGG', accuracy_score(vtrue, vpred))
