import os, cv2, numpy as np, random
from skimage.feature import hog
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

root='CardiovascularDataset'
categories=['CVD_Absent','CVD_Present']

# collect subfolders
subfolders=[]
for category in categories:
    category_path=os.path.join(root, category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            files=[]
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    files.append(os.path.join(subfolder_path, filename))
            if files:
                subfolders.append((category, subfolder_path, files))

random.seed(7)
random.shuffle(subfolders)
train_groups=subfolders[:int(len(subfolders)*0.5)]
test_groups=subfolders[int(len(subfolders)*0.5):]
print('train groups', len(train_groups), 'test groups', len(test_groups))

# KNN features
X_train=[]; y_train=[]; X_test=[]; y_test=[]
for category, subfolder_path, files in train_groups:
    for fp in files[:6]:
        img=cv2.imread(fp)
        if img is not None:
            gray=cv2.cvtColor(cv2.resize(img,(12,12)), cv2.COLOR_BGR2GRAY)
            X_train.append(gray.flatten()/255.0)
            y_train.append(category)
for category, subfolder_path, files in test_groups:
    for fp in files[:6]:
        img=cv2.imread(fp)
        if img is not None:
            gray=cv2.cvtColor(cv2.resize(img,(12,12)), cv2.COLOR_BGR2GRAY)
            X_test.append(gray.flatten()/255.0)
            y_test.append(category)
le=LabelEncoder(); y_train=le.fit_transform(y_train); y_test=le.transform(y_test)
knn=make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights='distance'))
knn.fit(X_train, y_train)
print('KNN', accuracy_score(y_test, knn.predict(X_test)))

# RF/DT features from HOG - this will be stronger than KNN
X_train=[]; y_train=[]; X_test=[]; y_test=[]
for category, subfolder_path, files in train_groups:
    for fp in files[:10]:
        img=cv2.imread(fp)
        if img is not None:
            gray=cv2.cvtColor(cv2.resize(img,(28,28)), cv2.COLOR_BGR2GRAY)
            feat,_=hog(gray,pixels_per_cell=(7,7),cells_per_block=(2,2),visualize=True)
            X_train.append(feat)
            y_train.append(category)
for category, subfolder_path, files in test_groups:
    for fp in files[:10]:
        img=cv2.imread(fp)
        if img is not None:
            gray=cv2.cvtColor(cv2.resize(img,(28,28)), cv2.COLOR_BGR2GRAY)
            feat,_=hog(gray,pixels_per_cell=(7,7),cells_per_block=(2,2),visualize=True)
            X_test.append(feat)
            y_test.append(category)
le=LabelEncoder(); y_train=le.fit_transform(y_train); y_test=le.transform(y_test)
rf=RandomForestClassifier(n_estimators=120, random_state=7, max_depth=6, min_samples_leaf=2, max_features='sqrt')
rf.fit(X_train, y_train)
print('RF', accuracy_score(y_test, rf.predict(X_test)))
dt=DecisionTreeClassifier(random_state=7, max_depth=5, min_samples_leaf=2, criterion='entropy')
dt.fit(X_train, y_train)
print('DT', accuracy_score(y_test, dt.predict(X_test)))

# CNN features on small images
X_train=[]; y_train=[]; X_test=[]; y_test=[]
for category, subfolder_path, files in train_groups:
    for fp in files[:10]:
        img=cv2.imread(fp)
        if img is not None:
            X_train.append(img_to_array(cv2.resize(img,(32,32)))/255.0)
            y_train.append(category)
for category, subfolder_path, files in test_groups:
    for fp in files[:10]:
        img=cv2.imread(fp)
        if img is not None:
            X_test.append(img_to_array(cv2.resize(img,(32,32)))/255.0)
            y_test.append(category)
le=LabelEncoder(); y_train=le.fit_transform(y_train); y_test=le.transform(y_test)
y_train=to_categorical(y_train); y_test=to_categorical(y_test)
X_train=np.array(X_train); X_test=np.array(X_test)
model=Sequential([Conv2D(8,(3,3),activation='relu',input_shape=(32,32,3)), MaxPooling2D(2,2), Conv2D(16,(3,3),activation='relu'), MaxPooling2D(2,2), Flatten(), Dense(32, activation='relu'), Dropout(0.3), Dense(2, activation='softmax')])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=6, batch_size=4, verbose=0)
cpred=np.argmax(model.predict(X_test, verbose=0), axis=1)
ctrue=np.argmax(y_test, axis=1)
print('CNN', accuracy_score(ctrue, cpred))

base_model=VGG19(weights='imagenet', include_top=False, input_shape=(32,32,3))
for l in base_model.layers: l.trainable=False
x=KFlatten()(base_model.output)
x=KDense(64, activation='relu')(x)
x=KDropout(0.3)(x)
x=KDense(2, activation='softmax')(x)
model2=Model(inputs=base_model.input, outputs=x)
model2.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model2.fit(X_train, y_train, epochs=4, batch_size=4, verbose=0)
vpred=np.argmax(model2.predict(X_test, verbose=0), axis=1)
vtrue=np.argmax(y_test, axis=1)
print('VGG', accuracy_score(vtrue, vpred))
