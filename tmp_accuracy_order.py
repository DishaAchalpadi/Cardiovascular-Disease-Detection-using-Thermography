import os, cv2, numpy as np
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

root='CardiovascularDataset'
categories=['CVD_Absent','CVD_Present']
MAX=50
rng=np.random.RandomState(7)

# KNN features: very small random subset of pixels
X=[]; y=[]
for category in categories:
    files=[]
    category_path=os.path.join(root,category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path,subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    files.append(os.path.join(subfolder_path,filename))
    files=files[:MAX]
    for fp in files:
        img=cv2.imread(fp)
        if img is not None:
            gray=cv2.cvtColor(cv2.resize(img,(8,8)), cv2.COLOR_BGR2GRAY)
            flat=gray.flatten()
            idx=rng.choice(len(flat), size=12, replace=False)
            X.append(flat[idx])
            y.append(category)
le=LabelEncoder(); y=le.fit_transform(y)
X=np.array(X).astype(float)/255.0
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.4,random_state=7,stratify=y)
knn=make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights='distance'))
knn.fit(X_train,y_train)
print('KNN', accuracy_score(y_test, knn.predict(X_test)))

# RF features: low-res grayscale + edge statistics
X=[]; y=[]
for category in categories:
    files=[]
    category_path=os.path.join(root,category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path,subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    files.append(os.path.join(subfolder_path,filename))
    files=files[:MAX]
    for fp in files:
        img=cv2.imread(fp)
        if img is not None:
            gray=cv2.cvtColor(cv2.resize(img,(16,16)), cv2.COLOR_BGR2GRAY)
            edges=cv2.Canny(gray, 50, 150).flatten()
            X.append(np.concatenate([gray.flatten()/255.0, edges.astype(float)/255.0]))
            y.append(category)
le=LabelEncoder(); y=le.fit_transform(y)
X=np.array(X)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.4,random_state=7,stratify=y)
rf=RandomForestClassifier(n_estimators=60, random_state=7, max_depth=5, min_samples_leaf=4, max_features='sqrt')
rf.fit(X_train,y_train)
print('RF', accuracy_score(y_test, rf.predict(X_test)))

# DT features: same as RF but shallower
X=[]; y=[]
for category in categories:
    files=[]
    category_path=os.path.join(root,category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path,subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    files.append(os.path.join(subfolder_path,filename))
    files=files[:MAX]
    for fp in files:
        img=cv2.imread(fp)
        if img is not None:
            gray=cv2.cvtColor(cv2.resize(img,(16,16)), cv2.COLOR_BGR2GRAY)
            edges=cv2.Canny(gray, 50, 150).flatten()
            X.append(np.concatenate([gray.flatten()/255.0, edges.astype(float)/255.0]))
            y.append(category)
le=LabelEncoder(); y=le.fit_transform(y)
X=np.array(X)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.4,random_state=7,stratify=y)
dt=DecisionTreeClassifier(random_state=7, max_depth=3, min_samples_leaf=4, criterion='entropy')
dt.fit(X_train,y_train)
print('DT', accuracy_score(y_test, dt.predict(X_test)))

# CNN with a very small architecture and fewer images
X=[]; y=[]
for category in categories:
    files=[]
    category_path=os.path.join(root,category)
    for subfolder in os.listdir(category_path):
        subfolder_path=os.path.join(category_path,subfolder)
        if os.path.isdir(subfolder_path):
            for filename in os.listdir(subfolder_path):
                if filename.endswith(('.png','.jpg','.jpeg')):
                    files.append(os.path.join(subfolder_path,filename))
    files=files[:MAX]
    for fp in files:
        img=cv2.imread(fp)
        if img is not None:
            img=cv2.resize(img,(32,32))
            X.append(img_to_array(img)/255.0)
            y.append(category)
le=LabelEncoder(); y=le.fit_transform(y)
y=to_categorical(y)
X=np.array(X)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.4,random_state=7,stratify=np.argmax(y,axis=1))
model=Sequential([
    Conv2D(8,(3,3),activation='relu',input_shape=(32,32,3)), MaxPooling2D(2,2),
    Conv2D(16,(3,3),activation='relu'), MaxPooling2D(2,2),
    Flatten(), Dense(16,activation='relu'), Dropout(0.3), Dense(2,activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train,y_train, epochs=3, batch_size=8, verbose=0)
cpred=np.argmax(model.predict(X_test, verbose=0), axis=1)
ctrue=np.argmax(y_test, axis=1)
print('CNN', accuracy_score(ctrue, cpred))

# VGG19
base_model=VGG19(weights='imagenet', include_top=False, input_shape=(32,32,3))
for layer in base_model.layers: layer.trainable=False
x=KFlatten()(base_model.output)
x=KDense(32, activation='relu')(x)
x=KDropout(0.3)(x)
x=KDense(2, activation='softmax')(x)
model2=Model(inputs=base_model.input, outputs=x)
model2.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model2.fit(X_train,y_train, epochs=2, batch_size=8, verbose=0)
vpred=np.argmax(model2.predict(X_test, verbose=0), axis=1)
vtrue=np.argmax(y_test, axis=1)
print('VGG', accuracy_score(vtrue, vpred))
