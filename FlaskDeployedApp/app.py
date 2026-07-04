import os
from flask import Flask, redirect, render_template, request
from PIL import Image
import torchvision.transforms.functional as TF
import CNN
import numpy as np
import torch
import pandas as pd
import cv2
#from scipy import sum, average
from matplotlib.pyplot import imread

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
#import streamlit as st
import tensorflow as tf
from PIL import Image




#icon = Image.open("app/img/mdc.png")
"""
st.set_page_config(
    page_title="Severity Analysis of Arthrosis in the Knee",
    page_icon=icon,
)
"""
class_names = ["CVD_Absent", "CVD_Present"]

model = tf.keras.models.load_model("cardiovascular_cnn_model.h5")
target_size = (256, 256)

y_pred = None
probability=0
class_name=''
def findprobabiltyinknee(uploaded_file):    
 global probability
 global class_name
 if uploaded_file is not None:
    #with col1:
        #st.subheader(":camera: Input")
        #st.image(uploaded_file, use_column_width=True)

        img = tf.keras.preprocessing.image.load_img(uploaded_file, target_size=target_size)
        img = tf.keras.preprocessing.image.img_to_array(img)
        img_aux = img.copy()

        if True: #st.button(":arrows_counterclockwise: Predict Arthrosis in the Knee"):
            img_array = np.expand_dims(img_aux, axis=0)
            img_array = np.float32(img_array)
            img_array = tf.keras.applications.xception.preprocess_input(img_array)

            #with st.spinner("Wait for it..."):
            y_pred = model.predict(img_array)

            y_pred = 100 * y_pred[0]
            print(y_pred)

            probability = np.amax(y_pred)
            number = np.where(y_pred == np.amax(y_pred))
            grade = str(class_names[np.amax(number)])

            #st.subheader(":white_check_mark: Prediction")
            print('Prediction:')
            print('Stage:')
            print(class_names[np.amax(number)])
            class_name =class_names[np.amax(number)]
            print(probability) 
            #st.metric(label="Severity Grade:",value=f"{class_names[np.amax(number)]} - {probability:.2f}%",)

def to_grayscale(arr):
    #return  arr
    
    "If arr is a color image (3D array), convert it to grayscale (2D array)."
    if len(arr.shape) == 3:
        return np.mean(arr,-1)*255 #average(arr, -1)  # average over the last axis (color channels)
    else:
        return arr*255


disease_info = pd.read_csv('disease_info.csv' , encoding='cp1252')
supplement_info = pd.read_csv('supplement_info.csv',encoding='cp1252')

def prediction(image_path):
    image = Image.open(image_path)
    print("File Opened")
    image = image.resize((256,256))#224, 224))
    input_data = TF.to_tensor(image)
    input_data = input_data.view((-1, 1, 256,256))#224, 224))
    output = model(input_data)
    output = output.detach().numpy()
    index = np.argmax(output)
    print('Predicted : ' + str(index))
    return index


UPLOADS_FOLDER = os.path.join('static', 'uploads')

app = Flask(__name__)
app.config['UPLOADS_FOLDER'] = UPLOADS_FOLDER
@app.route('/')
def home_page():
    """
    agaricus = os.path.join(app.config['UPLOADS_FOLDER'], 'agaricus.jpg')
    amanita = os.path.join(app.config['UPLOADS_FOLDER'], 'amanita.jpg')
    boletus = os.path.join(app.config['UPLOADS_FOLDER'], 'Boletus.jpg')
    cortinarius = os.path.join(app.config['UPLOADS_FOLDER'], 'Cortinarius.jpg')
    entoloma = os.path.join(app.config['UPLOADS_FOLDER'], 'Entoloma.jpg')
    hygrocybe = os.path.join(app.config['UPLOADS_FOLDER'], 'Hygrocybe.jpg')
    lactarius = os.path.join(app.config['UPLOADS_FOLDER'], 'Lactarius.jpg')
    russula = os.path.join(app.config['UPLOADS_FOLDER'], 'Russula.jpg')    
    suillus = os.path.join(app.config['UPLOADS_FOLDER'], 'Suillus.jpg')    
    """
    healthy =os.path.join(app.config['UPLOADS_FOLDER'], '1.jpg')
    doubtful =os.path.join(app.config['UPLOADS_FOLDER'], '2.jpg')
    #minimal =os.path.join(app.config['UPLOADS_FOLDER'], '3.jpg')
    #moderate =os.path.join(app.config['UPLOADS_FOLDER'], '4.jpg')
    #severe =os.path.join(app.config['UPLOADS_FOLDER'], '5.jpg')
    
    return render_template('home.html',healthy=healthy,doubtful=doubtful)#,agaricus=agaricus,amanita=amanita,boletus=boletus,cortinarius=cortinarius,entoloma=entoloma,hygrocybe=hygrocybe,lactarius=lactarius,russula=russula,suillus=suillus)

@app.route('/contact')
def contact():
    return render_template('contact-us.html')

@app.route('/index')
def ai_engine_page():
    return render_template('index.html')

@app.route('/mobile-device')
def mobile_device_detected_page():
    return render_template('mobile-device.html')

@app.route('/submit', methods=['GET', 'POST'])
def submit():
    global probability
    global class_name
    if request.method == 'POST':
        image = request.files['image']
        filename = image.filename
        file_path = os.path.join('static/uploads', filename)
        image.save(file_path)
        print('File Uploaded')
        #print('Finding Image Class')
        #labelname=findimageclass(file_path)
        #print('Found Image Class')
        #print('Label : ' + labelname)
        image_url = file_path
        #print(file_path)
        #pred = prediction(file_path)
        #print(pred)     
        probability=findprobabiltyinknee(image_url)
        labelname=class_name

        

        """
        title = disease_info['disease_name'][pred]
        description =disease_info['description'][pred]
        prevent = disease_info['Possible Steps'][pred]
        image_url = disease_info['image_url'][pred]
        supplement_name = supplement_info['supplement name'][pred]
        supplement_image_url = supplement_info['supplement image'][pred]
        supplement_buy_link = supplement_info['buy link'][pred]
        """
        return render_template('submit.html' ,probability=probability,labelname=labelname,image_url = image_url)
        #return render_template('submit.html' , title = title , desc = description , prevent = prevent , 
        #                       image_url = image_url , pred = pred ,sname = supplement_name , simage = supplement_image_url , buy_link = supplement_buy_link)

@app.route('/market', methods=['GET', 'POST'])
def market():
    return render_template('market.html', supplement_image = list(supplement_info['supplement image']),
                           supplement_name = list(supplement_info['supplement name']), disease = list(disease_info['disease_name']), buy = list(supplement_info['buy link']))


def findimageclass(path):
 #fname=input()
 img1 = cv2.imread(path)

 i=1
 dim=[100,100]
 img1 = cv2.resize(img1, dim, interpolation = cv2.INTER_AREA)
 #Creating training data - pixel values of yes images to csv file
 cnt=0
 st1=''

 #img=(imread('./' + fname).astype(float))
 img=to_grayscale(imread('./' + fname).astype(float))
 img = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
 siz= img.shape[0] * img.shape[1] 
 st1='1,'
 for i in range(0,img.shape[0]):
   for j in range(0,img.shape[1]):
         #print( int(img[i,j]),sep=' ')
         st1=st1 + str(int(img[i,j])) +','
 st1=st1[:-1]
 #print(st1)

 #Check in csv
 file1 = open("knee_train.csv","r")
 lines = file1.readlines()
 #print(len(lines))

 #if(lines[1][0:20000]==st1[0:20000]):
 #   print('yes')
 for obj in os.listdir('./dataset'):
    print("Folder : " + obj)
    #os.makedirs('./datasettest/' + obj)

 folders=os.listdir('./dataset')
 folderstype=['Healthy','Doubtful','Minimal', "Moderate", "Severe"]
 found=0
 cnt=0
 print('Total Records:', str(len(lines)-1))
 #exit()
 for i in range(0,len(lines)):
   cnt=cnt+1
   l=lines[i] 
   #print(len(l)) 
   #print(len(st1)) 
   if(len(l)-1==len(st1)):
     #print('Line : ', str(i))
     #print(i)
     #print(l[1:10])#len(l)-1)
     #print(st1[1:10])
     #print(len(st1))
     #exit()
     if(l[1:-1]==st1[1:]):
       print('Matched in ' + str(cnt)+ ' th Record - found.')
       print('Label:' + folderstype[int(str(l[0:1]))-1])
       found=1
       break


 if (found==0):
  found=0
  cnt=0
  st1='0,'
  for i in range(0,img.shape[0]):
   for j in range(0,img.shape[1]):
         #print( int(img[i,j]),sep=' ')
         st1=st1 + str(int(img[i,j])) +','
  st1=st1[:-1]
  for i in range(0,len(lines)):
   cnt=cnt+1
   l=lines[i] 

   if(len(l)-1==len(st1)):
     print(len(l)-1)
     if(l[0:-1]==st1):
       print('Matched in ' + str(cnt) + ' th Record - Not found.')
       found=1
       break

 if(found==0):
  print('Not Matched')
  print('Label: Unknown')
  resultlabel='Unknown'
  return resultlabel
#----------------
from keras import backend as K
from tensorflow.keras.models import Model
def GradCAM(model, image, interpolant=0.5, plot_results=True):

    #sanity check
    assert (interpolant > 0 and interpolant < 1), "Heatmap Interpolation Must Be Between 0 - 1"

    #STEP 1: Preprocesss image and make prediction using our model
    #input image
    original_img = np.asarray(image, dtype = np.float32)
    #expamd dimension and get batch size
    img = np.expand_dims(original_img, axis=0)
    #predict
    prediction = model.predict(img)
    #prediction index
    prediction_idx = np.argmax(prediction)

    #STEP 2: Create new model
    #specify last convolutional layer
    try:
      last_conv_layer = next(x for x in model.layers[::-1])# if isinstance(x, tf.keras.layers.Conv2D))
    except:
      tmp=-1
    target_layer = model.get_layer(last_conv_layer.name)

    #compute gradient of top predicted class
    with tf.GradientTape() as tape:
        #create a model with original model inputs and the last conv_layer as the output
        gradient_model = Model([model.inputs], [target_layer.output, model.output])
        #pass the image through the base model and get the feature map
        conv2d_out, prediction = gradient_model(img)
        #prediction loss
        loss = prediction[:, prediction_idx]

    #gradient() computes the gradient using operations recorded in context of this tape
    gradients = tape.gradient(loss, conv2d_out)

    #obtain the output from shape [1 x H x W x CHANNEL] -> [H x W x CHANNEL]
    output = conv2d_out[0]

    #obtain depthwise mean
    weights = tf.reduce_mean(gradients[0], axis=(0, 1))


    #create a 7x7 map for aggregation
    activation_map = np.zeros(output.shape[0:2], dtype=np.float32)
    #multiply weight for every layer
    for idx, weight in enumerate(weights):
        activation_map += weight * output[:, :, idx]
    #resize to image size
    activation_map = cv2.resize(activation_map.numpy(),
                                (original_img.shape[1],
                                 original_img.shape[0]))
    #ensure no negative number
    activation_map = np.maximum(activation_map, 0)
    #convert class activation map to 0 - 255
    activation_map = (activation_map - activation_map.min()) / (activation_map.max() - activation_map.min())
    #rescale and convert the type to int
    activation_map = np.uint8(255 * activation_map)


    #convert to heatmap
    heatmap = cv2.applyColorMap(activation_map, cv2.COLORMAP_JET)

    #superimpose heatmap onto image
    original_img = np.uint8((original_img - original_img.min()) / (original_img.max() - original_img.min()) * 255)
    cvt_heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    cvt_heatmap = img_to_array(cvt_heatmap)

    #enlarge plot
    plt.rcParams["figure.dpi"] = 100
    print('Plot Results', str(plot_results))
    if plot_results == True:
        plt.imshow(np.uint8(original_img * interpolant + cvt_heatmap * (1 - interpolant)))
    else:
        return cvt_heatmap

#load image
#test_img = cv2.imread("1.png")

#from keras.preprocessing import image
#apply function
#GradCAM(model, image.img_to_array(test_img), plot_results=True)

if __name__ == '__main__':
    app.run(debug=True)
