import PIL
import numpy as np
import requests
import cv2
import tensorflow.keras as K

def get_processed_img(url):
    # Open the image using the URL
    img_from_url = PIL.Image.open(url)#requests.get(url, stream=True).raw)
    #cv2.imread(url)#
    # Adjust the image dimensions to a standard size.
    new_image = img_from_url.resize((224, 224))
    
    # Transform the image into a NumPy array.
    processed_image = np.asarray(new_image)
    
    # Normalise pixel values if necessary
    #if processed_image.max() > 1:
    #    processed_image = processed_image / 255
    
    # Add a batch dimension
    image = np.expand_dims(processed_image, axis=0)
    
    return image

import tensorflow as tf

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Create a sub-model that outputs the feature maps and final prediction
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    # Use GradientTape to record gradients
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        
        # If pred_index is not specified, use the predicted class index
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # Calculate gradients
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Compute the heatmap
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalise the heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    return heatmap.numpy()
	

import matplotlib.pyplot as plt
from matplotlib import cm



def save_and_display_gradcam(img, heatmap, alpha=0.4):
    heatmap = np.uint8(255 * heatmap)

    jet = cm.get_cmap("jet")

    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img
    #superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
    plt.imshow(superimposed_img)
    return superimposed_img


def display_gradcam(img, heatmap, alpha=0.4):
    # Rescale heatmap to a range of 0-255
    heatmap = np.uint8(255 * heatmap)
    
    # Use the "jet" colormap to colourize the heatmap
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    
    # Transform the heatmap into an image.
    jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    
    # Resize the heatmap to match the image dimensions
    jet_heatmap = jet_heatmap.resize((img.shape[2], img.shape[1]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)
    
    # Superimpose the heatmap on the original image
    superimposed_img = jet_heatmap * alpha + img
    plt.imshow(superimposed_img[0])

class_names = ["Healthy", "Doubtful", "Minimal", "Moderate", "Severe"]

model = tf.keras.models.load_model("model_Xception_ft.hdf5")
target_size = (224, 224)
#densenet_model = K.applications.DenseNet201(include_top=False, input_shape=(224,224,3))
densenet_model = K.applications.DenseNet201(include_top=False, input_shape=(224,224,3))
tmp_last_layer=None
for layer in densenet_model.layers:
  layer.trainable = False
  tmp_last_layer=layer

#layers=densenet_model.layers
Flattened_layer = tf.keras.layers.Flatten()(densenet_model.output)
output_layer = tf.keras.layers.Dense(10, activation='softmax')(Flattened_layer)

final_model = tf.keras.models.Model(inputs=densenet_model.input, outputs=output_layer)

img_arr = get_processed_img('knee.jpg')#agaricus.jpg')

Image1 =cv2.imread('knee.jpg')#agaricus.jpg')
#cv2.imshow(Image1)
#exit()
#'1.jpg')#png')#'https://t3.ftcdn.net/jpg/01/05/57/38/360_F_105573812_cvD4P5jo6tMPhZULX324qUYFbNpXlisD.jpg')

#img_arr = get_processed_img('https://t3.ftcdn.net/jpg/01/05/57/38/360_F_105573812_cvD4P5jo6tMPhZULX324qUYFbNpXlisD.jpg')

heatmap = make_gradcam_heatmap(img_arr, final_model,'conv3_block8_2_conv')#'xception')# tmp_last_layer)#'conv3_block8_2_conv')


rows = 1
columns =2

fig = plt.figure(figsize=(1, 2))
fig.add_subplot(1, 1, 1)
plt.imshow(Image1)

plt.axis('off')
plt.matshow(heatmap)
plt.show()

#display_gradcam(get_processed_img('1.png'), heatmap)

save_and_display_gradcam(img_arr,heatmap)
#display_gradcam(img_arr,heatmap)#

#get_processed_img('https://t3.ftcdn.net/jpg/01/05/57/38/360_F_105573812_cvD4P5jo6tMPhZULX324qUYFbNpXlisD.jpg'), heatmap)
