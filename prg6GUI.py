import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model

# --------------------------
# SETTINGS
# --------------------------
IMG_SIZE = (256, 256)

# Load trained model
model = load_model("cardiovascular_cnn_model.h5")

# Correct categories (from training)
CLASS_NAMES = ["CVD_Absent", "CVD_Present"]

# --------------------------
# Define prediction function
# --------------------------
def predict_single_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return "Error: Unable to read image."

    image = cv2.resize(image, IMG_SIZE)
    image = img_to_array(image) / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = np.argmax(model.predict(image))
    return CLASS_NAMES[prediction]

# --------------------------
# GUI Functions
# --------------------------
def upload_and_predict():
    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )
    if not file_path:
        return

    # Display image
    img = Image.open(file_path)
    img = img.resize((256, 256))
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk

    # Prediction
    result = predict_single_image(file_path)

    color = "green" if result == "CVD_Absent" else "red"
    result_label.config(text=f"Prediction: {result}", fg=color)

# --------------------------
# GUI SETUP
# --------------------------
root = tk.Tk()
root.title("CVD Detection (CNN)")
root.geometry("400x400")
root.resizable(False, False)

title_label = Label(root, text="CVD Image Classifier", font=("Arial", 16, "bold"))
title_label.pack(pady=10)

Button(root, text="Upload Image", command=upload_and_predict,
       font=("Arial", 12), bg="lightblue").pack(pady=10)

image_label = Label(root)
image_label.pack()

result_label = Label(root, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=10)

root.mainloop()
