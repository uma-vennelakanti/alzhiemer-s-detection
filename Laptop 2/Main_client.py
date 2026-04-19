import requests
from tkinter import *
import tkinter
from tkinter import messagebox, simpledialog, filedialog, Tk, END, Text
import tkinter as tk
import matplotlib
import pandas as pd
import requests
import matplotlib.pyplot as plt
import numpy as np
import os
import traceback
# ==============================================================
#  IMAGE PROCESSING & VISUALIZATION
# ==============================================================
import cv2                           # OpenCV for image operations
import matplotlib.pyplot as plt       # Plotting / visualization
from PIL import Image, ImageDraw, ImageFont  # Image drawing utilities
from PIL import Image, ImageTk, ImageEnhance


# Replace with Laptop 1's IP
SERVER_URL = 'UR_IP/predict'.strip()  

def create_text_panel(result_dict, title="Results"):
    width, height = 800, 600
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except:
        font = ImageFont.load_default()

    y = 30
    draw.text((20, y), title, fill="black", font=font)
    y += 60

    for k, v in result_dict.items():
        draw.text((20, y), f"{k}: {v}", fill="black", font=font)
        y += 40

    return np.array(img)

def predict_from_user():
    global SERVER_URL
    text.delete('1.0', END)

    file_path = filedialog.askopenfilename(
        initialdir="TestImages",
        filetypes=[("Image files", "*.jpg;*.jpeg;*.png;*.bmp")]
    )

    if not file_path:
        text.insert(END, "No file selected.\n")
        return

    text.insert(END, "Sending image to server...\n")

    try:
        with open(file_path, "rb") as f:
            files = {"file": f}
            response = requests.post(SERVER_URL, files=files)

        if not response.ok:
            text.insert(END, f"Server error: {response.text}\n")
            return

        result = response.json()
        text.insert(END, "Response received from server.\n\n")

        predictions = result.get("all_model_predictions", {})
        xai_data = result.get("orfc_xai_analysis", {})

        # Load original image
        orig = cv2.imread(file_path)
        orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
        orig = cv2.resize(orig, (500, 500))

        # =====================================================
        # SHOW POPUP FOR EACH MODEL
        # =====================================================

        for model_name, pred in predictions.items():

            if model_name != "ORFC":
                # NORMAL MODELS (GLM, GLVQ, Perceptron)

                pred_img = orig.copy()
                cv2.putText(pred_img,
                            f"{model_name}: {pred}",
                            (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (255, 0, 0),
                            3)

                plt.figure(figsize=(10, 5))

                plt.subplot(121)
                plt.imshow(orig)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(122)
                plt.imshow(pred_img)
                plt.title(f"{model_name} Prediction")
                plt.axis("off")

                plt.tight_layout()
                plt.show(block=False)
                plt.pause(0.1)

            else:
                # ORFC WITH XAI

                pred_img = orig.copy()
                cv2.putText(pred_img,
                            f"ORFC: {pred}",
                            (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (255, 0, 0),
                            3)

                xai_panel = create_text_panel(xai_data,
                                              title="ORFC XAI Analysis")

                plt.figure(figsize=(15, 5))

                plt.subplot(131)
                plt.imshow(orig)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(132)
                plt.imshow(pred_img)
                plt.title("ORFC Prediction")
                plt.axis("off")

                plt.subplot(133)
                plt.imshow(xai_panel)
                plt.title("XAI Explanation")
                plt.axis("off")

                plt.tight_layout()
                plt.show(block=False)
                plt.pause(0.1)

    except Exception as e:
        traceback.print_exc()
        text.insert(END, f"Exception: {str(e)}\n")

main = Tk('Alzheimer')
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
window_width = int(screen_width)
window_height = int(screen_height )
main.geometry(f"{window_width}x{window_height}")

bg_image = Image.open("image.jpg")  # replace with your path
bg_image = bg_image.resize((screen_width, screen_height))
bg_photo = ImageTk.PhotoImage(bg_image)

background_label = tk.Label(main, image=bg_photo)
background_label.place(x=0, y=0, relwidth=1, relheight=1)

font = ('times', 18, 'bold')
font1 = ('times', 12, 'bold')

# Scrolling title text
title_text = "   Neuro Swin-Cloud: A Hybrid Swin Transformer Framework for Volumetric MRI Analysis   "

title = Label(main, text=title_text)
title.config(bg='white', fg='Green')
title.config(font=font)

# Center at top
title.place(relx=0.5, y=10, anchor='n')

def scroll_title():
    global title_text
    title_text = title_text[1:] + title_text[0]
    title.config(text=title_text)
    main.after(120, scroll_title)

scroll_title()

# Main Buttons
predictButton = Button(main, text="Prediction from Test Image", command=predict_from_user)
predictButton.place(x=650,y=600)
predictButton.config(font=font1)


text=Text(main,height=23,width=44)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=20,y=120)
text.config(font=font1)

main.config(bg = 'DarkOrchid3')
main.mainloop()
