from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
import tkinter as tk      


# ==============================================================
#  BASIC PYTHON & SYSTEM UTILITIES
# ==============================================================
import os
import json
import base64
import pickle
import warnings
import base64
import requests
warnings.filterwarnings('ignore')

# ==============================================================
#  NUMERICAL & DATA PROCESSING LIBRARIES
# ==============================================================
import numpy as np
import pandas as pd

# ==============================================================
#  IMAGE PROCESSING & VISUALIZATION
# ==============================================================
import cv2                           # OpenCV for image operations
import matplotlib.pyplot as plt       # Plotting / visualization
from PIL import Image, ImageDraw, ImageFont  # Image drawing utilities
from PIL import Image, ImageTk, ImageEnhance
# ==============================================================
#  MACHINE LEARNING (SKLEARN)
# ==============================================================
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
)

from ngboost.distns import k_categorical
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.utils import resample             
import joblib   # Saving & loading models
import seaborn as sns
import re

# Classifiers
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from orfc import ORFC
from glvq import SKGLVQ
from sklearn.linear_model import SGDClassifier, Perceptron

# ==============================================================
#   TRANSFORMER (TIMM + TORCH)
# ==============================================================
import torch
import timm
from torchvision import transforms
import threading


from flask import Flask, request, jsonify
app = Flask(__name__)    
    
    
# ==============================================================
#  Database
# ==============================================================
import hashlib
import lmdb
import json


global filename
global X, Y
global model
global categories,model_folder


model_folder = "model"
os.makedirs(model_folder, exist_ok=True)   # create model folder if not exist

feature_file = os.path.join(model_folder, "final_SwinTransformer_features.npz")

accuracy = []
precision = []
recall = []
fscore = []

def uploadDataset():
    global filename,categories,categories,path
    text.delete('1.0', END)
    filename = filedialog.askdirectory(initialdir=".")
    categories = [d for d in os.listdir(filename) if os.path.isdir(os.path.join(filename, d))]
    text.insert(END,'Dataset loaded\n')
    text.insert(END,"Classes found in dataset: "+str(categories)+"\n")
   
def Initialize_SwinTransformer():
    global model, preprocess, device
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = timm.create_model(
        "swin_base_patch4_window7_224",   # Swin Transformer model
        pretrained=True,
        num_classes=0                     # outputs feature embeddings
    )
    model.to(device)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])
# ---------------------------
# SwinTransformer FEATURE EXTRACTION
# ---------------------------
def SwinTransformer_Feature_Extraction():
    global filename, categories, X, Y
    global model, preprocess, device

    Initialize_SwinTransformer()
    text.delete('1.0', END)
    text.insert(END, "Starting Swin Transformer Feature Extraction...\n")

    # --------------------------------------------------
    # LOAD SAVED FEATURES IF EXISTS
    # --------------------------------------------------
    if os.path.exists(feature_file):
        text.insert(END, "Saved feature file found. Loading existing features...\n")
        data = np.load(feature_file, allow_pickle=True)
        X = data["features"]
        Y = data["labels"]
        text.insert(END, "Loaded saved features successfully.\n")
        return X, Y

    text.insert(END, "No saved file found. Extracting new SwinTransformer features...\n")

    X_features = []
    Y_labels = []

    # Loop through all classes
    for class_name in categories:
        class_folder = os.path.join(filename, class_name)

        text.insert(END, f"Processing Class: {class_name}\n")

        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            print(img_path)

            if not img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                continue

            # Load & preprocess image
            img = Image.open(img_path).convert("RGB")
            img = preprocess(img)
            img = img.unsqueeze(0).to(device)

            # Extract SwinTransformer Features
            with torch.no_grad():
                feat = model(img)   # 768-dimensional features

            feat_np = feat.cpu().numpy().flatten()

            X_features.append(feat_np)
            Y_labels.append(class_name)

    # Convert lists to arrays
    X_features = np.array(X_features)
    Y_labels = np.array(Y_labels)

    text.insert(END, "Feature extraction completed.\n")
    text.insert(END, f"Total samples processed: {len(Y_labels)}\n")

    # Save features
    np.savez(feature_file, features=X_features, labels=Y_labels)
    text.insert(END, f"Saved features to: {feature_file}\n")

    return X_features, Y_labels
    
def Train_Test_split():
    global X, Y, x_train, x_test, y_train, y_test

    text.delete('1.0', END)
    text.insert(END, "Starting Train-Test Split ...\n")

    
    indices_file = os.path.join(model_folder, "shuffled_indices.npy")  
    if os.path.exists(indices_file):
        indices = np.load(indices_file)
        X = X[indices]
        Y = Y[indices]
    else:
        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        np.save(indices_file, indices)
        X = X[indices]
        Y = Y[indices]
    

    x_train, x_test, y_train, y_test = train_test_split(
        X, 
        Y,
        test_size=0.20,
        random_state=42,
        stratify = Y# maintain class balance
    )

    # Print results in GUI
    text.insert(END, f"Training dataset size: {x_train.shape}\n")
    text.insert(END, f"Testing dataset size : {x_test.shape}\n")

    text.insert(END, "Train-Test splitting complete.\n")

    return x_train, x_test, y_train, y_test

def Calculate_Metrics( algorithm, predict, y_test,y_score):
    global categories
    if not os.path.exists('results'):
        os.makedirs('results')
        
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    
    text.insert(END,algorithm+" Accuracy  :  "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FScore    : "+str(f)+"\n")
    conf_matrix = confusion_matrix(y_test, predict)
    
    CR = classification_report(y_test, predict,target_names=categories)
    text.insert(END,algorithm+' Classification Report \n')
    text.insert(END,algorithm+ str(CR) +"\n\n")

    
    plt.figure() 
    ax = sns.heatmap(
        conf_matrix,
        xticklabels=categories,
        yticklabels=categories,
        annot=True,
        cmap="viridis",
        fmt="g",
        cbar=False       )

    ax.set_ylim([0, len(categories)])  # Keeps all rows visible
    plt.title(algorithm + " Confusion Matrix", fontsize=14, pad=15)
    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)

    plt.tight_layout()  # Adjusts subplots to fit within figure area

    # ✅ Save figure without cropping anything
    plt.savefig(
        f"results/{algorithm.replace(' ', '_')}_confusion_matrix.png",
        dpi=300,
        bbox_inches='tight'  # Ensures full content is saved
    )
    plt.show()

    if y_score is not None:

        # Convert output labels to numeric if needed
        class_indices = {c: i for i, c in enumerate(categories)}
        y_test_num = np.array([class_indices[y] for y in y_test])

        # One-vs-Rest binarization
        y_test_bin = label_binarize(y_test_num, classes=range(len(categories)))

        # Number of classes
        n_classes = y_test_bin.shape[1]

        fpr = {}
        tpr = {}
        roc_auc = {}

        # ---------------------------------------------
        # COMPUTE ROC FOR EACH CLASS
        # ---------------------------------------------
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        # ---------------------------------------------
        # MICRO-AVERAGE ROC (global)
        # ---------------------------------------------
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

        # ---------------------------------------------
        # PLOT ROC CURVES
        # ---------------------------------------------
        plt.figure(figsize=(10, 8))

        # Plot each class ROC
        for i in range(n_classes):
            plt.plot(
                fpr[i], tpr[i],
                label=f'{categories[i]} (AUC = {roc_auc[i]:.2f})',
                linewidth=2
            )

        # Plot micro-average
        plt.plot(
            fpr["micro"], tpr["micro"],
            linestyle='--', linewidth=3,
            label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})'
        )

        plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
        plt.title(f"{algorithm} ROC Curves (One-vs-Rest)")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"results/{algorithm.replace(' ', '_')}_roc_curve.png")
        plt.show()

        text.insert(END, "\nAUC Scores (per class):\n")
        for i in range(n_classes):
            text.insert(END, f"{categories[i]} : {roc_auc[i]:.4f}\n")

        text.insert(END, f"\nMicro-average AUC: {roc_auc['micro']:.4f}\n\n")

def Existing_GLM():
    global x_train, x_test, y_train, y_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "GLM_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved Generalized Linear Model (GLM) classifier...\n")
        mlmodel = joblib.load(model_filename)

    else:
        text.insert(END, "Training new GLM Classifier (SGDClassifier)...\n")
        mlmodel = SGDClassifier(loss="log_loss", max_iter=20)

        # Train model
        mlmodel.fit(x_train, y_train)

        # Save model
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"Model saved at: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    y_score = mlmodel.predict_proba(x_test)

    Calculate_Metrics("Existing GLM Classifier", y_pred, y_test, y_score)
    
def Existing_GLVQ():
    global x_train, x_test, y_train, y_test, model_folder
    text.delete('1.0', END)

    x_train1 = x_train.reshape(len(x_train), -1)
    x_test1  = x_test.reshape(len(x_test), -1)

    model_filename = os.path.join(model_folder, "GLVQ_sklearn.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved scikit-learn GLVQ Model...\n")
        mlmodel = joblib.load(model_filename)

    else:
        text.insert(END, "Training new scikit-learn GLVQ Model...\n")
        mlmodel = SKGLVQ(lr=0.01, n_iter=5)
        mlmodel.fit(x_train1, y_train)

        joblib.dump(mlmodel, model_filename)
        text.insert(END, f"Model saved at: {model_filename}\n")

    # Predict
    y_pred = mlmodel.predict(x_test1)
    y_score = mlmodel.predict_proba(x_test1)

    Calculate_Metrics("GLVQ", y_pred, y_test, y_score)
    
def Existing_Perceptron():
    global x_train, x_test, y_train, y_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "Perceptron_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved Perceptron Model...\n")
        mlmodel = joblib.load(model_filename)

    else:
        text.insert(END, "Training new Perceptron Model...\n")
        mlmodel = Perceptron(max_iter=10)

        mlmodel.fit(x_train, y_train)

        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"Model saved at: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    y_score = mlmodel.decision_function(x_test)  # No predict_proba

    Calculate_Metrics("Existing Perceptron", y_pred, y_test, y_score)
      
def Proposed_ORFC():
    global x_train, x_test, y_train, y_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "ORFC_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved ORFC model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new ORFC...\n")
        mlmodel = ORFC()

        # Train model
        mlmodel.fit(x_train, y_train)
        # Save model
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"Model saved at: {model_filename}\n")

    # Predict
    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test) 

    Calculate_Metrics("Proposed ORFC", y_pred, y_test,probs)

def predict_existing():
    Initialize_SwinTransformer()
    global model_folder, categories, preprocess, model
    text.delete('1.0', END)
    text.insert(END, "Starting Prediction on Test Image...\n")

    test_image_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")]
    )

    if not test_image_path:
        return

    # ----------------------------------------
    # Load and preprocess image
    # ----------------------------------------
    img = Image.open(test_image_path).convert("RGB")
    img_tensor = preprocess(img)
    img_tensor = img_tensor.unsqueeze(0).to(device)


    with torch.no_grad():
        feature = model(img_tensor)

    feature_np = feature.cpu().numpy().flatten().reshape(1, -1)

    # ----------------------------------------
    # Load models
    # ----------------------------------------
    glm_path = os.path.join(model_folder, "GLM_model.pkl")
    glm_model = joblib.load(glm_path)

    glvq_path= os.path.join(model_folder, "GLVQ_sklearn.pkl")
    glvq_model = joblib.load(glvq_path)

    perceptron_path = os.path.join(model_folder, "Perceptron_model.pkl")
    perceptron_model = joblib.load(perceptron_path)


    # ----------------------------------------
    # Predictions
    # ----------------------------------------
    pred_glm = glm_model.predict(feature_np)[0]
    pred_glvq = glvq_model.predict(feature_np)[0]
    pred_perc = perceptron_model.predict(feature_np)[0]

    text.insert(END, f"GLM Prediction: {pred_glm}\n")
    text.insert(END, f"GLVQ Prediction: {pred_glvq}\n")
    text.insert(END, f"Perceptron Prediction: {pred_perc}\n")

    # ----------------------------------------
    # Prepare image for plotting
    # ----------------------------------------
    img_cv = cv2.imread(test_image_path)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_cv, (400, 400))

    # ----------------------------------------
    # Create subplots
    # ----------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 131 - GLM
    axes[0].imshow(img_resized)
    axes[0].set_title(f"GLM\nPrediction: {pred_glm}", fontsize=12)
    axes[0].axis("off")

    # 132 - GLVQ
    axes[1].imshow(img_resized)
    axes[1].set_title(f"GLVQ\nPrediction: {pred_glvq}", fontsize=12)
    axes[1].axis("off")

    # 133 - Perceptron
    axes[2].imshow(img_resized)
    axes[2].set_title(f"Perceptron\nPrediction: {pred_perc}", fontsize=12)
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()

    
def predict_transformer(test_image_path):
    global model_folder, categories,preprocess,model


    img = Image.open(test_image_path).convert("RGB")
    img_tensor = preprocess(img)
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    text.insert(END, "Extracting features using SwinTransformer...\n")
    with torch.no_grad():
        feature = model(img_tensor)

    feature_np = feature.cpu().numpy().flatten().reshape(1, -1)
    
    model_filename = os.path.join(model_folder, "ORFC_model.pkl")

    final_model = joblib.load(model_filename)
    prediction = final_model.predict(feature_np)[0]
    text.insert(END, f"Prediction Completed: {prediction}\n")
    return prediction

def predict_proposed():
    Initialize_SwinTransformer()
    global model_folder, categories, preprocess, model

    text.delete('1.0', END)
    text.insert(END, "Starting Prediction on Test Image...\n")

    test_image_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")]
    )

    if not test_image_path:
        return

    # ----------------------------------------
    # Load and preprocess image
    # ----------------------------------------
    img = Image.open(test_image_path).convert("RGB")
    img_tensor = preprocess(img)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        feature = model(img_tensor)

    feature_np = feature.cpu().numpy().flatten().reshape(1, -1)

    # ----------------------------------------
    # Load Existing Models
    # ----------------------------------------
    glm_model = joblib.load(os.path.join(model_folder, "GLM_model.pkl"))
    glvq_model = joblib.load(os.path.join(model_folder, "GLVQ_sklearn.pkl"))
    perceptron_model = joblib.load(os.path.join(model_folder, "Perceptron_model.pkl"))

    # ----------------------------------------
    # Existing Predictions
    # ----------------------------------------
    pred_glm = glm_model.predict(feature_np)[0]
    pred_glvq = glvq_model.predict(feature_np)[0]
    pred_perc = perceptron_model.predict(feature_np)[0]

    xai_result = analyze_mri_alzheimer(test_image_path)
    print(xai_result)

    if isinstance(xai_result, str):
        try:
            xai_result = json.loads(xai_result)
        except:
            proposed_result = "Invalid XAI JSON"
            xai_result = {"error": "Invalid JSON"}

    if "error" in xai_result:
        print("XAI ERROR:", xai_result["error"])
        transformer_pred = predict_transformer(test_image_path)
        proposed_result = f"XAI Failed | Transformer: {transformer_pred}"

    elif xai_result.get("is_brain_mri") == True:
        transformer_pred = predict_transformer(test_image_path)
        proposed_result = transformer_pred

    else:
        proposed_result = "Non-Alzheimer Image"

    # ----------------------------------------
    # Print in Text Box
    # ----------------------------------------
    text.insert(END, f"GLM: {pred_glm}\n")
    text.insert(END, f"GLVQ: {pred_glvq}\n")
    text.insert(END, f"Perceptron: {pred_perc}\n")
    text.insert(END, f"ORFC: {proposed_result}\n")

    # ----------------------------------------
    # Prepare Image
    # ----------------------------------------
    img_cv = cv2.imread(test_image_path)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_cv, (350, 350))

    # ----------------------------------------
    # Create 4 Subplots
    # ----------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # 221 - GLM
    axes[0].imshow(img_resized)
    axes[0].set_title(f"GLM\nPrediction: {pred_glm}", fontsize=11)
    axes[0].axis("off")

    # 222 - GLVQ
    axes[1].imshow(img_resized)
    axes[1].set_title(f"GLVQ\nPrediction: {pred_glvq}", fontsize=11)
    axes[1].axis("off")

    # 223 - Perceptron
    axes[2].imshow(img_resized)
    axes[2].set_title(f"Perceptron\nPrediction: {pred_perc}", fontsize=11)
    axes[2].axis("off")

    # 224 - Proposed Logic
    axes[3].imshow(img_resized)
    axes[3].set_title(f"ORFC\n{proposed_result}", fontsize=10)
    axes[3].axis("off")

    plt.tight_layout()
    plt.show()
    
@app.route('/predict', methods=['POST'])
def predict_server():
    Initialize_SwinTransformer()

    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    os.makedirs("temp_uploads", exist_ok=True)
    temp_path = os.path.join("temp_uploads", file.filename)
    file.save(temp_path)

    try:
        # ------------------------------
        # Feature Extraction
        # ------------------------------
        img = Image.open(temp_path).convert("RGB")
        img_tensor = preprocess(img)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            feature = model(img_tensor)

        feature_np = feature.cpu().numpy().flatten().reshape(1, -1)

        # ------------------------------
        # Load Models
        # ------------------------------
        glm = joblib.load(os.path.join(model_folder, "GLM_model.pkl"))
        glvq = joblib.load(os.path.join(model_folder, "GLVQ_sklearn.pkl"))
        perc = joblib.load(os.path.join(model_folder, "Perceptron_model.pkl"))
        orfc = joblib.load(os.path.join(model_folder, "ORFC_model.pkl"))

        # ------------------------------
        # Predictions
        # ------------------------------
        predictions = {
            "GLM": glm.predict(feature_np)[0],
            "GLVQ": glvq.predict(feature_np)[0],
            "Perceptron": perc.predict(feature_np)[0],
            "ORFC": orfc.predict(feature_np)[0]
        }

        # ------------------------------
        # XAI
        # ------------------------------
        xai_result = analyze_mri_alzheimer(temp_path)
        if isinstance(xai_result, str):
            try:
                xai_result = json.loads(xai_result)
            except:
                xai_result = {"error": "Invalid JSON"}

        os.remove(temp_path)

        return jsonify({
            "all_model_predictions": predictions,
            "orfc_xai_analysis": xai_result
        }), 200

    except Exception as e:
        os.remove(temp_path)
        return jsonify({"error": str(e)}), 500


def run_flask():
    print("Starting Flask server on url...")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

def start_flask_server():
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    text.delete('1.0', END)  # Clear previous output
    text.insert(END, "Server Started at url\n")



def analyze_mri_alzheimer(image_path):
    api_key = ""  # your API key
    try:
        # Check if the image file exists
        if not os.path.exists(image_path):
            return json.dumps({"error": "File not found"})
        
        # Read and encode the image
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode("utf-8")

        if not api_key:
            return json.dumps({"error": "API key is missing"})

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )

        # ------------------------------
        # MAIN REQUEST PAYLOAD FOR MRI
        # ------------------------------
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": image_data}},
                        {
                            "text": (
                                "Analyze the uploaded MRI brain scan.\n\n"
                                
                                "TASK 1 — IMAGE TYPE DETECTION:\n"
                                "Determine whether the image is a BRAIN MRI.\n\n"
                                "If NOT a brain MRI, return what the image contains in ONE WORD, e.g.:\n"
                                "  'XRay', 'CT', 'Human', 'Animal', 'Object', etc.\n\n"

                                "TASK 2 — IF BRAIN MRI:\n"
                                "If the image IS a brain MRI, extract the following Alzheimer-related features:\n"
                                "  - alzheimer_suspected: true/false\n"
                                "  - severity_level: (one word: 'Mild', 'Moderate', 'Severe', or 'None')\n"
                                "  - brain_region_atrophy: (one word: 'Hippocampus', 'Cortex', 'Frontal', 'Parietal', or 'None')\n"
                                "  - ventricle_enlargement: true/false\n"
                                "  - symmetry_loss: true/false\n"
                                "  - dominant_intensity: 'Low', 'Medium', or 'High'\n\n"

                                "RETURN STRICT JSON ONLY IN THIS FORMAT:\n"
                                "{\n"
                                "  \"is_brain_mri\": true/false,\n"
                                "  \"image_type\": \"Brain MRI\" or \"CT\" or \"XRay\" or \"Object\" etc,\n"
                                "  \"alzheimer_suspected\": true/false,\n"
                                "  \"severity_level\": \"Mild\" or \"Moderate\" or \"Severe\" or \"None\",\n"
                                "  \"brain_region_atrophy\": \"Hippocampus\" or \"Cortex\" or \"Frontal\" or \"Parietal\" or \"None\",\n"
                                "  \"ventricle_enlargement\": true/false,\n"
                                "  \"symmetry_loss\": true/false,\n"
                                "  \"dominant_intensity\": \"Low\" or \"Medium\" or \"High\"\n"
                                "}\n\n"
                                "Return ONLY JSON. No explanation."
                            )
                        }
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4000}
        }

        headers = {"Content-Type": "application/json"}
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        response_json = response.json()

        if "candidates" not in response_json or not response_json["candidates"]:
            return json.dumps({"error": "No candidates in API response"})

        candidate = response_json["candidates"][0]

        if (
            "content" in candidate
            and "parts" in candidate["content"]
            and len(candidate["content"]["parts"]) > 0
        ):
            text_response = candidate["content"]["parts"][0].get("text", "")
        else:
            return json.dumps({"error": "Unexpected API response format"})

        # Extract JSON from response
        json_match = re.findall(r"\{.*\}", text_response, re.DOTALL)
        if not json_match:
            return json.dumps({"error": "No JSON found in API response"})

        try:
            result_json = json.loads(json_match[0])
        except json.JSONDecodeError:
            return json.dumps({"error": "JSON decode failed"})

        return json.dumps(result_json, indent=4)

    except requests.exceptions.RequestException as e:
        return json.dumps({"error": f"API request failed: {str(e)}"})
    except Exception as e:
        return json.dumps({"error": f"Unexpected error: {str(e)}"})

def close():
    main.destroy()

# =============================
# ⚙️ LMDB Database Setup
# =============================

LMDB_PATH = "USER_PATH"
env = lmdb.open(LMDB_PATH, map_size=10 * 1024 * 1024)  # 10MB DB


# =============================
# 🔒 Security (Password Hashing)
# =============================

def hash_password(password: str) -> str:
    """Generate a secure SHA-256 hash for the given password."""
    return hashlib.sha256(password.encode()).hexdigest()


# =============================
# 💾 Database Helpers (LMDB)
# =============================

def user_exists(username: str) -> bool:
    """Check whether a user exists in LMDB."""
    with env.begin() as txn:
        return txn.get(username.encode()) is not None


def user_get(username: str):
    """Retrieve a user record from LMDB."""
    with env.begin() as txn:
        data = txn.get(username.encode())
        if data:
            return json.loads(data.decode())
        return None


def user_add(username: str, password_hash: str, role: str):
    """Add a new user to LMDB."""
    with env.begin(write=True) as txn:
        user_record = {"username": username, "password": password_hash, "role": role}
        txn.put(username.encode(), json.dumps(user_record).encode())


# =============================
# 📝 Signup Function
# =============================

def signup(role):
    def register_user():
        username = username_entry.get().strip()
        password = password_entry.get().strip()

        if not username or not password:
            messagebox.showerror("Error", "Fill all fields")
            return

        if user_exists(username):
            messagebox.showerror("Error", "User exists")
            return

        user_add(username, hash_password(password), role)
        messagebox.showinfo("Success", "Signup Successful")
        signup_window.destroy()

    signup_window = tk.Toplevel(main)
    signup_window.geometry("300x200")
    signup_window.title("Signup")

    tk.Label(signup_window, text="Username").pack()
    username_entry = tk.Entry(signup_window)
    username_entry.pack()

    tk.Label(signup_window, text="Password").pack()
    password_entry = tk.Entry(signup_window, show="*")
    password_entry.pack()

    tk.Button(signup_window, text="Signup", command=register_user).pack(pady=10)

def login(role):
    def verify_user():
        username = username_entry.get().strip()
        password = password_entry.get().strip()

        user = user_get(username)
        if user and user["password"] == hash_password(password):
            messagebox.showinfo("Success", "Login Successful")
            login_window.destroy()

            signup_btn.place_forget()
            login_btn.place_forget()

            load_background()
            show_dashboard()
        else:
            messagebox.showerror("Error", "Invalid Credentials")

    login_window = tk.Toplevel(main)
    login_window.geometry("300x200")
    login_window.title("Login")

    tk.Label(login_window, text="Username").pack()
    username_entry = tk.Entry(login_window)
    username_entry.pack()

    tk.Label(login_window, text="Password").pack()
    password_entry = tk.Entry(login_window, show="*")
    password_entry.pack()

    tk.Button(login_window, text="Login", command=verify_user).pack(pady=10)

def load_background():
    global bg_photo, background_label
    bg_image = Image.open("image.jpg")
    bg_image = bg_image.resize((screen_width, screen_height))
    bg_photo = ImageTk.PhotoImage(bg_image)
    background_label = tk.Label(main, image=bg_photo)
    background_label.place(x=0, y=0, relwidth=1, relheight=1)
    title.lift()

def show_dashboard():
    global logout_btn, text

    ff = ('times', 12, 'bold')
    start_y = 100
    gap = 40

    buttons = [
    ("Upload Dataset", uploadDataset),
    ("Swin Transformer Feature Extraction", SwinTransformer_Feature_Extraction),
    ("Dataset Splitting", Train_Test_split),
    ("Build GLM", Existing_GLM),
    ("Build GLVQ", Existing_GLVQ),
    ("Build Perceptron", Existing_Perceptron),
    ("Existing Models Prediction", predict_existing),
    ("Build ORFC", Proposed_ORFC),
    ("Existing and Proposed Prediction", predict_proposed),
    ("Start Server", start_flask_server)
]

    for i, (name, cmd) in enumerate(buttons):
        btn = Button(main, text=name, command=cmd)
        btn.place(x=50, y=start_y + i*gap)
        btn.config(font=ff, width=30)

    text = Text(
    main,
    height=20,
    width=75,
    fg = 'black',
    font=("Times New Roman", 12, "bold")   # 👈 Change this
)
    text.place(x=335, y=150)

    logout_btn = Button(main, text="Logout", command=logout)
    logout_btn.place(x=50, y=start_y + len(buttons)*gap + 30)
    logout_btn.config(font=ff, width=30)

def logout():
    global background_label

    if 'background_label' in globals():
        background_label.destroy()

    for widget in main.winfo_children():
        if widget not in [title]:
            widget.destroy()

    main.config(bg='#D8A7B1')

    restore_initial()

def restore_initial():
    global signup_btn, login_btn   # 👈 ADD THIS LINE

    signup_btn = Button(
        main,
        text="Admin Signup",
        command=lambda: signup("Admin"),
        font=("Times New Roman", 12, "bold"),
        bg="#FAF7FB",
        fg="black",
        activebackground="#f9f9f9",
        activeforeground="white",
        width=18,
        height=2
    )
    signup_btn.place(x=100, y=200)

    login_btn = Button(
        main,
        text="Admin Login",
        command=lambda: login("Admin"),
        font=("Times New Roman", 12, "bold"),
        bg="#F1F3F4",
        fg="black",
        activebackground="#fafbfc",
        activeforeground="white",
        width=18,
        height=2
    )
    login_btn.place(x=100, y=270)

# ============================= MAIN WINDOW =============================

main = Tk()
main.title("Alzheimer System")

screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
main.geometry(f"{screen_width}x{screen_height}")

main.config(bg='#D8A7B1')

font = ('times', 18, 'bold')

title_text = " Neuro Swin-Cloud: A Hybrid Swin Transformer Framework for Volumetric MRI Analysis "

title = Label(main, text=title_text, bg="#FAF8F8", fg="black", font=font)
title.place(relx=0.5, y=10, anchor='n')

def scroll_title():
    global title_text
    title_text = title_text[1:] + title_text[0]
    title.config(text=title_text)
    main.after(150, scroll_title)

# scroll_title()

restore_initial()

main.mainloop()

