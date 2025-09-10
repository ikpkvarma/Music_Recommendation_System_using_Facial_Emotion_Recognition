from flask import Flask, render_template, request, jsonify
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import os
from utils import connect_db, recommend_songs, detect_face_and_preprocess
import cv2


USE_MODEL = False 
MODEL_PATH = 'models/fernet.h5'
SMILE_CASCADE_PATH = 'models/haarcascade_smile.xml'  # included in OpenCV data or download

app = Flask(__name__)

# Load ML model once if required
model = None
if USE_MODEL:
    from keras.models import load_model
    model = load_model(MODEL_PATH, compile=False)
    LABELS = ['Happy', 'Sad'] 

# Load smile cascade for quick demo
smile_cascade = None
if not USE_MODEL:
    if os.path.exists(SMILE_CASCADE_PATH):
        smile_cascade = cv2.CascadeClassifier(SMILE_CASCADE_PATH)
    else:
        smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

@app.route('/')
def index():
    return render_template('index.html')

def predict_emotion_from_pil(img_pil):
    img_rgb = np.array(img_pil.convert('RGB'))
    if USE_MODEL and model is not None:
        face = detect_face_and_preprocess(img_rgb, size=(48,48))
        if face is None:
            return None
        pred = model.predict(face)
        idx = int(np.argmax(pred, axis=1)[0])
        return LABELS[idx]
    else:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        faces = cv2.CascadeClassifier('models/haarcascade_frontalface_default.xml')\
                    .detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            return None
        x,y,w,h = faces[0]
        roi_gray = gray[y:y+h, x:x+w]
        smiles = smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.8, minNeighbors=20)
        if len(smiles) > 0:
            return 'Happy'
        else:
            return 'Sad'

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.get('image')
    if not data:
        return jsonify({'error': 'No image sent'}), 400
    try:
        header, encoded = data.split(',', 1)
    except ValueError:
        return jsonify({'error': 'Malformed image data'}), 400
    img_bytes = base64.b64decode(encoded)
    img = Image.open(BytesIO(img_bytes)).convert('RGB')
    emotion = predict_emotion_from_pil(img)
    if emotion is None:
        return jsonify({'error': 'No face detected'}), 200
    df = connect_db()
    songs = recommend_songs(emotion, df)
    return jsonify({'emotion': emotion, 'songs': songs})

if __name__ == '__main__':
    app.run(debug=True)
