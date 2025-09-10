import sqlite3
import pandas as pd
import cv2
import numpy as np

FACE_CASCADE_PATH = 'models/haarcascade_frontalface_default.xml'

face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

def connect_db(db_path='songs.sqlite'):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql('SELECT * FROM songs', conn)
    conn.close()
    return df

def recommend_songs(emotion, df, n=7):
    if emotion == 'Happy':
        filtered = df[df['genres']=='cheerful']
    elif emotion == 'Sad':
        filtered = df[df['genres']=='sombre']
    else:
        filtered = df
    filtered = filtered.sort_values('popularity', ascending=False)
    top = filtered.head(n)
    out = []
    for _, r in top.iterrows():
        name = f"{r['track_name']} - {r['artist_name']}"
        url = f"https://open.spotify.com/track/{r['track_id']}"
        out.append({'name': name, 'url': url})
    return out

def detect_face_and_preprocess(img_rgb, size=(48,48)):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    if len(faces) == 0:
        return None
    x,y,w,h = faces[0]
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, size)
    face = face.astype('float32') / 255.0
    face = np.expand_dims(face, axis=(0,-1)) 
    return face
