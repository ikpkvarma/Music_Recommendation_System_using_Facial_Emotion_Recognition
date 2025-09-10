# Music Recommendation System based on Facial Emotion Recognition

This project is a Flask web application that detects a person’s facial emotion through the webcam and then recommends songs that match the mood.
It uses a convolutional neural network (built with TensorFlow/Keras) for emotion classification and OpenCV for face detection.

## Getting Started

1. **Set up a virtual environment**
   Create a virtual environment in the project folder and activate it. This keeps your project’s dependencies separate from the rest of your system.

   * Windows PowerShell:
     .\venv\Scripts\Activate.ps1

2. **Install dependencies**
   Once the virtual environment is active, install all the required Python libraries:
   pip install -r requirements.txt

3. **Train the model (optional)**
   If you want to train your own facial emotion model instead of using the existing one, run:
   python train_fernet.py

4. **Run the application**
   Start the Flask server:
   python app.py
   Then open your browser and go to:
   http://127.0.0.1:5000


    ## Project Structure


    app.py                 # Flask backend
    train_fernet.py        # Model training script
    utils.py               # Database and preprocessing helpers
    models/                # Saved model files
    static/                # CSS, JS, and other static assets
    templates/             # HTML templates
    requirements.txt       # Python dependencies


    ## How it Works

    1. The browser captures an image from the webcam.
    2. The backend processes the image, detects the face, and runs it through the trained CNN model to classify the emotion.
    3. Based on the detected emotion, the system recommends a list of songs from the database.

