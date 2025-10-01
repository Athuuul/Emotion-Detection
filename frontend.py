import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont
import io
import pandas as pd
import cv2
from tensorflow.keras.models import load_model
import numpy as np
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av

model = load_model("best_emotion_model.h5")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
emotion_labels = ('angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral')

st.title("Emotion Detection System")

option = st.radio("Select Input:", ["Upload Image", "Live Webcam Detection"])

BACKEND_URL = "http://127.0.0.1:8000/predict/"

def display_results(image, result):
    """
    Draw bounding boxes on image and display confidence charts.
    """
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    for face in result:
        x, y, w, h = face['box']
        emotion = face['emotion']
        confidence = face['confidence']
        
        draw.rectangle([x, y, x+w, y+h], outline="red", width=2)
        text = f"{emotion} ({confidence}%)"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        draw.rectangle([x, y - text_height, x + text_width, y], fill="red")
        draw.text((x, y - text_height), text, fill="white", font=font)

    st.image(image, caption="Image with Emotion Detection", use_container_width=True)

    if len(result) == 1:
        st.subheader("Confidence Scores")
        st.bar_chart(pd.DataFrame({
            "Confidence (%)": [face['confidence'] for face in result]
        }, index=[face['emotion'] for face in result]))
    elif len(result) > 1:
        st.subheader("Confidence Scores per Face")
        for i, face in enumerate(result):
            st.write(f"Face {i+1} - **{face['emotion']}** ({face['confidence']}%)")
            st.bar_chart(pd.DataFrame(
                {"Confidence (%)": [face['confidence']]},
                index=[face['emotion']]
            ))


class EmotionDetector(VideoProcessorBase):
    def __init__(self):
        """
        Initialize the EmotionDetector with the model, face cascade, and emotion labels.
        """
        self.model = model
        self.face_cascade = face_cascade
        self.emotion_labels = emotion_labels

    def recv(self, frame):
        """
        Process a video frame to detect faces and emotions, drawing bounding boxes and labels.

        Args:
            frame: The input video frame.

        Returns:
            av.VideoFrame: The processed frame with detections.
        """
        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48,48))
            roi_gray = roi_gray.astype("float") / 255.0
            roi_gray = np.expand_dims(roi_gray, axis=0)
            roi_gray = np.expand_dims(roi_gray, axis=-1)

            preds = self.model.predict(roi_gray)
            max_index = np.argmax(preds[0])
            emotion = self.emotion_labels[max_index]
            confidence = float(np.max(preds[0]) * 100)

            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
            text = f"{emotion} ({confidence:.1f}%)"
            cv2.putText(img, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

if option == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Predict Emotion"):
            try:
                uploaded_file.seek(0, 2)
                file_size = uploaded_file.tell()
                uploaded_file.seek(0)

                if file_size == 0:
                    st.error("Uploaded file is empty. Please select a valid image.")
                    st.stop()

                files = {"file": (uploaded_file.name, uploaded_file, "image/jpeg")}
                response = requests.post(BACKEND_URL, files=files)
                response.raise_for_status()

                result = response.json()

                if "message" in result:
                    st.warning(result["message"])
                else:
                    display_results(image, result)

            except requests.exceptions.RequestException as e:
                st.error(f"Request failed: {e}")
            except ValueError:
                st.error("Invalid response from server. Make sure FastAPI is running and returning JSON.")

elif option == "Live Webcam Detection":
    st.write("Live emotion detection from webcam. Emotions are detected in real-time without capturing images.")
    webrtc_streamer(
        key="emotion-detection",
        video_processor_factory=EmotionDetector,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
    )
