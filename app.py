from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_model("best_emotion_model.h5")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
emotion_labels = ('angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral')

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Predict emotions from an uploaded image.

    Args:
        file (UploadFile): The uploaded image file.

    Returns:
        list: List of dictionaries containing emotion, confidence, and bounding box for each detected face.
              Or a dict with message if no face detected.
    """
    try:
        contents = await file.read()

        if not contents:
            logger.error("Uploaded file is empty")
            raise HTTPException(status_code=400, detail="Uploaded file is empty. Please upload a valid image.")

        np_arr = np.frombuffer(contents, np.uint8)

        if np_arr.size == 0:
            logger.error("Failed to convert file content to NumPy array")
            raise HTTPException(status_code=400, detail="Invalid file content. Please upload a valid image.")

        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            logger.error("Failed to decode image with OpenCV")
            raise HTTPException(status_code=400, detail="Cannot decode image. Make sure you uploaded a valid image file.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        results = []

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48,48))
            roi_gray = roi_gray.astype("float") / 255.0
            roi_gray = np.expand_dims(roi_gray, axis=0)
            roi_gray = np.expand_dims(roi_gray, axis=-1)

            preds = model.predict(roi_gray)
            max_index = np.argmax(preds[0])
            emotion = emotion_labels[max_index]
            confidence = float(np.max(preds[0]) * 100)

            results.append({
                "emotion": emotion,
                "confidence": round(confidence, 2),
                "box": [int(x), int(y), int(w), int(h)]
            })

        if not results:
            return {"message": "No face detected"}

        return results

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail="An unexpected error occurred while processing the image.")
