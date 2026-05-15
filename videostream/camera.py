from keras.applications.mobilenet_v2 import preprocess_input
from keras.utils import img_to_array
from keras.models import load_model
import imutils
from imutils.video import VideoStream
import numpy as np
import cv2
import os
from django.conf import settings
import time


class VideoCamera(object):

    def __init__(self):
        # Load face detector model
        self.prototxtPath = os.path.join(settings.BASE_DIR, 'face_detector/deploy.prototxt')
        self.weightsPath = os.path.join(settings.BASE_DIR, 'face_detector/res10_300x300_ssd_iter_140000.caffemodel')

        if not os.path.exists(self.prototxtPath) or not os.path.exists(self.weightsPath):
            raise FileNotFoundError("Face detector model files not found")

        self.faceNet = cv2.dnn.readNet(self.prototxtPath, self.weightsPath)

        # Load the face mask detector model from disk
        mask_model_path = os.path.join(settings.BASE_DIR, 'face_detector/mask_detector.model')
        if not os.path.exists(mask_model_path):
            raise FileNotFoundError("Mask detector model file not found")

        self.maskNet = load_model(mask_model_path)
        print("[INFO] Face mask detector model loaded successfully")

        # Initialize the video stream and allow the camera sensor to warm up
        print("[INFO] Starting video stream...")
        self.video = VideoStream(src=0)
        self.video.start()
        time.sleep(2.0)


    def __del__(self):
        if hasattr(self, 'video'):
            self.video.stop()
    
    def detect_and_predict_mask(self, frame):
        # faceNet is to detect the face and maskNet is the classifier
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))

        # Pass the blob to detect the face
        self.faceNet.setInput(blob)
        detections = self.faceNet.forward()

        # List of faces, their locations, and corresponding predictions
        faces = []
        locs = []
        preds = []

        # Loop over the detections
        for i in range(0, detections.shape[2]):
            # Extract the confidence (probability) associated with the detection
            confidence = detections[0, 0, i, 2]

            # Filter detections with confidence greater than threshold
            if confidence > 0.5:
                # Compute the x,y coordinates for the bounding box
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype('int')

                # Ensure bounding boxes fall within frame dimensions
                (startX, startY) = (max(0, startX), max(0, startY))
                (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

                # Extract ROI, convert BGR to RGB, and resize to 224x224
                face = frame[startY:endY, startX:endX]
                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face = cv2.resize(face, (224, 224))
                face = img_to_array(face)
                face = preprocess_input(face)

                faces.append(face)
                locs.append((startX, startY, endX, endY))

        # Make batch predictions on all faces
        if len(faces) > 0:
            faces = np.array(faces, dtype='float32')
            preds = self.maskNet.predict(faces, batch_size=32)

        return (locs, preds)

    
    def get_frame(self):
        frame = self.video.read()

        if frame is None:
            # Return a blank frame if camera read fails
            blank = np.zeros((300, 400, 3), dtype=np.uint8)
            cv2.putText(blank, "Camera not available", (50, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            ret, jpeg = cv2.imencode('.jpg', blank)
            return jpeg.tobytes()

        frame = imutils.resize(frame, width=400)
        (locs, preds) = self.detect_and_predict_mask(frame)

        for (box, pred) in zip(locs, preds):
            # Unpack the bounding box and predictions
            (startX, startY, endX, endY) = box
            (mask, withoutMask) = pred

            # Determine the class label and color for bounding box
            label = "Mask" if mask > withoutMask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

            # Include the probability in the label
            label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)

            # Display the label and bounding box on the frame
            cv2.putText(frame, label, (startX, startY - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()
