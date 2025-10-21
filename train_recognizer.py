# train_recognizer.py
import cv2
import os
import numpy as np

dataset_dir = "dataset"
model_save_path = "lbph_model.yml"

recognizer = cv2.face.LBPHFaceRecognizer_create()
faces = []
labels = []
label_ids = {}
current_id = 0

# Use Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

for student_name in os.listdir(dataset_dir):
    person_dir = os.path.join(dataset_dir, student_name)
    if not os.path.isdir(person_dir):
        continue
    if student_name not in label_ids:
        label_ids[student_name] = current_id
        current_id += 1
    label_id = label_ids[student_name]

    for image_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, image_name)
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces_rects:
            face = gray[y:y+h, x:x+w]
            faces.append(face)
            labels.append(label_id)

recognizer.train(faces, np.array(labels))
recognizer.save(model_save_path)

# Save label mapping
import pickle
with open("labels.pickle", "wb") as f:
    pickle.dump(label_ids, f)

print("[INFO] Training complete. Model saved as", model_save_path)
