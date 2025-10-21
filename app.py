# app.py
import streamlit as st
import cv2
import os, pickle
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv
import smtplib
from email.message import EmailMessage

load_dotenv()

# Email credentials
SENDER_EMAIL = os.getenv("GMAIL_USER")
APP_PASSWORD = os.getenv("GMAIL_APP_PASS")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")

# Paths
DATASET_DIR = "dataset"
ATTENDANCE_DIR = "attendance"
MODEL_FILE = "lbph_model.yml"
LABEL_FILE = "labels.pickle"
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

st.title("Face Recognition Attendance System")

menu = ["Add Student", "Train Recognizer", "Mark Attendance"]
choice = st.sidebar.selectbox("Menu", menu)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ---------------- Add Student ----------------
if choice == "Add Student":
    name = st.text_input("Enter student name")
    if st.button("Capture Images"):
        import cv2
        cap = cv2.VideoCapture(0)
        person_dir = os.path.join(DATASET_DIR, name)
        os.makedirs(person_dir, exist_ok=True)
        count = 0
        st.write("Press 'Space' to capture image, 'Q' to quit")
        while count < 10:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow("Capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                path = os.path.join(person_dir, f"{count+1}.jpg")
                cv2.imwrite(path, frame)
                st.write(f"Saved {path}")
                count += 1
            elif key == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        st.success(f"Captured {count} images for {name}")

# ---------------- Train Recognizer ----------------
elif choice == "Train Recognizer":
    import cv2
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []
    label_ids = {}
    current_id = 0

    for student_name in os.listdir(DATASET_DIR):
        person_dir = os.path.join(DATASET_DIR, student_name)
        if student_name not in label_ids:
            label_ids[student_name] = current_id
            current_id += 1
        label_id = label_ids[student_name]

        for image_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, image_name)
            img = cv2.imread(img_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces_rects = face_cascade.detectMultiScale(gray, 1.1, 5)
            for (x, y, w, h) in faces_rects:
                faces.append(gray[y:y+h, x:x+w])
                labels.append(label_id)

    recognizer.train(faces, cv2.numpy.array(labels))
    recognizer.save(MODEL_FILE)
    with open(LABEL_FILE, "wb") as f:
        pickle.dump(label_ids, f)
    st.success("Training complete!")

# ---------------- Mark Attendance ----------------
elif choice == "Mark Attendance":
    if st.button("Start Attendance"):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(MODEL_FILE)
        with open(LABEL_FILE, "rb") as f:
            labels = pickle.load(f)
        labels = {v:k for k,v in labels.items()}

        attendance_file = os.path.join(ATTENDANCE_DIR, f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        marked = set()
        cap = cv2.VideoCapture(0)
        st.write("Press 'Q' to quit attendance session")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_rects = face_cascade.detectMultiScale(gray, 1.1, 5)
            for (x, y, w, h) in faces_rects:
                face = gray[y:y+h, x:x+w]
                label_id, conf = recognizer.predict(face)
                if conf < 70:
                    name = labels[label_id]
                else:
                    name = "Unknown"

                cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

                if name != "Unknown" and name not in marked:
                    marked.add(name)
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(attendance_file, "a", newline="") as f:
                        import csv
                        writer = csv.writer(f)
                        writer.writerow([name, ts])
        cap.release()
        cv2.destroyAllWindows()
        st.success(f"Attendance saved to {attendance_file}")

        # Email automatically
        try:
            msg = EmailMessage()
            msg["From"] = SENDER_EMAIL
            msg["To"] = RECEIVER_EMAIL
            msg["Subject"] = "Attendance Report"
            msg.set_content("Please find attached attendance.")
            with open(attendance_file, "rb") as f:
                data = f.read()
                msg.add_attachment(data, maintype="text", subtype="csv", filename=os.path.basename(attendance_file))
            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
                smtp.login(SENDER_EMAIL, APP_PASSWORD)
                smtp.send_message(msg)
            st.success(f"Attendance emailed to {RECEIVER_EMAIL}")
        except Exception as e:
            st.error(f"Failed to send email: {e}")
