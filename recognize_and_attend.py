# recognize_and_attend.py
import cv2, os, pickle, csv
from datetime import datetime

model_path = "lbph_model.yml"
labels_path = "labels.pickle"
attendance_dir = "attendance"
os.makedirs(attendance_dir, exist_ok=True)
attendance_file = os.path.join(attendance_dir, f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_path)

with open(labels_path, "rb") as f:
    labels = pickle.load(f)
# Reverse mapping id -> name
labels = {v:k for k,v in labels.items()}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

marked = set()

# CSV file setup
with open(attendance_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Timestamp"])

cap = cv2.VideoCapture(0)
print("[INFO] Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    for (x, y, w, h) in faces_rects:
        face = gray[y:y+h, x:x+w]
        label_id, conf = recognizer.predict(face)
        if conf < 70:  # confidence threshold
            name = labels[label_id]
        else:
            name = "Unknown"

        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"{name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        if name != "Unknown" and name not in marked:
            marked.add(name)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(attendance_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([name, ts])
            print(f"[MARKED] {name} at {ts}")

    cv2.imshow("Attendance", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Attendance saved to", attendance_file)
