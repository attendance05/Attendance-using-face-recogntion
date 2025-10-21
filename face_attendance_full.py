# face_attendance_full.py

import cv2, os, pickle, csv, smtplib
from datetime import datetime
from email.message import EmailMessage
from dotenv import load_dotenv


# -------------------- CONFIG --------------------
load_dotenv()
SENDER_EMAIL = os.getenv("GMAIL_USER")
APP_PASSWORD = os.getenv("GMAIL_APP_PASS")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")  # your email or teacher's email
DATASET_DIR = "dataset"
MODEL_FILE = "lbph_model.yml"
LABEL_FILE = "labels.pickle"
ATTENDANCE_DIR = "attendance"
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)
NUM_IMAGES = 10   # images per student
CONF_THRESHOLD = 70  # LBPH confidence threshold
# ------------------------------------------------

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ------------------ STEP 1: Collect Images ------------------
def collect_images(student_name):
    person_dir = os.path.join(DATASET_DIR, student_name)
    os.makedirs(person_dir, exist_ok=True)
    cap = cv2.VideoCapture(0)
    print(f"[INFO] Capturing {NUM_IMAGES} images for {student_name}. Press SPACE to capture, Q to quit.")
    count = 0
    while count < NUM_IMAGES:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, f"{student_name} - {count}/{NUM_IMAGES}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Capture Images", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            path = os.path.join(person_dir, f"{count+1}.jpg")
            cv2.imwrite(path, frame)
            print("Saved:", path)
            count += 1
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

# ------------------ STEP 2: Train LBPH Recognizer ------------------
def train_recognizer():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []
    label_ids = {}
    current_id = 0

    for student_name in os.listdir(DATASET_DIR):
        person_dir = os.path.join(DATASET_DIR, student_name)
        if not os.path.isdir(person_dir):
            continue
        if student_name not in label_ids:
            label_ids[student_name] = current_id
            current_id += 1
        label_id = label_ids[student_name]

        for image_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, image_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            for (x, y, w, h) in faces_rects:
                face = gray[y:y+h, x:x+w]
                faces.append(face)
                labels.append(label_id)

    if faces and labels:
        recognizer.train(faces, cv2.numpy.array(labels))
        recognizer.save(MODEL_FILE)
        with open(LABEL_FILE, "wb") as f:
            pickle.dump(label_ids, f)
        print("[INFO] Training complete.")
    else:
        print("[WARNING] No faces found. Add students first.")
    return recognizer

# ------------------ STEP 3: Real-time Attendance ------------------
def mark_attendance(recognizer):
    with open(LABEL_FILE, "rb") as f:
        labels = pickle.load(f)
    labels = {v:k for k,v in labels.items()}
    attendance_file = os.path.join(ATTENDANCE_DIR, f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    marked = set()
    cap = cv2.VideoCapture(0)
    print("[INFO] Starting attendance. Press Q to quit.")

    with open(attendance_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Timestamp"])

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces_rects:
            face = gray[y:y+h, x:x+w]
            label_id, conf = recognizer.predict(face)
            if conf < CONF_THRESHOLD:
                name = labels[label_id]
            else:
                name = "Unknown"

            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            if name != "Unknown" and name not in marked:
                marked.add(name)
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(attendance_file, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([name, ts])
                print(f"[MARKED] {name} at {ts}")

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Attendance saved to", attendance_file)
    return attendance_file

# ------------------ STEP 4: Send Email ------------------
def send_email(attachment_path):
    msg = EmailMessage()
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg["Subject"] = "Attendance Report"
    msg.set_content("Please find attached attendance.")

    with open(attachment_path, "rb") as f:
        data = f.read()
        filename = os.path.basename(attachment_path)
    msg.add_attachment(data, maintype="text", subtype="csv", filename=filename)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(SENDER_EMAIL, APP_PASSWORD)
        smtp.send_message(msg)
    print("[INFO] Attendance emailed to", RECEIVER_EMAIL)

# ------------------ MAIN ------------------
if __name__ == "__main__":
    while True:
        print("\n1. Add student / capture images")
        print("2. Train recognizer")
        print("3. Mark attendance & send email automatically")
        print("4. Exit")
        choice = input("Enter choice: ").strip()
        if choice == "1":
            name = input("Enter student name: ").strip()
            collect_images(name)
        elif choice == "2":
            recognizer = train_recognizer()
        elif choice == "3":
            try:
                recognizer
            except NameError:
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                recognizer.read(MODEL_FILE)
            csv_file = mark_attendance(recognizer)
            send_email(csv_file)  # email is sent automatically here
        elif choice == "4":
            break
        else:
            print("Invalid choice. Try again.")
