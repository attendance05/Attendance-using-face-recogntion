# collect_images.py
import cv2
import os

def collect_images(student_name, save_dir="dataset", num_images=10):
    person_dir = os.path.join(save_dir, student_name)
    os.makedirs(person_dir, exist_ok=True)
    cap = cv2.VideoCapture(0)
    print("Press SPACE to capture, Q to quit.")
    count = 0
    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, f"{student_name} - {count}/{num_images}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Capture Images", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # space key
            path = os.path.join(person_dir, f"{count+1}.jpg")
            cv2.imwrite(path, frame)
            print("Saved:", path)
            count += 1
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    name = input("Enter student full name (no special chars): ").strip()
    collect_images(name)
