from ultralytics import YOLO
import cv2

print("LIVE FIRE & SMOKE DETECTION STARTED")

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Open laptop camera (0 = default webcam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot access camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Run detection
    results = model(frame)

    for r in results:
        frame = r.plot()

    cv2.imshow("Fire & Smoke Detection - LIVE", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
