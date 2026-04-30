# capture_landmarks.py
import cv2
import mediapipe as mp
import json
import os
from datetime import datetime

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
out_dir = "data_samples"
os.makedirs(out_dir, exist_ok=True)

gesture = input("Enter gesture name (one word, no spaces): ").strip()
person = input("Your name/id: ").strip()

print("Press 'r' to record 2 seconds of the gesture. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("No camera frame. Check your camera.")
        break
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)
    if result.multi_hand_landmarks:
        for lm in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
    cv2.imshow("Frame - press 'r' to record, 'q' to quit", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'):
        print("Recording 2 seconds...")
        t0 = datetime.now()
        recorded = []
        while (datetime.now() - t0).seconds < 2:
            ret, frame = cap.read()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(frame_rgb)
            if result.multi_hand_landmarks:
                lm = result.multi_hand_landmarks[0]
                coords = []
                for p in lm.landmark:
                    coords.extend([p.x, p.y, p.z])
                recorded.append(coords)
        fname = f"{gesture}_{person}_{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
        with open(os.path.join(out_dir, fname), "w") as f:
            json.dump(recorded, f)
        print("Saved", fname)
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()