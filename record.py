import cv2
import mediapipe as mp
import numpy as np
import os
import time

mp_hands = mp.solutions.hands

GESTURES = ["hello", "thanks", "ok", "love", "sorry"]

if not os.path.exists("data"):
    os.makedirs("data")

for g in GESTURES:
    os.makedirs(f"data/{g}", exist_ok=True)

def record(label):
    cap = cv2.VideoCapture(0)
    print(f"Recording gesture: {label}")
    print("Starting in 3 seconds...")
    time.sleep(3)

    seq = []
    SEQ_LEN = 30

    with mp_hands.Hands(max_num_hands=1) as hands:
        while len(seq) < SEQ_LEN:
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                coords = []
                for p in lm.landmark:
                    coords.extend([p.x, p.y, p.z])
                seq.append(coords)

            cv2.imshow("Recording", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    arr = np.array(seq)
    filename = f"data/{label}/{int(time.time())}.npy"
    np.save(filename, arr)
    print("Saved:", filename)

print("Choose gesture to record:")
for i, g in enumerate(GESTURES):
    print(i, g)

idx = int(input("Enter number: "))
record(GESTURES[idx])
