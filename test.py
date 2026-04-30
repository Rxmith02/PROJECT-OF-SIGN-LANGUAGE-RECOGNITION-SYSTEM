import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/gesture_model.h5")
labels = np.load("models/labels.npy")

mp_hands = mp.solutions.hands

SEQ_LEN = 30
seq = []

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1) as hands:
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            coords = []
            for p in result.multi_hand_landmarks[0].landmark:
                coords.extend([p.x, p.y, p.z])
            seq.append(coords)

            if len(seq) == SEQ_LEN:
                arr = np.array(seq).reshape(1, SEQ_LEN, 63)
                pred = model.predict(arr)[0]
                idx = np.argmax(pred)
                gesture = labels[idx]
                seq = []
                cv2.putText(frame, gesture, (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

        cv2.imshow("Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
