import customtkinter as ctk
import cv2
import threading
from PIL import Image, ImageTk
import pickle
import mediapipe as mp

# ---------------------- Load Model ----------------------
with open("gesture_model.pkl", "rb") as f:
    model = pickle.load(f)

labels = model.classes_

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

running = False
camera_running = False


# ---------------------- Detection Threads ----------------------
def start_camera():
    global running, camera_running
    camera_running = True
    running = False

    prediction_label.configure(text="")
    video_label.configure(image=None)

    cap = cv2.VideoCapture(0)

    while camera_running:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.resize(frame, (900, 550))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))

        video_label.configure(image=img)
        video_label.image = img

    cap.release()


def start_detection():
    global running, camera_running
    running = True
    camera_running = False

    prediction_label.configure(text="")
    video_label.configure(image=None)

    cap = cv2.VideoCapture(0)

    while running:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.resize(frame, (900, 550))

        # Process for mediapipe
        rgb_for_mediapipe = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb_for_mediapipe)

        detection_text = ""

        if res.multi_hand_landmarks:
            for hand in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                coords = []
                for lm in hand.landmark:
                    coords.extend([lm.x, lm.y, lm.z])

                if len(coords) == 63:
                    detection_text = model.predict([coords])[0]

        prediction_label.configure(text=detection_text)

        # FIX: Display updated frame (with landmarks)
        rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb_display))

        video_label.configure(image=img)
        video_label.image = img

    cap.release()


def stop_camera():
    global camera_running, running
    camera_running = False
    running = False

    video_label.configure(image=None)
    video_label.image = None

    prediction_label.configure(text="Thank you!")


def stop_detection():
    global running, camera_running
    running = False
    camera_running = False

    video_label.configure(image=None)
    video_label.image = None
    prediction_label.configure(text="")


def exit_app():
    stop_detection()
    app.destroy()


# ---------------------- UI Setup ----------------------
ctk.set_appearance_mode("dark")

app = ctk.CTk()
app.title("Sign Language Detection System")
app.geometry("1280x720")

BACKGROUND = "#2A1B3D"  # dark lavender purple


# ---------------------- Navigation Pages ----------------------
def clear_main():
    for widget in main_area.winfo_children():
        widget.destroy()


def show_home():
    clear_main()

    home = ctk.CTkFrame(main_area, fg_color=BACKGROUND)
    home.pack(fill="both", expand=True)

    text = (
        "WELCOME TO THE SIGN LANGUAGE DETECTION SYSTEM\n\n"
        "This system allows real-time gesture recognition.\n\n"
        "GUIDELINES:\n"
        "• Keep your hand clearly visible\n"
        "• Maintain good lighting\n"
        "• Hold your gesture steady\n"
        "• Avoid background movement\n\n"
        "FEATURES:\n"
        "• Real-time gesture detection\n"
        "• High-accuracy trained ML model\n"
        "• MediaPipe hand tracking engine\n\n"
        "TIPS:\n"
        "• Keep your palm open for better detection\n"
        "• Stretch fingers for clarity\n"
        "• Sit in front of a bright source\n"
        "• Center your hand in the frame"
    )

    label = ctk.CTkLabel(
        home,
        text=text,
        font=("Poppins", 26, "bold"),
        text_color="white",
        justify="left"
    )
    label.pack(expand=True, fill="both", padx=40, pady=40)


def show_detection():
    clear_main()

    global video_label, prediction_label

    center = ctk.CTkFrame(main_area, fg_color=BACKGROUND)
    center.pack(side="left", fill="both", expand=True, padx=20, pady=20)

    prediction_label = ctk.CTkLabel(
        center,
        text="",
        font=("Poppins", 50, "bold"),
        text_color="white",
        fg_color="#3A275A",
        corner_radius=20,
        width=600,
        height=80
    )
    prediction_label.pack(pady=25)

    video_label = ctk.CTkLabel(center, text="", width=900, height=550)
    video_label.pack(expand=True, pady=10)

    right_panel = ctk.CTkFrame(main_area, fg_color="#201431", width=240)
    right_panel.pack(side="right", fill="y", padx=10, pady=20)

    btn_font = ("Poppins", 22, "bold")

    ctk.CTkButton(
        right_panel, text="Start Camera", height=60, width=200,
        font=btn_font,
        command=lambda: threading.Thread(target=start_camera).start()
    ).pack(pady=20)

    ctk.CTkButton(
        right_panel, text="Start Detection", height=60, width=200,
        font=btn_font, fg_color="#3F66FF",
        command=lambda: threading.Thread(target=start_detection).start()
    ).pack(pady=20)

    ctk.CTkButton(
        right_panel, text="Stop Camera", height=60, width=200,
        font=btn_font, fg_color="#FF5C5C",
        command=stop_camera
    ).pack(pady=20)

    ctk.CTkButton(
        right_panel, text="Stop Detection", height=60, width=200,
        font=btn_font, fg_color="#AA3EFF",
        command=stop_detection
    ).pack(pady=20)


def show_about():
    clear_main()

    about = ctk.CTkFrame(main_area, fg_color=BACKGROUND)
    about.pack(fill="both", expand=True)

    text = (
        "ABOUT THIS PROJECT\n\n"
        "This system uses:\n"
        "• Python\n"
        "• OpenCV\n"
        "• MediaPipe\n"
        "• Machine Learning Model\n\n"
        "Real-time detection with high accuracy.\n"
        "Designed for clean UI + smooth performance.\n\n"
        "Created by: Ramith"
    )

    label = ctk.CTkLabel(
        about, text=text, font=("Poppins", 28, "bold"),
        justify="center", text_color="white"
    )
    label.pack(expand=True)


# ---------------------- Layout ----------------------
background = ctk.CTkFrame(app, fg_color=BACKGROUND)
background.pack(fill="both", expand=True)

top = ctk.CTkFrame(background, fg_color="#180F27", height=80)
top.pack(fill="x")

nav_font = ("Poppins", 26, "bold")

ctk.CTkButton(top, text="HOME", width=200, height=60, font=nav_font,
              command=show_home).pack(side="left", padx=20, pady=10)

ctk.CTkButton(top, text="DETECTION", width=220, height=60, font=nav_font,
              command=show_detection).pack(side="left", padx=20)

ctk.CTkButton(top, text="ABOUT", width=200, height=60, font=nav_font,
              command=show_about).pack(side="left", padx=20)

main_area = ctk.CTkFrame(background, fg_color=BACKGROUND, corner_radius=20)
main_area.pack(fill="both", expand=True, padx=20, pady=20)

show_home()

app.mainloop()
