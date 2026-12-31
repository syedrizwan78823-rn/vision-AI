import tkinter as tk
from tkinter import filedialog
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import cv2
from ultralytics import YOLO
from PIL import Image, ImageTk


# ================= MAIN WINDOW =================

root = tk.Tk()
root.title("VisionAI | Object Detection")
root.geometry("950x720")
root.configure(bg="#080808")
root.resizable(False, False)

BG = "#080808"
CARD = "#151515"
WHITE = "#FFFFFF"
GREY = "#A0A0A0"
DARK_GREY = "#303030"

model = YOLO("yolo26n.pt")

cap = None
camera_running = False
camera_job = None

# ================= VIDEO VARIABLES =================

video_cap = None
video_running = False
video_job = None
video_path = None
video_fps = 30

video_peak_stats = Counter()
video_peak_total = 0
video_started_at = None

# ================= DETECTION HISTORY =================

HISTORY_FILE = Path("detection_history.json")

detection_history = []

session_peak_stats = Counter()
session_peak_total = 0
session_started_at = None


# ================= HISTORY FUNCTIONS =================

def load_detection_history():

    global detection_history

    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r") as file:
                detection_history = json.load(file)

        except (json.JSONDecodeError, OSError):
            detection_history = []


def save_detection_history():

    try:
        with open(HISTORY_FILE, "w") as file:
            json.dump(detection_history, file, indent=4)

    except OSError as error:
        print("Could not save detection history:", error)


def save_current_session():

    global session_started_at
    global session_peak_stats, session_peak_total

    if session_started_at is None:
        return

    detection_history.append({
        "date_time": session_started_at,
        "source": "Webcam",
        "total_objects": session_peak_total,
        "object_counts": dict(session_peak_stats)
    })

    save_detection_history()

    session_started_at = None
    session_peak_stats = Counter()
    session_peak_total = 0


load_detection_history()


# ================= HEADER =================

header = tk.Frame(root, bg="#111111", height=75)
header.pack(fill="x")
header.pack_propagate(False)

logo = tk.Label(
    header,
    text="◈  VISION AI",
    font=("Arial", 19, "bold"),
    fg=WHITE,
    bg="#111111"
)
logo.pack(side="left", padx=35)

version = tk.Label(
    header,
    text="OBJECT DETECTION SYSTEM  |  V1.0",
    font=("Arial", 9, "bold"),
    fg=GREY,
    bg="#111111"
)
version.pack(side="right", padx=35)


# ================= MAIN CONTENT =================

main = tk.Frame(root, bg=BG)
main.pack(fill="both", expand=True)

heading = tk.Label(
    main,
    text="See the world differently.",
    font=("Arial", 30, "bold"),
    fg=WHITE,
    bg=BG
)
heading.pack(pady=(35, 10))

subtitle = tk.Label(
    main,
    text="Choose an input source to start intelligent object detection.",
    font=("Arial", 12),
    fg=GREY,
    bg=BG
)
subtitle.pack(pady=(0, 20))

status = tk.Label(
    main,
    text="●  SYSTEM READY",
    font=("Arial", 10, "bold"),
    fg=WHITE,
    bg=BG
)
status.pack(pady=(0, 20))


# ================= BUTTON CARDS =================

cards_frame = tk.Frame(main, bg=BG)
cards_frame.pack(pady=5)


def create_card(icon, title, description, button_text):

    card = tk.Frame(
        cards_frame,
        bg=CARD,
        width=250,
        height=250,
        highlightthickness=1,
        highlightbackground=DARK_GREY
    )

    card.pack(side="left", padx=12)
    card.pack_propagate(False)

    tk.Label(
        card,
        text=icon,
        font=("Arial", 35),
        fg=WHITE,
        bg=CARD
    ).pack(pady=(25, 10))

    tk.Label(
        card,
        text=title,
        font=("Arial", 16, "bold"),
        fg=WHITE,
        bg=CARD
    ).pack(pady=5)

    tk.Label(
        card,
        text=description,
        font=("Arial", 9),
        fg=GREY,
        bg=CARD
    ).pack(pady=5)

    button = tk.Button(
        card,
        text=button_text,
        font=("Arial", 10, "bold"),
        bg=WHITE,
        fg="#080808",
        activebackground="#D0D0D0",
        activeforeground="#080808",
        relief="flat",
        bd=0,
        cursor="hand2",
        width=19,
        pady=10
    )

    button.pack(pady=18)

    def enter(event):
        button.configure(bg="#D0D0D0")
        card.configure(highlightbackground=WHITE)

    def leave(event):
        button.configure(bg=WHITE)
        card.configure(highlightbackground=DARK_GREY)

    button.bind("<Enter>", enter)
    button.bind("<Leave>", leave)

    return button


# ================= CAMERA DISPLAY =================

camera_frame = tk.Frame(
    main,
    bg="#111111",
    highlightbackground="#333333",
    highlightthickness=1
)

camera_label = tk.Label(
    camera_frame,
    bg="#111111",
    text="Camera Feed Will Appear Here",
    fg=WHITE,
    font=("Arial", 16)
)
camera_label.pack(padx=5, pady=5)

counter_label = tk.Label(
    camera_frame,
    text="Total Objects: 0",
    font=("Arial", 14, "bold"),
    fg=WHITE,
    bg="#111111"
)
counter_label.pack(pady=6)

stats_label = tk.Label(
    camera_frame,
    text="Waiting for detections...",
    font=("Arial", 12),
    fg="#00FF88",
    bg="#111111",
    justify="left"
)
stats_label.pack(pady=4)


# ================= CAMERA CONTROLS =================

controls_frame = tk.Frame(camera_frame, bg="#111111")
controls_frame.pack(pady=10)

start_button = tk.Button(
    controls_frame,
    text="START",
    font=("Arial", 9, "bold"),
    bg=WHITE,
    fg=BG,
    relief="flat",
    cursor="hand2",
    width=10,
    pady=8
)
start_button.pack(side="left", padx=5)

stop_button = tk.Button(
    controls_frame,
    text="STOP",
    font=("Arial", 9, "bold"),
    bg="#303030",
    fg=WHITE,
    relief="flat",
    cursor="hand2",
    width=10,
    pady=8
)
stop_button.pack(side="left", padx=5)

reset_button = tk.Button(
    controls_frame,
    text="RESET",
    font=("Arial", 9, "bold"),
    bg="#303030",
    fg=WHITE,
    relief="flat",
    cursor="hand2",
    width=10,
    pady=8
)
reset_button.pack(side="left", padx=5)

back_button = tk.Button(
    camera_frame,
    text="BACK TO MENU",
    font=("Arial", 10, "bold"),
    bg=WHITE,
    fg="#080808",
    activebackground="#D0D0D0",
    activeforeground="#080808",
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=8
)


# ================= VIDEO / IMAGE DETECTION SCREEN =================

detection_frame = tk.Frame(main, bg="#111111")

preview_label = tk.Label(
    detection_frame,
    text="Detection Preview",
    font=("Arial", 16, "bold"),
    fg=WHITE,
    bg="#111111"
)
preview_label.pack(pady=5)

display_label = tk.Label(
    detection_frame,
    text="Upload a video or image to begin",
    font=("Arial", 14),
    fg=GREY,
    bg="#111111"
)
display_label.pack(padx=10, pady=3)

detection_counter = tk.Label(
    detection_frame,
    text="Total Objects: 0",
    font=("Arial", 14, "bold"),
    fg=WHITE,
    bg="#111111"
)
detection_counter.pack(pady=3)

detection_stats = tk.Label(
    detection_frame,
    text="Waiting for detections...",
    font=("Arial", 12),
    fg="#00FF88",
    bg="#111111",
    justify="left"
)
detection_stats.pack(pady=3)


# ================= VIDEO CONTROLS =================

video_controls = tk.Frame(
    detection_frame,
    bg="#111111"
)
video_controls.pack(pady=10)

video_start_button = tk.Button(
    video_controls,
    text="START",
    font=("Arial", 9, "bold"),
    bg=WHITE,
    fg=BG,
    relief="flat",
    cursor="hand2",
    width=10,
    pady=8
)
video_start_button.pack(side="left", padx=5)

video_pause_button = tk.Button(
    video_controls,
    text="PAUSE",
    font=("Arial", 9, "bold"),
    bg="#303030",
    fg=WHITE,
    relief="flat",
    cursor="hand2",
    width=10,
    pady=8
)
video_pause_button.pack(side="left", padx=5)

video_reset_button = tk.Button(
    video_controls,
    text="RESET",
    font=("Arial", 9, "bold"),
    bg="#303030",
    fg=WHITE,
    relief="flat",
    cursor="hand2",
    width=10,
    pady=8
)
video_reset_button.pack(side="left", padx=5)

detection_back_button = tk.Button(
    detection_frame,
    text="BACK TO MENU",
    font=("Arial", 10, "bold"),
    bg=WHITE,
    fg=BG,
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=8
)
detection_back_button.pack(pady=5)


# ================= HISTORY SCREEN =================

history_frame = tk.Frame(main, bg=BG)

history_frame.grid_rowconfigure(1, weight=1)
history_frame.grid_columnconfigure(0, weight=1)

history_heading = tk.Label(
    history_frame,
    text="DETECTION HISTORY",
    font=("Arial", 26, "bold"),
    fg=WHITE,
    bg=BG
)

history_heading.grid(
    row=0,
    column=0,
    pady=15
)

history_content = tk.Frame(
    history_frame,
    bg=BG
)

history_content.grid(
    row=1,
    column=0,
    sticky="nsew"
)

history_back_button = tk.Button(
    history_frame,
    text="BACK TO MENU",
    font=("Arial", 10, "bold"),
    bg=WHITE,
    fg=BG,
    activebackground="#CCCCCC",
    activeforeground=BG,
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=8
)

history_back_button.grid(
    row=2,
    column=0,
    pady=12
)


# ================= WEBCAM DETECTION =================

def start_webcam():

    global cap, camera_running, camera_job
    global session_started_at, session_peak_stats, session_peak_total

    if camera_running:
        return

    if cap is None:

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():

            print("Cannot access webcam")

            cap.release()
            cap = None

            status.configure(text="● CAMERA NOT AVAILABLE")
            return

        session_started_at = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        session_peak_stats = Counter()
        session_peak_total = 0

    camera_running = True

    start_button.configure(state="disabled")
    stop_button.configure(state="normal")

    update_frame()


def pause_webcam():

    global camera_running, camera_job

    if not camera_running:
        return

    camera_running = False

    if camera_job is not None:

        try:
            root.after_cancel(camera_job)

        except tk.TclError:
            pass

        camera_job = None

    start_button.configure(state="normal")
    stop_button.configure(state="disabled")

    stats_label.configure(
        text="Detection paused."
    )


def reset_webcam():

    global session_peak_stats, session_peak_total

    session_peak_stats = Counter()
    session_peak_total = 0

    counter_label.configure(
        text="Total Objects: 0"
    )

    stats_label.configure(
        text="Statistics reset."
    )


def stop_webcam():

    global cap, camera_running, camera_job

    camera_running = False

    if camera_job is not None:

        try:
            root.after_cancel(camera_job)

        except tk.TclError:
            pass

        camera_job = None

    save_current_session()

    if cap is not None:

        cap.release()
        cap = None

    camera_frame.pack_forget()

    camera_label.configure(
        image="",
        text="Camera Feed Will Appear Here"
    )

    camera_label.imgtk = None

    counter_label.configure(text="Total Objects: 0")
    stats_label.configure(text="Waiting for detections...")

    start_button.configure(state="normal")
    stop_button.configure(state="normal")

    back_button.pack_forget()

    heading.pack(pady=(35, 10))
    subtitle.pack(pady=(0, 20))
    status.pack(pady=(0, 20))
    cards_frame.pack(pady=5)
    history_button.pack(pady=20)

    status.configure(text="● SYSTEM READY")


def open_webcam():

    heading.pack_forget()
    subtitle.pack_forget()
    status.pack_forget()
    cards_frame.pack_forget()
    history_button.pack_forget()

    camera_frame.pack(pady=8)
    back_button.pack(pady=8)

    start_webcam()


def update_frame():

    global cap, camera_running, camera_job, session_peak_total

    camera_job = None

    if not camera_running or cap is None:
        return

    ret, frame = cap.read()

    if not ret:

        stop_webcam()
        return

    try:

        results = model.predict(frame, verbose=False)
        annotated_frame = results[0].plot()

        object_count = len(results[0].boxes)

        counter_label.configure(
            text=f"Total Objects: {object_count}"
        )

        class_names = [
            model.names[int(box.cls[0])]
            for box in results[0].boxes
        ]

        object_stats = Counter(class_names)

        for name, count in object_stats.items():

            session_peak_stats[name] = max(
                session_peak_stats[name],
                count
            )

        session_peak_total = max(
            session_peak_total,
            object_count
        )

        stats_text = "\n".join(
            f"{name.title()}: {count}"
            for name, count in sorted(object_stats.items())
        )

        stats_label.configure(
            text=stats_text if stats_text else "No objects detected"
        )

        cv2.putText(
            annotated_frame,
            f"Objects Count: {object_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        frame_rgb = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )

        frame_rgb = cv2.resize(
            frame_rgb,
            (560, 315)
        )

        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        camera_label.imgtk = imgtk
        camera_label.configure(
            image=imgtk,
            text=""
        )

    except Exception as error:

        print("Detection error:", error)
        stop_webcam()
        return

    if camera_running and cap is not None:

        camera_job = root.after(
            20,
            update_frame
        )


# ================= CONTROL CONNECTIONS =================

start_button.configure(command=start_webcam)
stop_button.configure(command=pause_webcam)
reset_button.configure(command=reset_webcam)

back_button.configure(command=stop_webcam)


# ================= CREATE CARDS =================

webcam_btn = create_card(
    "◉",
    "Live Webcam",
    "Detect objects in real time",
    "OPEN WEBCAM"
)

video_btn = create_card(
    "▶",
    "Video Detection",
    "Analyze a recorded video",
    "UPLOAD VIDEO"
)

image_btn = create_card(
    "▧",
    "Image Detection",
    "Detect objects in an image",
    "UPLOAD IMAGE"
)


# ================= HISTORY BUTTON =================

history_button = tk.Button(
    main,
    text="VIEW DETECTION HISTORY",
    font=("Arial", 10, "bold"),
    bg="#151515",
    fg=WHITE,
    activebackground="#303030",
    activeforeground=WHITE,
    relief="flat",
    cursor="hand2",
    width=30,
    pady=12
)

history_button.pack(pady=20)


# ================= HISTORY DISPLAY =================

def refresh_history():

    for widget in history_content.winfo_children():
        widget.destroy()

    if not detection_history:

        tk.Label(
            history_content,
            text="No detection history available yet.",
            font=("Arial", 13),
            fg=GREY,
            bg=BG
        ).pack(pady=30)

        return

    for index, session in enumerate(reversed(detection_history), start=1):

        card = tk.Frame(
            history_content,
            bg=CARD,
            padx=20,
            pady=12
        )

        card.pack(fill="x", padx=35, pady=7)

        tk.Label(
            card,
            text=f"SESSION {index}",
            font=("Arial", 13, "bold"),
            fg=WHITE,
            bg=CARD
        ).pack(anchor="w")

        tk.Label(
            card,
            text=f"Source: {session.get('source', 'Webcam')}",
            font=("Arial", 11, "bold"),
            fg="#00FF88",
            bg=CARD
        ).pack(anchor="w", pady=3)

        tk.Label(
            card,
            text=f"Date: {session.get('date_time', 'Unknown')}",
            font=("Arial", 10),
            fg=GREY,
            bg=CARD
        ).pack(anchor="w", pady=3)

        tk.Label(
            card,
            text=f"Total Objects: {session.get('total_objects', 0)}",
            font=("Arial", 11, "bold"),
            fg=WHITE,
            bg=CARD
        ).pack(anchor="w", pady=3)

        object_counts = session.get("object_counts", {})

        details = ", ".join(
            f"{name.title()}: {count}"
            for name, count in object_counts.items()
        )

        tk.Label(
            card,
            text=f"Object Statistics: {details if details else 'No objects detected'}",
            font=("Arial", 10),
            fg="#00FF88",
            bg=CARD,
            wraplength=780,
            justify="left"
        ).pack(anchor="w", pady=3)


# ================= HISTORY NAVIGATION =================

def open_history():

    heading.pack_forget()
    subtitle.pack_forget()
    status.pack_forget()
    cards_frame.pack_forget()
    history_button.pack_forget()

    refresh_history()

    history_frame.pack(
        fill="both",
        expand=True
    )


def close_history():

    history_frame.pack_forget()

    heading.pack(pady=(35, 10))
    subtitle.pack(pady=(0, 20))
    status.pack(pady=(0, 20))
    cards_frame.pack(pady=5)
    history_button.pack(pady=20)

    status.configure(
        text="● SYSTEM READY"
    )


history_button.configure(command=open_history)
history_back_button.configure(command=close_history)


# ================= VIDEO DETECTION =================

def save_video_session():

    global video_started_at
    global video_peak_stats, video_peak_total

    if video_started_at is None:
        return

    detection_history.append({
        "date_time": video_started_at,
        "source": "Video",
        "total_objects": video_peak_total,
        "object_counts": dict(video_peak_stats)
    })

    save_detection_history()

    video_started_at = None
    video_peak_stats = Counter()
    video_peak_total = 0


def upload_video():

    global video_cap, video_path, video_fps
    global video_started_at, video_peak_stats, video_peak_total

    selected_path = filedialog.askopenfilename(
        title="Select a Video",
        filetypes=[
            ("Video Files", "*.mp4 *.avi *.mov *.mkv")
        ]
    )

    if not selected_path:
        return

    # Release previous video if one exists
    if video_cap is not None:

        video_cap.release()
        video_cap = None

    video_path = selected_path

    # Open selected video
    video_cap = cv2.VideoCapture(video_path)

    # Check whether video opened successfully
    if not video_cap.isOpened():

        print("Cannot open video")

        video_cap.release()
        video_cap = None

        return

    # Get original video FPS
    video_fps = video_cap.get(cv2.CAP_PROP_FPS)

    if video_fps <= 0:
        video_fps = 30

    video_started_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    video_peak_stats = Counter()
    video_peak_total = 0

    heading.pack_forget()
    subtitle.pack_forget()
    status.pack_forget()
    cards_frame.pack_forget()
    history_button.pack_forget()

    camera_frame.pack_forget()
    detection_frame.pack(pady=8)

    preview_label.configure(
        text=f"VIDEO: {Path(video_path).name}"
    )

    display_label.configure(
        image="",
        text="Video ready. Press START."
    )

    display_label.imgtk = None

    detection_counter.configure(
        text="Total Objects: 0"
    )

    detection_stats.configure(
        text="Waiting for detections..."
    )

    video_start_button.configure(state="normal")
    video_pause_button.configure(state="disabled")

    # Start video automatically
    start_video()


def start_video():

    global video_running, video_job

    if video_cap is None or video_running:
        return

    video_running = True

    video_start_button.configure(state="disabled")
    video_pause_button.configure(state="normal")

    update_video_frame()


def pause_video():

    global video_running, video_job

    if not video_running:
        return

    video_running = False

    if video_job is not None:

        try:
            root.after_cancel(video_job)

        except tk.TclError:
            pass

        video_job = None

    video_start_button.configure(state="normal")
    video_pause_button.configure(state="disabled")

    detection_stats.configure(
        text="Video paused."
    )


def reset_video():

    global video_peak_stats, video_peak_total
    global video_started_at, video_running, video_job

    if video_cap is None:
        return

    pause_video()

    video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    video_peak_stats = Counter()
    video_peak_total = 0

    video_started_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    detection_counter.configure(
        text="Total Objects: 0"
    )

    detection_stats.configure(
        text="Statistics reset."
    )

    display_label.configure(
        image="",
        text="Video reset. Press START."
    )

    display_label.imgtk = None


def update_video_frame():

    global video_running, video_job
    global video_peak_stats, video_peak_total

    video_job = None

    if not video_running or video_cap is None:
        return

    ret, frame = video_cap.read()

    if not ret:

        video_running = False

        video_start_button.configure(state="normal")
        video_pause_button.configure(state="disabled")

        save_video_session()

        detection_stats.configure(
            text="Video playback completed."
        )

        return

    try:

        results = model.predict(frame, verbose=False)

        annotated_frame = results[0].plot()

        object_count = len(results[0].boxes)

        class_names = [
            model.names[int(box.cls[0])]
            for box in results[0].boxes
        ]

        object_stats = Counter(class_names)

        for name, count in object_stats.items():

            video_peak_stats[name] = max(
                video_peak_stats[name],
                count
            )

        video_peak_total = max(
            video_peak_total,
            object_count
        )

        detection_counter.configure(
            text=f"Total Objects: {object_count}"
        )

        stats_text = "\n".join(
            f"{name.title()}: {count}"
            for name, count in sorted(object_stats.items())
        )

        detection_stats.configure(
            text=stats_text if stats_text else "No objects detected"
        )

        frame_rgb = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )

        frame_rgb = cv2.resize(
            frame_rgb,
            (640, 360)
        )

        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        display_label.imgtk = imgtk
        display_label.configure(
            image=imgtk,
            text=""
        )

    except Exception as error:

        print("Video detection error:", error)

        pause_video()
        return

    # Schedule next frame according to video FPS
    if video_running:

        frame_delay = max(
            1,
            int(1000 / video_fps)
        )

        video_job = root.after(
            frame_delay,
            update_video_frame
        )


def close_video():

    global video_cap, video_running, video_job

    pause_video()

    save_video_session()

    if video_cap is not None:

        video_cap.release()
        video_cap = None

    detection_frame.pack_forget()

    heading.pack(pady=(35, 10))
    subtitle.pack(pady=(0, 20))
    status.pack(pady=(0, 20))
    cards_frame.pack(pady=5)
    history_button.pack(pady=20)

    status.configure(text="● SYSTEM READY")


detection_back_button.configure(command=close_video)

video_start_button.configure(command=start_video)
video_pause_button.configure(command=pause_video)
video_reset_button.configure(command=reset_video)


# ================= IMAGE DETECTION =================

def upload_image():

    selected_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not selected_path:
        return

    frame = cv2.imread(selected_path)

    if frame is None:
        print("Cannot open image")
        return

    results = model.predict(frame, verbose=False)

    annotated_frame = results[0].plot()

    object_count = len(results[0].boxes)

    class_names = [
        model.names[int(box.cls[0])]
        for box in results[0].boxes
    ]

    object_stats = Counter(class_names)

    heading.pack_forget()
    subtitle.pack_forget()
    status.pack_forget()
    cards_frame.pack_forget()
    history_button.pack_forget()

    camera_frame.pack_forget()
    detection_frame.pack(pady=8)

    video_controls.pack_forget()

    preview_label.configure(
        text=f"IMAGE: {Path(selected_path).name}"
    )

    detection_counter.configure(
        text=f"Total Objects: {object_count}"
    )

    stats_text = "\n".join(
        f"{name.title()}: {count}"
        for name, count in sorted(object_stats.items())
    )

    detection_stats.configure(
        text=stats_text if stats_text else "No objects detected"
    )

    frame_rgb = cv2.cvtColor(
        annotated_frame,
        cv2.COLOR_BGR2RGB
    )

    frame_rgb = cv2.resize(
        frame_rgb,
        (640, 360)
    )

    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)

    display_label.imgtk = imgtk

    display_label.configure(
        image=imgtk,
        text=""
    )

    detection_history.append({
        "date_time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "source": "Image",
        "total_objects": object_count,
        "object_counts": dict(object_stats)
    })

    save_detection_history()

    detection_back_button.configure(
        command=close_image
    )


def close_image():

    detection_frame.pack_forget()

    video_controls.pack(pady=10)

    display_label.configure(
        image="",
        text="Upload a video or image to begin"
    )

    display_label.imgtk = None

    heading.pack(pady=(35, 10))
    subtitle.pack(pady=(0, 20))
    status.pack(pady=(0, 20))
    cards_frame.pack(pady=5)
    history_button.pack(pady=20)

    status.configure(text="● SYSTEM READY")


# ================= BUTTON CONNECTIONS =================

webcam_btn.config(command=open_webcam)
video_btn.config(command=upload_video)
image_btn.config(command=upload_image)


# ================= FOOTER =================

footer = tk.Frame(root, bg="#111111", height=55)
footer.pack(side="bottom", fill="x")
footer.pack_propagate(False)

footer_text = tk.Label(
    footer,
    text="POWERED BY PYTHON  •  OPENCV  •  YOLO",
    font=("Arial", 9, "bold"),
    fg=GREY,
    bg="#111111"
)
footer_text.pack(pady=18)


# ================= CLOSE APPLICATION =================

def close_application():

    global cap, camera_running, camera_job
    global video_cap, video_running, video_job

    # Stop webcam
    camera_running = False

    if camera_job is not None:

        try:
            root.after_cancel(camera_job)

        except tk.TclError:
            pass

        camera_job = None

    save_current_session()

    if cap is not None:

        cap.release()
        cap = None

    # Stop video
    video_running = False

    if video_job is not None:

        try:
            root.after_cancel(video_job)

        except tk.TclError:
            pass

        video_job = None

    save_video_session()

    if video_cap is not None:

        video_cap.release()
        video_cap = None

    cv2.destroyAllWindows()

    root.destroy()


root.protocol("WM_DELETE_WINDOW", close_application)


# ================= RUN =================

root.mainloop()