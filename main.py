import tkinter as tk
from tkinter import filedialog
import cv2
from ultralytics import YOLO
from PIL import Image, ImageTk

# ================= MAIN WINDOW =================

root = tk.Tk()
root.title("VisionAI | Object Detection")
root.geometry("950x680")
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
# Object Counter
counter_label = tk.Label(
    camera_frame,
    text="Total Objects: 0",
    font=("Arial", 14, "bold"),
    fg="white",
    bg="#111111"
)

counter_label.pack(pady=10)

back_button = tk.Button(
    camera_frame,
    text="BACK TO MENU",
    font=("Arial", 10, "bold"),
    bg=WHITE,
    fg="#080808",
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=8
)


# ================= WEBCAM DETECTION =================

def stop_webcam():

    global cap, camera_running

    camera_running = False

    if cap is not None:
        cap.release()
        cap = None

    camera_frame.pack_forget()

    camera_label.configure(
        image="",
        text="Camera Feed Will Appear Here"
    )

    camera_label.imgtk = None

    back_button.pack_forget()

    heading.pack(pady=(35, 10))
    subtitle.pack(pady=(0, 20))
    status.pack(pady=(0, 20))
    cards_frame.pack(pady=5)

    status.configure(text="●  SYSTEM READY")


def open_webcam():

    global cap, camera_running

    if camera_running:
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam")
        cap.release()
        cap = None
        return

    heading.pack_forget()
    subtitle.pack_forget()
    status.pack_forget()
    cards_frame.pack_forget()

    camera_frame.pack(pady=15)

    back_button.pack(pady=10)

    camera_running = True

    status.configure(text="●  CAMERA ACTIVE")

    update_frame()


def update_frame():

    global cap, camera_running

    if not camera_running or cap is None:
        return

    ret, frame = cap.read()

    if not ret:
        stop_webcam()
        return

    results = model.predict(frame, verbose=False)

    annotated_frame = results[0].plot()

    object_count = len(results[0].boxes)
    counter_label.configure(text=f"Total Objects: {object_count}")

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

    frame_rgb = cv2.resize(frame_rgb, (640, 360))

    img = Image.fromarray(frame_rgb)

    imgtk = ImageTk.PhotoImage(image=img)

    camera_label.imgtk = imgtk
    camera_label.configure(image=imgtk, text="")

    root.after(10, update_frame)


back_button.configure(command=stop_webcam)


# ================= VIDEO DETECTION =================

def upload_video():

    video_path = filedialog.askopenfilename(
        title="Select a Video",
        filetypes=[
            ("Video Files", "*.mp4 *.avi *.mov *.mkv")
        ]
    )

    if not video_path:
        return

    cap_video = cv2.VideoCapture(video_path)

    if not cap_video.isOpened():
        print("Cannot open video")
        return

    while True:

        ret, frame = cap_video.read()

        if not ret:
            break

        results = model.predict(frame, verbose=False)

        annotated_frame = results[0].plot()

        object_count = len(results[0].boxes)

        cv2.putText(
            annotated_frame,
            f"Objects Count: {object_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("VISION AI - Video Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_video.release()
    cv2.destroyAllWindows()


# ================= IMAGE DETECTION =================

def upload_image():

    image_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not image_path:
        return

    image = cv2.imread(image_path)

    if image is None:
        print("Cannot open image")
        return

    results = model.predict(image, verbose=False)

    annotated_image = results[0].plot()

    object_count = len(results[0].boxes)

    cv2.putText(
        annotated_image,
        f"Objects Count: {object_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("VISION AI - Image Detection", annotated_image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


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

    global cap, camera_running

    camera_running = False

    if cap is not None:
        cap.release()

    cv2.destroyAllWindows()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", close_application)

# ================= RUN =================

root.mainloop()