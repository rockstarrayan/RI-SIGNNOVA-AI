import os, sys, json, cv2, time, threading, subprocess
import tkinter as tk
import numpy as np
import torch
import mediapipe as mp

from PIL import Image, ImageTk
from collections import deque
from queue import Queue, Empty

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "workspace", "AI4Bharat-INCLUDE")
sys.path.insert(0, REPO)

from configs import TransformerConfig
from models.transformer import Transformer

CHECKPOINT = os.path.join(ROOT, "workspace/checkpoints/transformer.pth")
LABEL_FILE = os.path.join(REPO, "label_maps/label_map_adjectives.json")

with open(LABEL_FILE) as f:
    LABEL_MAP = json.load(f)

ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}

device = torch.device("cpu")
checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)

max_positions = checkpoint["model"][
    "embedding.position_embeddings.weight"
].shape[0]

config = TransformerConfig(
    size="small",
    max_position_embeddings=max_positions
)

model = Transformer(config=config, n_classes=len(LABEL_MAP))
model.load_state_dict(checkpoint["model"])
model.eval()

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

pose_detector = mp_pose.Pose(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_xy(landmarks, count):
    if landmarks is None:
        return [np.nan] * count, [np.nan] * count
    return (
        [p.x for p in landmarks.landmark],
        [p.y for p in landmarks.landmark]
    )

def extract_features(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_result = hands_detector.process(rgb)
    pose_result = pose_detector.process(rgb)

    if pose_result.pose_landmarks:
        px, py = get_xy(pose_result.pose_landmarks, 33)
        mp_draw.draw_landmarks(
            frame, pose_result.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )
    else:
        px, py = [0.0]*33, [0.0]*33

    h1x, h1y = [np.nan]*21, [np.nan]*21
    h2x, h2y = [np.nan]*21, [np.nan]*21

    detected = hand_result.multi_hand_landmarks or []

    if len(detected) > 0:
        h1x, h1y = get_xy(detected[0], 21)
        mp_draw.draw_landmarks(
            frame, detected[0], mp_hands.HAND_CONNECTIONS
        )

    if len(detected) > 1:
        h2x, h2y = get_xy(detected[1], 21)
        mp_draw.draw_landmarks(
            frame, detected[1], mp_hands.HAND_CONNECTIONS
        )

    features = np.array(
        px + py + h1x + h1y + h2x + h2y,
        dtype=np.float32
    )

    return features, len(detected)

def prepare_sequence(frames):
    data = np.stack(frames).astype(np.float32)

    data[:, 0:33] *= 1920
    data[:, 33:66] *= 1080
    data[:, 66:87] *= 1920
    data[:, 87:108] *= 1080
    data[:, 108:129] *= 1920
    data[:, 129:150] *= 1080

    for col in range(150):
        values = data[:, col]
        valid = np.isfinite(values)

        if valid.any():
            positions = np.arange(len(values))
            data[:, col] = np.interp(
                positions, positions[valid], values[valid]
            )
        else:
            data[:, col] = 0

    output = np.zeros((200, 150), dtype=np.float32)
    count = min(len(data), 200)
    output[:count] = data[:count]

    return torch.from_numpy(output).unsqueeze(0)

class SignVoiceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RI SIGNVOICE AI")
        self.root.geometry("850x700")
        self.root.configure(bg="#111827")

        self.running = True
        self.camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.frames = deque(maxlen=60)
        self.hand_history = deque(maxlen=20)
        self.results = Queue()
        self.images = Queue(maxsize=1)
        self.predicting = threading.Event()
        self.history = deque(maxlen=3)

        self.last_prediction = 0
        self.last_spoken = ""
        self.last_spoken_time = 0

        tk.Label(
            root, text="RI SIGNVOICE AI",
            font=("Arial", 25, "bold"),
            fg="white", bg="#111827"
        ).pack(pady=12)

        self.video = tk.Label(root, bg="black")
        self.video.pack()

        self.word = tk.Label(
            root, text="Show an adjective sign",
            font=("Arial", 30, "bold"),
            fg="#38bdf8", bg="#111827"
        )
        self.word.pack(pady=12)

        self.status = tk.Label(
            root, text="Starting camera...",
            font=("Arial", 13),
            fg="white", bg="#111827"
        )
        self.status.pack()

        self.confidence = tk.Label(
            root, text="",
            font=("Arial", 12),
            fg="#a7f3d0", bg="#111827"
        )
        self.confidence.pack(pady=5)

        if not self.camera.isOpened():
            self.status.config(text="Camera could not open")
            return

        threading.Thread(target=self.camera_worker, daemon=True).start()
        self.root.after(30, self.update_screen)
        self.root.after(150, self.check_results)

    def camera_worker(self):
        while self.running:
            success, frame = self.camera.read()

            if not success:
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)

            try:
                features, hand_count = extract_features(frame)
                self.frames.append(features)
                self.hand_history.append(hand_count > 0)

                cv2.putText(
                    frame, "RI SIGNVOICE AI",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if self.images.full():
                    try:
                        self.images.get_nowait()
                    except Empty:
                        pass

                self.images.put_nowait(rgb)

                now = time.monotonic()

                if (
                    len(self.frames) == 60
                    and sum(self.hand_history) >= 3
                    and not self.predicting.is_set()
                    and now - self.last_prediction >= 1.2
                ):
                    self.last_prediction = now
                    self.predicting.set()
                    snapshot = list(self.frames)

                    threading.Thread(
                        target=self.predict,
                        args=(snapshot,),
                        daemon=True
                    ).start()

            except Exception as error:
                self.results.put(("ERROR", str(error)))

            time.sleep(0.03)

        self.camera.release()

    def predict(self, frames):
        try:
            tensor = prepare_sequence(frames)

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)
                score, index = probabilities.max(dim=1)

            label = ID_TO_LABEL[int(index.item())]
            self.results.put((label, float(score.item())))

        except Exception as error:
            self.results.put(("ERROR", str(error)))

        finally:
            self.predicting.clear()

    def update_screen(self):
        if not self.running:
            return

        try:
            while True:
                frame = self.images.get_nowait()
                image = Image.fromarray(frame).resize((640, 480))
                photo = ImageTk.PhotoImage(image=image)
                self.video.configure(image=photo)
                self.video.image = photo
        except Empty:
            pass

        if len(self.frames) < 60:
            self.status.config(
                text=f"Collecting movement: {len(self.frames)}/60 frames"
            )
        else:
            self.status.config(
                text="Camera active — analysing signs"
            )

        self.root.after(30, self.update_screen)

    def check_results(self):
        if not self.running:
            return

        try:
            while True:
                label, score = self.results.get_nowait()

                if label == "ERROR":
                    self.status.config(text="Error: " + score)
                    continue

                self.confidence.config(
                    text=f"Prediction: {label} | Confidence: {score*100:.1f}%"
                )

                if score >= 0.25:
                    self.history.append(label)
                else:
                    self.history.clear()

                if (
                    len(self.history) == 3
                    and self.history.count(label) >= 2
                ):
                    self.word.config(text=label.upper())

                    now = time.monotonic()

                    if (
                        label != self.last_spoken
                        or now - self.last_spoken_time > 5
                    ):
                        self.last_spoken = label
                        self.last_spoken_time = now

                        threading.Thread(
                            target=self.speak,
                            args=(label,),
                            daemon=True
                        ).start()

        except Empty:
            pass

        self.root.after(150, self.check_results)

    def speak(self, word):
        tamil_words = {
            "happy": "மகிழ்ச்சி",
            "good": "நல்லது",
            "biglarge": "பெரியது",
            "smalllittle": "சிறியது",
            "hot": "சூடாக",
            "new": "புதியது",
            "quiet": "அமைதி",
            "loud": "சத்தம்",
            "long": "நீளமானது",
            "short": "குறுகியது",
            "dry": "உலர்ந்தது"
        }

        tamil = tamil_words.get(word.lower(), word)

        subprocess.run(
            ["say", tamil],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def close(self):
        self.running = False
        self.root.after(100, self.root.destroy)

root = tk.Tk()
app = SignVoiceApp(root)
root.protocol("WM_DELETE_WINDOW", app.close)
root.mainloop()
