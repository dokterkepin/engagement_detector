"""
Live webcam engagement detector (single camera, single process).

Two signals, combined as in the original project:
  * attention: MediaPipe Face Mesh (iris + head pose) -> looking at the screen or not
  * emotion  : FER-2013 CNN (model.h5)                -> negative / neutral / positive

A frame counts as "engaged" when the user is looking at the screen AND the
expression is neutral or positive. The score is the share of engaged frames over
a rolling window.

Calibration: for the first ~2 s, look at the screen. The script records where your
head and eyes point then, and measures later frames against that, so it works for
any camera placement. Press c to recalibrate.

Run from this folder:  python engagement_webcam.py [--camera 0] [--window 60] [--debug]
Keys: q quit, c recalibrate. Window size: set SCALE below (0 to 1).
"""
import argparse
import os
from collections import deque

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential

HERE = os.path.dirname(os.path.abspath(__file__))
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprised"]
ENGAGED_EMOTIONS = {"Happy", "Neutral", "Surprised"}

CALIBRATION_FRAMES = 40
# allowed deviation from the calibrated "looking at screen" pose
TOL_YAW, TOL_PITCH, TOL_GAZE_H, TOL_GAZE_V = 0.15, 0.12, 0.15, 0.35
EYE_OPEN_FRACTION = 0.5  # eyes count as closed below this share of the calibrated openness
BLINK_GRACE_FRAMES = 8  # eyes closed for fewer frames than this is a blink, not inattention
WINDOW_NAME = "Engagement detector (q quit, c recalibrate)"
SCALE = 0.3             # display size, 0 to 1, for width and height (detection still uses the full frame)
MESH_WIDTH = 640        # face mesh runs on a downscaled frame for speed

# MediaPipe Face Mesh landmark indices (refine_landmarks=True adds the iris points)
# eye A / eye B are named by image side, left to right
EYE_A = dict(left=33, right=133, up=159, down=145, iris=468)
EYE_B = dict(left=362, right=263, up=386, down=374, iris=473)
NOSE, CHEEK_L, CHEEK_R, FOREHEAD, CHIN = 1, 234, 454, 10, 152


def put_text(img, text, org, scale, colour, thickness=2):
    """cv2.putText with a dark outline so it stays readable on bright backgrounds."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def build_emotion_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(48, 48, 1)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(1024, activation="relu"),
        Dropout(0.5),
        Dense(7, activation="softmax"),
    ])
    model.load_weights(os.path.join(HERE, "model.h5"))
    return model


def _eye_features(pts, eye):
    """Returns (horizontal iris ratio, vertical iris ratio, openness) for one eye."""
    left, right, up, down, iris = (pts[eye[k]] for k in ("left", "right", "up", "down", "iris"))
    width = np.linalg.norm(right - left) + 1e-6
    height = np.linalg.norm(down - up) + 1e-6
    h = (iris[0] - left[0]) / (right[0] - left[0] + 1e-6)
    v = float(np.clip((iris[1] - up[1]) / (down[1] - up[1] + 1e-6), -1.0, 2.0))
    return h, v, height / width


def face_features(landmarks, w, h):
    """Pose/gaze numbers for one face: yaw, pitch, gaze_h, gaze_v, openness, bbox."""
    pts = np.array([(p.x * w, p.y * h) for p in landmarks])
    yaw = (pts[NOSE][0] - pts[CHEEK_L][0]) / (pts[CHEEK_R][0] - pts[CHEEK_L][0] + 1e-6)
    pitch = (pts[NOSE][1] - pts[FOREHEAD][1]) / (pts[CHIN][1] - pts[FOREHEAD][1] + 1e-6)
    ha, va, oa = _eye_features(pts, EYE_A)
    hb, vb, ob = _eye_features(pts, EYE_B)
    return dict(yaw=yaw, pitch=pitch, gaze_h=(ha + hb) / 2, gaze_v=(va + vb) / 2,
                openness=min(oa, ob), bbox=(pts[:, 0].min(), pts[:, 1].min(),
                                            pts[:, 0].max(), pts[:, 1].max()))


class AttentionTracker:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.reset()

    def reset(self):
        self.samples = []
        self.baseline = None
        self.closed_frames = 0
        self.last_on_screen = False
        self.open_baseline = None

    def update(self, frame_bgr):
        """Returns (label, on_screen, features or None)."""
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > MESH_WIDTH:
            small = cv2.resize(frame_bgr, (MESH_WIDTH, int(h * MESH_WIDTH / w)))
        res = self.mesh.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return "No face", False, None
        f = face_features(res.multi_face_landmarks[0].landmark, w, h)

        if self.baseline is None:
            self.samples.append([f["yaw"], f["pitch"], f["gaze_h"], f["gaze_v"], f["openness"]])
            if len(self.samples) >= CALIBRATION_FRAMES:
                med = np.median(np.array(self.samples), axis=0)
                self.baseline, self.open_baseline = med[:4], med[4]
            return "Calibrating: look at the screen (%d%%)" % (
                100 * len(self.samples) // CALIBRATION_FRAMES), False, f

        if f["openness"] < EYE_OPEN_FRACTION * self.open_baseline:
            self.closed_frames += 1
            if self.closed_frames <= BLINK_GRACE_FRAMES:   # a blink keeps the previous state
                return ("On screen" if self.last_on_screen else "Blink"), self.last_on_screen, f
            return "Eyes closed", False, f
        self.closed_frames = 0
        b = self.baseline
        if abs(f["yaw"] - b[0]) > TOL_YAW or abs(f["pitch"] - b[1]) > TOL_PITCH:
            label, on = "Head turned", False
        elif abs(f["gaze_h"] - b[2]) > TOL_GAZE_H or abs(f["gaze_v"] - b[3]) > TOL_GAZE_V:
            label, on = "Eyes away", False
        else:
            label, on = "On screen", True
        self.last_on_screen = on
        return label, on, f

    @property
    def calibrated(self):
        return self.baseline is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--window", type=int, default=60, help="frames in the rolling score")
    ap.add_argument("--debug", action="store_true", help="show raw gaze/pose numbers")
    args = ap.parse_args()

    emotion_model = build_emotion_model()
    tracker = AttentionTracker()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open camera %d" % args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    history = deque(maxlen=args.window)
    print("Running. Look at the screen for ~2 s to calibrate. c = recalibrate, q = quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        attention_text, attentive, feats = tracker.update(frame)

        emotion = None
        if feats is not None:
            x0, y0, x1, y1 = feats["bbox"]
            pad = 0.05 * (x1 - x0)
            x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
            x1, y1 = int(min(frame.shape[1], x1 + pad)), int(min(frame.shape[0], y1 + pad))
            if x1 - x0 > 20 and y1 - y0 > 20:
                gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                roi = cv2.resize(gray, (48, 48)).astype("float32")
                probs = emotion_model.predict(roi[None, :, :, None], verbose=0)[0]
                emotion = EMOTIONS[int(np.argmax(probs))]
                cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 0, 0), 2)

        if tracker.calibrated:
            engaged = attentive and emotion in ENGAGED_EMOTIONS
            history.append(1.0 if engaged else 0.0)
        score = sum(history) / len(history) if history else 0.0

        # resize first, then draw the overlay so the text stays readable at small scales
        shown = frame if SCALE >= 1.0 else cv2.resize(
            frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        sh, sw = shown.shape[:2]
        fs = max(0.45, min(1.0, sw / 1000))      # font scale follows the window width
        colour = (0, int(255 * score), int(255 * (1 - score)))
        put_text(shown, "Engagement: %.0f%%" % (100 * score), (10, int(30 * fs) + 8), fs, colour,
                 1 if fs < 0.7 else 2)
        bar_y, bar_w = int(30 * fs) + 18, sw - 20
        cv2.rectangle(shown, (10, bar_y), (10 + int(bar_w * score), bar_y + 10), colour, -1)
        cv2.rectangle(shown, (10, bar_y), (10 + bar_w, bar_y + 10), (200, 200, 200), 1)
        line_h = int(24 * fs) + 4
        put_text(shown, "Attention: %s" % attention_text, (10, sh - 10 - line_h), 0.8 * fs,
                 (255, 255, 0), 1)
        put_text(shown, "Emotion: %s" % (emotion or "no face"), (10, sh - 10), 0.8 * fs,
                 (255, 255, 0), 1)
        if args.debug and feats and tracker.calibrated:
            b = tracker.baseline
            put_text(shown, "d yaw %+.2f pitch %+.2f gaze_h %+.2f gaze_v %+.2f" % (
                feats["yaw"] - b[0], feats["pitch"] - b[1],
                feats["gaze_h"] - b[2], feats["gaze_v"] - b[3]),
                (10, bar_y + 10 + line_h), 0.6 * fs, (255, 255, 255), 1)

        cv2.imshow(WINDOW_NAME, shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            tracker.reset()
            history.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
