"""
Modules:
    1. Lips Detection  – Smile, MAR tracking, Lip-Sync counter
    2. Eyes Detection  – Blink counter, EAR display, Drowsiness alert
    3. Face Detection  – Emotion recognition, Head pose, Emotion history
    4. Hand Detection  – Finger counter, Gesture label, Gesture game

Usage:
    Follow the console menu to select input source and detection mode.
    Press ESC inside any detection window to return to the main menu.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import random
import collections
from pathlib import Path
from deepface import DeepFace

# ──────────────────────────────────────────────
# MediaPipe initialisation (module-level, shared)
# ──────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_hands     = mp.solutions.hands
mp_drawing   = mp.solutions.drawing_utils

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_input_source():
    """
    Prompt the user to choose an input source via console menu.

    Returns:
        cap (cv2.VideoCapture): Opened capture object.
        source_type (str): One of 'webcam', 'video', 'image'.
        image (np.ndarray | None): Loaded image array if source_type=='image',
                                   else None.
    """
    print("\n╔══════════════════════════════╗")
    print("║      SELECT INPUT SOURCE     ║")
    print("╠══════════════════════════════╣")
    print("║  1. Live Webcam Feed         ║")
    print("║  2. Video File Upload        ║")
    print("║  3. Image Upload             ║")
    print("╚══════════════════════════════╝")
    choice = input("Enter choice (1-3): ").strip()

    if choice == "1":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            print("[ERROR] Cannot open webcam. Check connection.")
            return None, None, None
        return cap, "webcam", None

    elif choice == "2":
        path = input("Enter path to video file: ").strip().strip('"')
        if not Path(path).is_file():
            print("[ERROR] Choose an existing local video file.")
            return None, None, None
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            print("[ERROR] Cannot open video.")
            return None, None, None
        return cap, "video", None

    elif choice == "3":
        path  = input("Enter path to image file: ").strip().strip('"')
        if not Path(path).is_file():
            print("[ERROR] Choose an existing local image file.")
            return None, None, None
        image = cv2.imread(path)
        if image is None:
            print("[ERROR] Cannot load image.")
            return None, None, None
        return None, "image", image

    else:
        print("[ERROR] Invalid choice.")
        return None, None, None


def draw_text(frame, text, pos, color=(0, 255, 0), scale=0.7, thickness=2):
    """
    Draw text with a dark drop-shadow for readability.

    Parameters:
        frame     (np.ndarray): BGR image to draw on.
        text      (str):        String to render.
        pos       (tuple):      (x, y) top-left origin.
        color     (tuple):      BGR foreground colour.
        scale     (float):      Font scale factor.
        thickness (int):        Font stroke thickness.

    Returns:
        None
    """
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(frame, text, (pos[0]+1, pos[1]+1),
                font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, pos,
                font, scale, color, thickness, cv2.LINE_AA)


def red_border(frame):
    """
    Draw a thick red rectangle around the entire frame border.

    Parameters:
        frame (np.ndarray): BGR image to annotate in-place.

    Returns:
        None
    """
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)


def run_loop(cap, source_type, image, process_fn):
    """
    Main capture / display loop shared by all detection modules.

    For webcam and video: reads frames in a loop, calls process_fn on each.
    For image: calls process_fn once and waits for ESC.
    Video playback supports SPACE to pause/resume and ESC to exit.

    Parameters:
        cap         (cv2.VideoCapture | None): Capture object (None for image).
        source_type (str):  'webcam', 'video', or 'image'.
        image       (np.ndarray | None): Pre-loaded image (for image mode).
        process_fn  (callable): Function(frame) → annotated frame.

    Returns:
        None
    """
    paused = False
    try:
        if source_type == "image":
            cv2.imshow("HCI Detection", process_fn(image.copy()))
            while cv2.waitKey(30) & 0xFF != 27:
                pass
            return

        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    if source_type == "video":
                        print("[INFO] Video ended.")
                    break
                cv2.imshow("HCI Detection", process_fn(frame))
            key = cv2.waitKey(15 if paused else 1) & 0xFF
            if key == 27:
                break
            if key == 32 and source_type == "video":
                paused = not paused
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1 – LIPS DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

# FaceMesh landmark indices used for lips
_LIPS_UPPER_IDX  = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
_LIPS_LOWER_IDX  = [61, 84, 17, 314, 405, 321, 375, 291]
_MOUTH_TOP_IDX   = 13    # upper inner lip centre
_MOUTH_BOT_IDX   = 14    # lower inner lip centre
_MOUTH_LEFT_IDX  = 61
_MOUTH_RIGHT_IDX = 291
_MOUTH_MID_IDX   = 0     # philtrum / lip centre vertical reference

# MAR landmarks (vertical pairs + horizontal)
_MAR_TOP    = [13, 312, 82]
_MAR_BOT    = [14, 317, 87]
_MAR_LEFT   = 61
_MAR_RIGHT  = 291

# Lip-corner landmarks for smile
_LIP_LEFT_CORNER  = 61
_LIP_RIGHT_CORNER = 291
_LIP_TOP_CENTRE   = 0


def compute_mar(landmarks, w, h):
    """
    Compute the Mouth Aspect Ratio (MAR).

    MAR = mean(vertical distances) / horizontal distance

    Parameters:
        landmarks (list): MediaPipe normalised landmark list.
        w (int): Frame width in pixels.
        h (int): Frame height in pixels.

    Returns:
        mar (float): Mouth aspect ratio value.
    """
    def pt(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h])

    vert = np.mean([
        np.linalg.norm(pt(_MAR_TOP[i]) - pt(_MAR_BOT[i]))
        for i in range(len(_MAR_TOP))
    ])
    horiz = np.linalg.norm(pt(_MAR_LEFT) - pt(_MAR_RIGHT))
    return vert / (horiz + 1e-6)


def lips_detection_module(cap, source_type, image):
    """
    Run the Lips Detection module (T1 smile, T2 MAR, T3 lip-sync counter).

    Parameters:
        cap         (cv2.VideoCapture | None): Capture object or None.
        source_type (str): Input source type.
        image       (np.ndarray | None): Static image or None.

    Returns:
        None
    """
    MAR_OPEN   = 0.55
    MAR_CLOSE  = 0.35
    state      = {"prev_open": False, "lip_sync_count": 0}

    with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as face_mesh:

        def process(frame):
            h, w = frame.shape[:2]
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res  = face_mesh.process(rgb)

            if not res.multi_face_landmarks:
                draw_text(frame, "No face detected", (10, 30), (0, 0, 255))
                return frame

            lms = res.multi_face_landmarks[0].landmark

            # ── T2: MAR ─────────────────────────────────────────────────────
            mar = compute_mar(lms, w, h)
            draw_text(frame, f"MAR: {mar:.2f}", (10, 70))
            if mar > MAR_OPEN:
                red_border(frame)

            # ── T1: Smile Detection ─────────────────────────────────────────
            lc = lms[_LIP_LEFT_CORNER]
            rc = lms[_LIP_RIGHT_CORNER]
            tc = lms[_LIP_TOP_CENTRE]
            corner_y_avg = (lc.y + rc.y) / 2.0
            smile = corner_y_avg < tc.y   # corners above centre → smile
            label = "Smiling :)" if smile else "Neutral"
            color = (0, 255, 128) if smile else (180, 180, 180)
            draw_text(frame, label, (10, 30), color)

            # ── T3: Lip-Sync Counter (hysteresis) ───────────────────────────
            is_open = mar > MAR_OPEN
            was_open = state["prev_open"]
            if was_open and mar < MAR_CLOSE:
                state["lip_sync_count"] += 1
                state["prev_open"] = False
            elif is_open:
                state["prev_open"] = True

            draw_text(frame, f"Lip-Sync Count: {state['lip_sync_count']}",
                      (10, 110))
            return frame

        run_loop(cap, source_type, image, process)


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 2 – EYES DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

# MediaPipe FaceMesh EAR landmark indices
_LEFT_EYE  = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE = [33,  160, 158, 133, 153, 144]


def compute_ear(landmarks, eye_indices, w, h):
    """
    Compute Eye Aspect Ratio (EAR) for one eye.

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Parameters:
        landmarks   (list): MediaPipe landmark list.
        eye_indices (list): Six landmark indices [p1..p6].
        w (int): Frame width.
        h (int): Frame height.

    Returns:
        ear (float): Eye aspect ratio.
    """
    def pt(i):
        lm = landmarks[eye_indices[i]]
        return np.array([lm.x * w, lm.y * h])

    p1, p2, p3, p4, p5, p6 = [pt(i) for i in range(6)]
    ear = (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / \
          (2.0 * np.linalg.norm(p1 - p4) + 1e-6)
    return ear


def eyes_detection_module(cap, source_type, image):
    """
    Run the Eyes Detection module (T1 blink counter, T2 EAR display,
    T3 drowsiness alert).

    Parameters:
        cap         (cv2.VideoCapture | None): Capture object or None.
        source_type (str): Input source type.
        image       (np.ndarray | None): Static image or None.

    Returns:
        None
    """
    EAR_THRESH       = 0.25
    DROWSY_FRAMES    = 20   # consecutive frames below threshold → alert
    ALERT_CLEAR      = 5    # frames above threshold → clear alert

    state = {
        "blink_count":     0,
        "eye_closed":      False,
        "low_ear_streak":  0,
        "high_ear_streak": 0,
        "drowsy":          False,
    }

    with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as face_mesh:

        def process(frame):
            h, w = frame.shape[:2]
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res  = face_mesh.process(rgb)

            if not res.multi_face_landmarks:
                draw_text(frame, "No face detected", (10, 30), (0, 0, 255))
                return frame

            lms  = res.multi_face_landmarks[0].landmark
            left_ear  = compute_ear(lms, _LEFT_EYE,  w, h)
            right_ear = compute_ear(lms, _RIGHT_EYE, w, h)
            avg_ear   = (left_ear + right_ear) / 2.0

            # ── T1: Blink Counter ────────────────────────────────────────────
            if avg_ear < EAR_THRESH:
                if not state["eye_closed"]:
                    state["eye_closed"] = True
            else:
                if state["eye_closed"]:
                    state["blink_count"] += 1
                    state["eye_closed"]   = False

            # ── T3: Drowsiness streaks ───────────────────────────────────────
            if avg_ear < EAR_THRESH:
                state["low_ear_streak"]  += 1
                state["high_ear_streak"]  = 0
                if state["low_ear_streak"] >= DROWSY_FRAMES:
                    state["drowsy"] = True
            else:
                state["high_ear_streak"] += 1
                state["low_ear_streak"]   = 0
                if state["high_ear_streak"] >= ALERT_CLEAR:
                    state["drowsy"] = False

            # ── T2: EAR Display ─────────────────────────────────────────────
            draw_text(frame, f"Left  EAR: {left_ear:.3f}",  (10, 30))
            draw_text(frame, f"Right EAR: {right_ear:.3f}", (10, 65))
            draw_text(frame, f"Blinks: {state['blink_count']}",
                      (10, 100), (0, 220, 255))

            # ── T3: Drowsiness Banner ────────────────────────────────────────
            if state["drowsy"]:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, h // 2 - 50), (w, h // 2 + 50),
                              (0, 0, 200), -1)
                cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
                draw_text(frame, "DROWSY!  Wake Up!",
                          (w // 2 - 160, h // 2 + 15),
                          (0, 0, 255), scale=1.2, thickness=3)

            return frame

        run_loop(cap, source_type, image, process)


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 3 – FACE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

# Head-pose landmark indices
_NOSE_TIP   = 1
_LEFT_EYE_M = 33
_RIGHT_EYE_M = 263


def head_pose_direction(landmarks, w, h):
    """
    Estimate head orientation from FaceMesh landmarks.

    Compares the nose-tip position relative to the midpoint between
    both eye outer corners and classifies direction.

    Parameters:
        landmarks (list): MediaPipe normalised landmark list.
        w (int): Frame width.
        h (int): Frame height.

    Returns:
        direction (str): One of 'Left', 'Right', 'Up', 'Down', 'Forward'.
    """
    def px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h])

    nose      = px(_NOSE_TIP)
    eye_mid   = (px(_LEFT_EYE_M) + px(_RIGHT_EYE_M)) / 2.0
    eye_width = np.linalg.norm(px(_LEFT_EYE_M) - px(_RIGHT_EYE_M))

    dx = (nose[0] - eye_mid[0]) / (eye_width + 1e-6)
    dy = (nose[1] - eye_mid[1]) / (eye_width + 1e-6)

    H_THRESH = 0.18
    V_THRESH = 0.12

    if dx < -H_THRESH:
        return "Left"
    if dx >  H_THRESH:
        return "Right"
    if dy < -V_THRESH:
        return "Up"
    if dy >  V_THRESH:
        return "Down"
    return "Forward"


def face_detection_module(cap, source_type, image):
    """
    Run the Face Detection module (T1 emotion recognition, T2 head pose,
    T3 emotion history log).

    Parameters:
        cap         (cv2.VideoCapture | None): Capture object or None.
        source_type (str): Input source type.
        image       (np.ndarray | None): Static image or None.

    Returns:
        None
    """
    haar = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    EMOTION_HISTORY_SEC = 5.0
    INFER_EVERY         = 5     # run DeepFace every N frames

    state = {
        "frame_idx":      0,
        "emotion":        "–",
        "confidence":     0.0,
        "emotion_log":    collections.deque(),  # (timestamp, emotion)
        "recent_mood":    "–",
    }

    with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as face_mesh:

        def process(frame):
            h, w  = frame.shape[:2]
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now   = time.time()

            # ── Haar face bounding box ───────────────────────────────────────
            faces = haar.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            for (x, y, fw, fh) in faces:
                cv2.rectangle(frame, (x, y), (x + fw, y + fh),
                              (255, 200, 0), 2)

            # ── T1: Emotion Recognition (every INFER_EVERY frames) ──────────
            state["frame_idx"] += 1
            if state["frame_idx"] % INFER_EVERY == 0 and len(faces) > 0:
                try:
                    x, y, fw, fh = faces[0]
                    roi = frame[y:y + fh, x:x + fw]
                    analysis = DeepFace.analyze(
                        roi,
                        actions=["emotion"],
                        enforce_detection=False,
                        silent=True
                    )
                    if isinstance(analysis, list):
                        analysis = analysis[0]
                    state["emotion"]    = analysis["dominant_emotion"]
                    emotions_dict       = analysis["emotion"]
                    state["confidence"] = emotions_dict.get(
                        state["emotion"], 0.0)

                    # ── T3: Log emotion with timestamp ───────────────────────
                    state["emotion_log"].append((now, state["emotion"]))
                    # Prune entries older than 5 seconds
                    while (state["emotion_log"] and
                           now - state["emotion_log"][0][0] > EMOTION_HISTORY_SEC):
                        state["emotion_log"].popleft()

                    # Most frequent in window
                    if state["emotion_log"]:
                        counts = collections.Counter(
                            e for _, e in state["emotion_log"])
                        state["recent_mood"] = counts.most_common(1)[0][0]

                except Exception:
                    pass

            # ── T2: Head Pose ────────────────────────────────────────────────
            direction = "–"
            res = face_mesh.process(rgb)
            if res.multi_face_landmarks:
                lms       = res.multi_face_landmarks[0].landmark
                direction = head_pose_direction(lms, w, h)

            # ── HUD ─────────────────────────────────────────────────────────
            draw_text(frame, f"Emotion: {state['emotion']} "
                             f"({state['confidence']:.1f}%)", (10, 30))
            draw_text(frame, f"Head Pose: {direction}",      (10, 65))
            draw_text(frame, f"Recent Mood: {state['recent_mood']}",
                      (10, 100), (0, 220, 255))

            return frame

        run_loop(cap, source_type, image, process)


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 4 – HAND DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

# Tip and PIP joint indices for each finger (thumb handled separately)
_FINGER_TIPS = [8, 12, 16, 20]   # index, middle, ring, pinky tips
_FINGER_PIPS = [6, 10, 14, 18]   # corresponding PIP joints
_THUMB_TIP   = 4
_THUMB_IP    = 3

_GESTURE_LABELS = {
    (0, 0, 0, 0, 0): ("Fist",      "✊"),
    (0, 1, 0, 0, 0): ("One",       "☝️"),
    (0, 1, 1, 0, 0): ("Peace",     "✌️"),
    (0, 1, 1, 1, 0): ("Three",     "🤟"),
    (0, 1, 1, 1, 1): ("Four",      "🖖"),
    (1, 1, 1, 1, 1): ("Open Hand", "🖐️"),
    (0, 0, 0, 0, 1): ("Pinky",     "🤙"),
    (1, 0, 0, 0, 0): ("Thumbs Up", "👍"),
}

_GAME_GESTURES = ["Fist", "One", "Peace", "Three", "Four",
                  "Open Hand", "Thumbs Up"]


def count_fingers(hand_landmarks, handedness_label):
    """
    Count extended fingers for one hand.

    Uses tip-vs-PIP comparison for index through pinky;
    uses x-axis comparison for the thumb (mirrored per handedness).

    Parameters:
        hand_landmarks  (mediapipe.framework.formats.landmark_pb2.NormalizedLandmarkList):
                        21 hand landmarks from MediaPipe.
        handedness_label (str): 'Left' or 'Right' (as reported by MediaPipe).

    Returns:
        finger_states (tuple): Five-element tuple of 0/1 for
                               (thumb, index, middle, ring, pinky).
        count         (int):   Total number of extended fingers.
    """
    lm = hand_landmarks.landmark
    states = []

    # Thumb: compare x-position (flip for left hand)
    if handedness_label == "Right":
        thumb_up = lm[_THUMB_TIP].x < lm[_THUMB_IP].x
    else:
        thumb_up = lm[_THUMB_TIP].x > lm[_THUMB_IP].x
    states.append(1 if thumb_up else 0)

    # Other four fingers
    for tip, pip in zip(_FINGER_TIPS, _FINGER_PIPS):
        states.append(1 if lm[tip].y < lm[pip].y else 0)

    return tuple(states), sum(states)


def hand_detection_module(cap, source_type, image):
    """
    Run the Hand Detection module (T1 finger counter, T2 gesture label,
    T3 gesture game).

    Parameters:
        cap         (cv2.VideoCapture | None): Capture object or None.
        source_type (str): Input source type.
        image       (np.ndarray | None): Static image or None.

    Returns:
        None
    """
    # Gesture game state
    game = {
        "target":       random.choice(_GAME_GESTURES),
        "score":        0,
        "hold_start":   None,
        "hold_needed":  1.0,   # seconds to hold
    }

    with mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5) as hands:

        def process(frame):
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res   = hands.process(rgb)
            now   = time.time()

            detected_gesture = None

            if res.multi_hand_landmarks:
                for hand_lms, handedness in zip(
                        res.multi_hand_landmarks, res.multi_handedness):

                    label = handedness.classification[0].label

                    # Draw skeleton
                    mp_drawing.draw_landmarks(
                        frame, hand_lms,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(
                            color=(0, 200, 255), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(
                            color=(255, 255, 255), thickness=2))

                    # ── T1: Finger Counter ───────────────────────────────────
                    states, count = count_fingers(hand_lms, label)

                    # Position label near wrist
                    wrist = hand_lms.landmark[0]
                    wx, wy = int(wrist.x * w), int(wrist.y * h)
                    draw_text(frame, f"{label}: {count} fingers",
                              (wx - 60, wy + 30), (0, 255, 200))

                    # ── T2: Gesture Label ────────────────────────────────────
                    gesture_info = _GESTURE_LABELS.get(states)
                    if gesture_info:
                        g_name, g_emoji = gesture_info
                        detected_gesture = g_name
                        draw_text(frame,
                                  f"{g_name} {g_emoji}",
                                  (wx - 60, wy + 60),
                                  (255, 200, 0))

            # ── T3: Gesture Game ─────────────────────────────────────────────
            target   = game["target"]
            score    = game["score"]
            bar_w    = 200

            # Show target and score
            draw_text(frame, f"TARGET: {target}", (10, h - 80),
                      (0, 255, 255), scale=0.8)
            draw_text(frame, f"Score: {score}", (10, h - 50),
                      (255, 255, 0), scale=0.8)

            # Hold-progress bar
            if detected_gesture == target:
                if game["hold_start"] is None:
                    game["hold_start"] = now
                held     = now - game["hold_start"]
                progress = min(held / game["hold_needed"], 1.0)
                filled   = int(bar_w * progress)
                cv2.rectangle(frame, (10, h - 30), (10 + bar_w, h - 15),
                              (60, 60, 60), -1)
                cv2.rectangle(frame, (10, h - 30), (10 + filled, h - 15),
                              (0, 255, 0), -1)
                if progress >= 1.0:
                    game["score"]      += 1
                    game["target"]      = random.choice(_GAME_GESTURES)
                    game["hold_start"]  = None
            else:
                game["hold_start"] = None
                cv2.rectangle(frame, (10, h - 30), (10 + bar_w, h - 15),
                              (60, 60, 60), -1)

            return frame

        run_loop(cap, source_type, image, process)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN MENU
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """
    Entry point. Displays the main console menu and dispatches to the
    appropriate detection module based on user input.

    Returns:
        None
    """
    while True:
        print("\n╔══════════════════════════════════════════╗")
        print("║   HCI Multi-Modal Detection System       ║")
        print("║   Assignment-4  |  ITU Lahore  |  2026   ║")
        print("╠══════════════════════════════════════════╣")
        print("║  1. Lips Detection                       ║")
        print("║  2. Eyes Detection                       ║")
        print("║  3. Face Detection                       ║")
        print("║  4. Hand Detection                       ║")
        print("║  0. Exit                                 ║")
        print("╚══════════════════════════════════════════╝")
        mode = input("Select detection mode (0-4): ").strip()

        if mode == "0":
            print("Goodbye!")
            break

        if mode not in ("1", "2", "3", "4"):
            print("[ERROR] Invalid choice. Enter 0-4.")
            continue

        cap, source_type, image = get_input_source()
        if source_type is None:
            continue

        print("\n[INFO] Press ESC inside the window to return to this menu.")
        if source_type == "video":
            print("[INFO] Press SPACE to pause / resume video.")

        try:
            if mode == "1":
                lips_detection_module(cap, source_type, image)
            elif mode == "2":
                eyes_detection_module(cap, source_type, image)
            elif mode == "3":
                face_detection_module(cap, source_type, image)
            elif mode == "4":
                hand_detection_module(cap, source_type, image)
        finally:
            if cap is not None and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()



if __name__ == "__main__":
    main()