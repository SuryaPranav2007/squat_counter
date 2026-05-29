import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import time

model = YOLO('yolo11n-pose.pt')

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

counter = 0
stage   = None

hip_y_history  = deque(maxlen=6)
time_history   = deque(maxlen=6)
jump_warning   = False
warning_frames = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow('AI Squat Trainer', cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty('AI Squat Trainer', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    h, w = frame.shape[:2]

    try:
        kp    = results[0].keypoints.xy[0].cpu().numpy()
        hip   = kp[11]
        knee  = kp[13]
        ankle = kp[15]

        # Fix 2 — make sure we are actually detecting LEGS
        # Ankle must be visible (not zero) and below the knee in frame
        ankle_visible = ankle[0] > 0 and ankle[1] > 0
        ankle_below_knee = ankle[1] > knee[1]
        knee_visible = knee[0] > 0 and knee[1] > 0
        hip_visible  = hip[0] > 0 and hip[1] > 0

        if not (ankle_visible and ankle_below_knee and knee_visible and hip_visible):
            raise Exception("legs not properly visible")

        angle = calculate_angle(hip, knee, ankle)
        hip_y = hip[1]
        now   = time.time()

        hip_y_history.append(hip_y)
        time_history.append(now)

        # Fix 1 — raised threshold to 800 so normal movement doesnt trigger
        is_jumping = False
        if len(hip_y_history) == 6:
            dy = hip_y_history[0] - hip_y_history[-1]
            dt = time_history[-1] - time_history[0]
            velocity = dy / dt if dt > 0 else 0
            is_jumping = velocity > 800

        if is_jumping:
            jump_warning   = True
            warning_frames = 40

        if warning_frames > 0:
            warning_frames -= 1
        else:
            jump_warning = False

        # Counting logic with your exact thresholds
        if angle > 165:
            if stage == "DOWN" and not jump_warning:
                counter += 1
            stage = "UP"

        if angle < 55 and stage == "UP":
            stage = "DOWN"

        cv2.putText(frame, f'Angle: {int(angle)}',
                    (int(knee[0])+10, int(knee[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,0), 2)
        cv2.putText(frame, f'Stage: {stage}',
                    (10, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

    except:
        # Clear stage if legs not visible
        stage = None
        pass

    # Scoreboard
    cv2.rectangle(frame, (0, 0), (280, 110), (0,0,0), -1)
    cv2.putText(frame, 'SQUATS',
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
    cv2.putText(frame, str(counter),
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255,255,255), 4)

    # Jump warning
    if jump_warning:
        cv2.rectangle(frame, (0, h-70), (w, h), (0,0,180), -1)
        cv2.putText(frame, 'ONLY DO A SQUAT!',
                    (w//2 - 180, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)

    annotated = results[0].plot()
    annotated[0:110, :] = frame[0:110, :]
    if jump_warning:
        annotated[h-70:h, :] = frame[h-70:h, :]

    cv2.imshow('AI Squat Trainer', annotated)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()