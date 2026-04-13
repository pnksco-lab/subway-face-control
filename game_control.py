"""
Subway Surfers Face Controller - Auto-Calibrated Version
Uses relative movement detection from center position.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from collections import deque

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
    pyautogui.FAILSAFE = False
except ImportError:
    PYAUTOGUI_AVAILABLE = False
    print("Install pyautogui: pip install pyautogui")

MODEL_FILE = 'face_landmarker.task'

# Relative movement thresholds (delta from center)
MOVE_THRESHOLD = 0.08  # delta > 0.08 triggers action

# Blink detection
BLINK_THRESHOLD = 0.20
BLINK_RESET_TIME = 1.0
SPACE_COOLDOWN = 0.8
MOVEMENT_DELAY = 0.4


class BlinkDetector:
    """Proper blink detection using state machine."""
    
    def __init__(self):
        self.eye_closed = False
        self.blink_times = deque(maxlen=3)
        self.last_action_time = 0
        self.blink_count = 0
        self.last_reset_time = time.time()
    
    def detect(self, ear):
        current_time = time.time()
        
        if current_time - self.last_reset_time > BLINK_RESET_TIME:
            self.blink_count = 0
            self.blink_times.clear()
            self.last_reset_time = current_time
        
        if ear < BLINK_THRESHOLD and not self.eye_closed:
            self.eye_closed = True
        elif ear >= BLINK_THRESHOLD and self.eye_closed:
            self.eye_closed = False
            self.blink_count += 1
            self.blink_times.append(current_time)
            self.last_reset_time = current_time
            return True
        
        return False
    
    def is_double_blink(self):
        if self.blink_count >= 2 and len(self.blink_times) >= 2:
            if self.blink_times[-1] - self.blink_times[0] <= BLINK_RESET_TIME:
                self.blink_count = 0
                self.blink_times.clear()
                return True
        return False
    
    def can_trigger(self):
        return time.time() - self.last_action_time > SPACE_COOLDOWN
    
    def trigger(self):
        self.last_action_time = time.time()


CALIBRATION_FRAMES = 30
MOVE_THRESHOLD = 0.08
SMOOTHING_WINDOW = 5
MOVEMENT_DELAY = 0.4


class MovementDetector:
    """
    Movement detector with AUTO-CALIBRATION.
    Captures 30 frames on startup to compute center position.
    Uses deque (last 5 values) for smoothing.
    Uses ELIF chain for direction detection.
    """
    
    def __init__(self):
        self.center_x = None
        self.center_y = None
        self.calibrated = False
        self.calibration_samples = []
        self.calibration_count = 0
        # Use last 5 values for smoothing
        self.history_x = deque(maxlen=SMOOTHING_WINDOW)
        self.history_y = deque(maxlen=SMOOTHING_WINDOW)
        self.last_action_time = 0
    
    def set_center(self, nose_x, nose_y):
        """Set center position (calibration with 30 frames)."""
        self.calibration_count += 1
        self.calibration_samples.append((nose_x, nose_y))
        
        if self.calibration_count >= CALIBRATION_FRAMES:
            self.center_x = np.mean([x for x, _ in self.calibration_samples])
            self.center_y = np.mean([y for _, y in self.calibration_samples])
            self.calibrated = True
            print(f"CALIBRATED: center=({self.center_x:.4f}, {self.center_y:.4f})")
    
    def detect(self, nose_x, nose_y):
        """Detect relative movement from calibrated center."""
        current_time = time.time()
        
        # Collect samples for calibration
        if not self.calibrated:
            self.set_center(nose_x, nose_y)
            return None
        
        # Cooldown (0.3-0.5 sec)
        if current_time - self.last_action_time < MOVEMENT_DELAY:
            return None
        
        # Add to history for smoothing (last 5 values)
        self.history_x.append(nose_x)
        self.history_y.append(nose_y)
        
        # Need all 5 frames for smoothing
        if len(self.history_x) < SMOOTHING_WINDOW:
            return None
        
        # Calculate smoothed values (moving average of last 5)
        avg_x = np.mean(self.history_x)
        avg_y = np.mean(self.history_y)
        
        # Calculate delta from center
        delta_x = avg_x - self.center_x
        delta_y = avg_y - self.center_y
        
        # ELIF chain - only one direction triggers
        action = None
        
        if delta_x < -MOVE_THRESHOLD:
            action = 'LEFT'
        elif delta_x > MOVE_THRESHOLD:
            action = 'RIGHT'
        elif delta_y < -MOVE_THRESHOLD:
            action = 'JUMP'
        elif delta_y > MOVE_THRESHOLD:
            action = 'ROLL'
        
        if action:
            self.last_action_time = current_time
            self.history_x.clear()
            self.history_y.clear()
            print(f">>> {action}")
        
        return action


def calculate_ear(landmarks, frame_w, frame_h):
    """Calculate Eye Aspect Ratio."""
    def get_pt(i):
        return (landmarks[i].x * frame_w, landmarks[i].y * frame_h)
    
    left_indices = [33, 160, 158, 133, 153, 144]
    right_indices = [362, 385, 387, 263, 373, 380]
    
    left_pts = [get_pt(i) for i in left_indices]
    right_pts = [get_pt(i) for i in right_indices]
    
    def ear(pts):
        v1 = np.sqrt((pts[1][0] - pts[5][0])**2 + (pts[1][1] - pts[5][1])**2)
        v2 = np.sqrt((pts[2][0] - pts[4][0])**2 + (pts[2][1] - pts[4][1])**2)
        h = np.sqrt((pts[0][0] - pts[3][0])**2 + (pts[0][1] - pts[3][1])**2)
        if h == 0:
            return 1.0
        return (v1 + v2) / (2.0 * h)
    
    return (ear(left_pts) + ear(right_pts)) / 2.0


def send_key(key):
    if PYAUTOGUI_AVAILABLE and key:
        try:
            pyautogui.press(key)
            print(f">>> KEY: {key}")
        except Exception as e:
            print(f"Error: {e}")


def draw_ui(frame, action, fps, blink_count, ear_value, nose_x, nose_y, calibrated, delta_x=None, delta_y=None):
    """Draw UI with debug info."""
    h, w = frame.shape[:2]
    
    # FPS
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Calibration status
    cal_text = 'CALIBRATING...' if not calibrated else 'READY'
    cal_color = (0, 0, 255) if not calibrated else (0, 255, 0)
    cv2.putText(frame, cal_text, (10, 60),
              cv2.FONT_HERSHEY_SIMPLEX, 0.6, cal_color, 2)
    
    # Current action
    action_color = (0, 255, 255) if action else (0, 255, 0)
    action_text = f'Action: {action}' if action else 'Action: None'
    cv2.putText(frame, action_text, (10, 85),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, action_color, 2)
    
    # Blink count
    cv2.putText(frame, f'Blinks: {blink_count}', (10, 115),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # EAR value
    if ear_value:
        cv2.putText(frame, f'EAR: {ear_value:.3f}', (10, 145),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    
    # Nose position + Delta
    if nose_x and nose_y:
        # Show nose_x, nose_y and delta_x, delta_y
        if delta_x is not None and delta_y is not None:
            cv2.putText(frame, f'Nose: ({nose_x:.2f}, {nose_y:.2f}) Delta: ({delta_x:+.2f}, {delta_y:+.2f})', (10, 175),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            cv2.putText(frame, f'Nose: ({nose_x:.2f}, {nose_y:.2f})', (10, 175),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Draw red dot on nose
        nose_px = int(nose_x * w)
        nose_py = int(nose_y * h)
        cv2.circle(frame, (nose_px, nose_py), 10, (0, 0, 255), -1)
    
    # Thresholds hint
    cv2.putText(frame, f'Delta > {MOVE_THRESHOLD}', (w-150, 30),
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame


def main():
    print("=" * 50)
    print("SUBWAY SURFERS - AUTO-CALIBRATED VERSION")
    print("=" * 50)
    
    import os
    if not os.path.exists(MODEL_FILE):
        print(f"ERROR: {MODEL_FILE} not found")
        return
    
    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        num_faces=1,
        running_mode=vision.RunningMode.VIDEO
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Camera not available")
        detector.close()
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    blink_detector = BlinkDetector()
    movement_detector = MovementDetector()
    
    prev_time = time.time()
    current_action = None
    current_nose = None
    current_ear = None
    
    print("\n>>> CALIBRATION: Hold your head in CENTER position for 2 seconds!")
    print("    After calibration, move head to trigger actions.\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        result = detector.detect_for_video(mp_image, int(time.time() * 1000))
        
        current_action = None
        current_nose = None
        current_ear = None
        
        if result.face_landmarks:
            for landmarks in result.face_landmarks:
                for lm in landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
                
                nose = landmarks[1]
                nose_x, nose_y = nose.x, nose.y
                current_nose = (nose_x, nose_y)
                
                ear = calculate_ear(landmarks, w, h)
                current_ear = ear
                
                # Movement detection (auto-calibrates on first 10 frames)
                action = movement_detector.detect(nose_x, nose_y)
                if action:
                    current_action = action
                    if action == 'LEFT':
                        send_key('left')
                    elif action == 'RIGHT':
                        send_key('right')
                    elif action == 'JUMP':
                        send_key('up')
                    elif action == 'ROLL':
                        send_key('down')
                
                # Blink
                if blink_detector.detect(ear):
                    print(f">>> BLINK! Count: {blink_detector.blink_count}")
                
                # Double blink
                if blink_detector.is_double_blink():
                    if blink_detector.can_trigger():
                        print(">>> HOVERBOARD!")
                        send_key('space')
                        blink_detector.trigger()
                        current_action = 'HOVERBOARD'
        
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time
        
        # Calculate delta for display
        current_delta_x = None
        current_delta_y = None
        if movement_detector.calibrated and current_nose:
            current_delta_x = current_nose[0] - movement_detector.center_x
            current_delta_y = current_nose[1] - movement_detector.center_y
        
        frame = draw_ui(
            frame, 
            current_action, 
            fps, 
            blink_detector.blink_count,
            current_ear,
            current_nose[0] if current_nose else None,
            current_nose[1] if current_nose else None,
            movement_detector.calibrated,
            current_delta_x,
            current_delta_y
        )
        
        cv2.imshow('Subway Surfers Controller', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("Done.")


if __name__ == '__main__':
    main()