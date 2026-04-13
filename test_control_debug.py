#!/usr/bin/env python3
"""
Test Control Debug Tool
Pure visualization - NO key presses, NO game control.
For testing face tracking and blink detection.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from collections import deque

# Constants
MODEL_FILE = 'face_landmarker.task'
CALIBRATION_FRAMES = 30
MOVE_THRESHOLD = 0.08
BLINK_THRESHOLD = 0.20


def calculate_ear(landmarks, frame_w, frame_h):
    """Calculate Eye Aspect Ratio."""
    def get_pt(i):
        return (landmarks[i].x * frame_w, landmarks[i].y * frame_h)
    
    left_indices = [33, 160, 158, 133, 153, 144]
    right_indices = [362, 385, 387, 263, 373, 380]
    
    def ear(pts):
        v1 = np.sqrt((pts[1][0] - pts[5][0])**2 + (pts[1][1] - pts[5][1])**2)
        v2 = np.sqrt((pts[2][0] - pts[4][0])**2 + (pts[2][1] - pts[4][1])**2)
        h = np.sqrt((pts[0][0] - pts[3][0])**2 + (pts[0][1] - pts[3][1])**2)
        if h == 0:
            return 1.0
        return (v1 + v2) / (2.0 * h)
    
    left_ear = ear([get_pt(i) for i in left_indices])
    right_ear = ear([get_pt(i) for i in right_indices])
    return (left_ear + right_ear) / 2.0


class DebugDetector:
    """Debug detector with calibration."""
    
    def __init__(self):
        self.center_x = None
        self.center_y = None
        self.calibrated = False
        self.calibration_samples = []
        self.calibration_count = 0
        self.history_x = deque(maxlen=5)
        self.history_y = deque(maxlen=5)
    
    def set_center(self, nose_x, nose_y):
        self.calibration_count += 1
        self.calibration_samples.append((nose_x, nose_y))
        if self.calibration_count >= CALIBRATION_FRAMES:
            self.center_x = np.mean([x for x, _ in self.calibration_samples])
            self.center_y = np.mean([y for _, y in self.calibration_samples])
            self.calibrated = True
    
    def detect_movement(self, nose_x, nose_y):
        """Returns: avg_x, avg_y, direction, delta_x, delta_y"""
        if not self.calibrated:
            self.set_center(nose_x, nose_y)
            return nose_x, nose_y, None, 0.0, 0.0
        
        self.history_x.append(nose_x)
        self.history_y.append(nose_y)
        
        if len(self.history_x) < 5:
            return nose_x, nose_y, None, 0.0, 0.0
        
        avg_x = np.mean(self.history_x)
        avg_y = np.mean(self.history_y)
        
        delta_x = avg_x - self.center_x
        delta_y = avg_y - self.center_y
        
        direction = None
        if delta_x < -MOVE_THRESHOLD:
            direction = 'LEFT'
        elif delta_x > MOVE_THRESHOLD:
            direction = 'RIGHT'
        elif delta_y < -MOVE_THRESHOLD:
            direction = 'UP'
        elif delta_y > MOVE_THRESHOLD:
            direction = 'DOWN'
        
        return avg_x, avg_y, direction, delta_x, delta_y


class BlinkDebugger:
    """Debug blink detection (state machine)."""
    
    def __init__(self):
        self.eye_closed = False
        self.blink_count = 0
    
    def detect(self, ear):
        if ear < BLINK_THRESHOLD and not self.eye_closed:
            self.eye_closed = True
        elif ear >= BLINK_THRESHOLD and self.eye_closed:
            self.eye_closed = False
            self.blink_count += 1
            return True
        return False


def draw_debug_ui(frame, fps, nose_x, nose_y, direction, ear_value, blink_count, delta_x, delta_y, calibrated):
    """Draw debug UI."""
    h, w = frame.shape[:2]
    
    # FPS
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Calibration
    cal_text = 'CALIBRATING...' if not calibrated else 'READY'
    cal_color = (0, 0, 255) if not calibrated else (0, 255, 0)
    cv2.putText(frame, cal_text, (10, 60),
              cv2.FONT_HERSHEY_SIMPLEX, 0.6, cal_color, 2)
    
    # Direction
    dir_color = (0, 255, 255) if direction else (0, 255, 0)
    dir_text = f'Direction: {direction}' if direction else 'Direction: NONE'
    cv2.putText(frame, dir_text, (10, 85),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, dir_color, 2)
    
    # Blink count
    cv2.putText(frame, f'Blinks: {blink_count}', (10, 115),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # EAR
    if ear_value:
        ear_color = (0, 0, 255) if ear_value < BLINK_THRESHOLD else (255, 255, 0)
        cv2.putText(frame, f'EAR: {ear_value:.3f} (<{BLINK_THRESHOLD}=blink)', (10, 145),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, ear_color, 1)
    
    # Nose position and delta
    if nose_x and nose_y:
        if delta_x is not None and delta_y is not None:
            cv2.putText(frame, f'Nose: ({nose_x:.2f}, {nose_y:.2f})', (10, 175),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, f'Delta: ({delta_x:+.2f}, {delta_y:+.2f})', (10, 200),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            cv2.putText(frame, f'Nose: ({nose_x:.2f}, {nose_y:.2f})', (10, 175),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Red dot on nose
        nose_px = int(nose_x * w)
        nose_py = int(nose_y * h)
        cv2.circle(frame, (nose_px, nose_py), 12, (0, 0, 255), -1)
        cv2.circle(frame, (nose_px, nose_py), 15, (255, 255, 255), 2)
    
    return frame


def main():
    print("=" * 55)
    print("TEST CONTROL DEBUG TOOL")
    print("NO KEY PRESSES - PURE VISUALIZATION")
    print("=" * 55)
    print()
    print("Controls:")
    print("  Move head to detect LEFT/RIGHT/UP/DOWN")
    print("  Blink eyes to detect blink")
    print("  Press 'q' to quit")
    print()
    
    import os
    if not os.path.exists(MODEL_FILE):
        print(f"ERROR: {MODEL_FILE} not found")
        return
    
    # Initialize MediaPipe
    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        num_faces=1,
        running_mode=vision.RunningMode.VIDEO
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Camera not available")
        detector.close()
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    move_detector = DebugDetector()
    blink_detector = BlinkDebugger()
    
    prev_time = time.time()
    
    print("Starting debug view...")
    print()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        
        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Detect
        result = detector.detect_for_video(mp_image, int(time.time() * 1000))
        
        current_direction = None
        current_nose = None
        current_ear = None
        current_delta = (None, None)
        
        if result.face_landmarks:
            for landmarks in result.face_landmarks:
                # Draw all face landmarks (green dots)
                for lm in landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
                
                # Get nose
                nose = landmarks[1]
                nose_x, nose_y = nose.x, nose.y
                
                # Detect movement
                avg_x, avg_y, direction, delta_x, delta_y = move_detector.detect_movement(nose_x, nose_y)
                current_direction = direction
                current_nose = (nose_x, nose_y)
                current_delta = (delta_x, delta_y)
                
                # Calculate EAR
                ear = calculate_ear(landmarks, w, h)
                current_ear = ear
                
                # Detect blink (display only)
                if blink_detector.detect(ear):
                    print(f">>> BLINK! Count: {blink_detector.blink_count}")
                
                # Console debug output
                print(f"nose=({nose_x:.3f},{nose_y:.3f}) delta=({delta_x:+.3f},{delta_y:+.3f}) dir={direction} EAR={ear:.3f}")
        
        # FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time
        
        # Draw UI
        frame = draw_debug_ui(
            frame,
            fps,
            current_nose[0] if current_nose else None,
            current_nose[1] if current_nose else None,
            current_direction,
            current_ear,
            blink_detector.blink_count,
            current_delta[0] if current_delta else None,
            current_delta[1] if current_delta else None,
            detector.calibrated
        )
        
        # Show
        cv2.imshow('Test Control Debug', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print()
    print("Debug session ended.")


if __name__ == '__main__':
    main()