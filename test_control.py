#!/usr/bin/env python3
"""
Test and Debug File for Face-Controlled Game System
Displays detection results without triggering keyboard actions.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from collections import deque

MODEL_FILE = 'face_landmarker.task'

# Thresholds
LEFT_THRESHOLD = 0.35
RIGHT_THRESHOLD = 0.65
UP_THRESHOLD = 0.35
DOWN_THRESHOLD = 0.70
BLINK_THRESHOLD = 0.20
BLINK_RESET_TIME = 1.0
MOVEMENT_DELAY = 0.3


class BlinkDetector:
    """Blink detector using OPEN -> CLOSED -> OPEN logic."""
    
    def __init__(self):
        self.eye_closed = False
        self.blink_count = 0
        self.last_reset_time = time.time()
    
    def detect(self, ear):
        current_time = time.time()
        
        # Reset if no blinks for 1 second
        if current_time - self.last_reset_time > BLINK_RESET_TIME:
            self.blink_count = 0
            self.last_reset_time = current_time
        
        # Eye closes (open -> closed)
        if ear < BLINK_THRESHOLD and not self.eye_closed:
            self.eye_closed = True
        
        # Eye opens (closed -> open) = ONE BLINK
        elif ear >= BLINK_THRESHOLD and self.eye_closed:
            self.eye_closed = False
            self.blink_count += 1
            self.last_reset_time = current_time
            return True
        
        return False


class MovementDetector:
    """Head movement detector."""
    
    def __init__(self):
        self.history = deque(maxlen=5)
        self.last_action_time = 0
    
    def detect(self, nose_x, nose_y):
        current_time = time.time()
        
        if current_time - self.last_action_time < MOVEMENT_DELAY:
            return None
        
        self.history.append((nose_x, nose_y))
        
        if len(self.history) < 3:
            return None
        
        avg_x = np.mean([x for x, _ in self.history])
        avg_y = np.mean([y for _, y in self.history])
        
        action = None
        
        if avg_x < LEFT_THRESHOLD:
            action = 'LEFT'
        elif avg_x > RIGHT_THRESHOLD:
            action = 'RIGHT'
        elif avg_y < UP_THRESHOLD:
            action = 'UP'
        elif avg_y > DOWN_THRESHOLD:
            action = 'DOWN'
        
        if action:
            self.last_action_time = current_time
            self.history.clear()
        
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
    
    left_ear = ear(left_pts)
    right_ear = ear(right_pts)
    return (left_ear + right_ear) / 2.0


def draw_ui(frame, nose_x, nose_y, action, fps, blink_count, ear_value):
    """Draw debug UI."""
    h, w = frame.shape[:2]
    
    # FPS
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Nose position
    if nose_x and nose_y:
        cv2.putText(frame, f'Nose X: {nose_x:.3f}  Nose Y: {nose_y:.3f}', (10, 60),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Action
    action_color = (0, 255, 255) if action else (0, 255, 0)
    action_text = f'Action: {action}' if action else 'Action: None'
    cv2.putText(frame, action_text, (10, 90),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, action_color, 2)
    
    # Blink count
    cv2.putText(frame, f'Blink Count: {blink_count}', (10, 120),
              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # EAR value
    if ear_value:
        cv2.putText(frame, f'EAR: {ear_value:.3f} (<{BLINK_THRESHOLD}=blink)', (10, 150),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    
    # Thresholds
    cv2.putText(frame, f'Left<{LEFT_THRESHOLD} | Right>{RIGHT_THRESHOLD}', (w-220, 30),
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f'Up<{UP_THRESHOLD} | Down>{DOWN_THRESHOLD}', (w-180, 50),
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Draw nose dot
    if nose_x and nose_y:
        nose_px = int(nose_x * w)
        nose_py = int(nose_y * h)
        cv2.circle(frame, (nose_px, nose_py), 10, (0, 0, 255), -1)
        cv2.circle(frame, (nose_px, nose_py), 12, (255, 255, 255), 1)
    
    return frame


def main():
    print("=" * 50)
    print("FACE CONTROL TEST - DEBUG MODE")
    print("=" * 50)
    print("No keyboard actions will be triggered.")
    print("Press 'q' to quit.\n")
    
    import os
    if not os.path.exists(MODEL_FILE):
        print(f"ERROR: {MODEL_FILE} not found")
        return
    
    # Initialize MediaPipe
    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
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
    
    blink_detector = BlinkDetector()
    movement_detector = MovementDetector()
    
    prev_time = time.time()
    current_action = None
    blink_displayed = False
    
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
        nose_x, nose_y = None, None
        ear_value = None
        blink_displayed = False
        
        if result.face_landmarks:
            for landmarks in result.face_landmarks:
                # Draw landmarks
                for lm in landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
                
                # Nose position
                nose = landmarks[1]
                nose_x, nose_y = nose.x, nose.y
                
                # EAR
                ear_value = calculate_ear(landmarks, w, h)
                
                # Head movement
                action = movement_detector.detect(nose_x, nose_y)
                if action:
                    current_action = action
                    print(f"ACTION: {action} (x={nose_x:.3f}, y={nose_y:.3f})")
                
                # Blink detection
                if blink_detector.detect(ear_value):
                    print(f"BLINK! Count: {blink_detector.blink_count} (EAR={ear_value:.3f})")
                    blink_displayed = True
        
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time
        
        # Draw blink message
        if blink_displayed:
            cv2.putText(frame, 'Blink Detected!', (w//2-80, h//2),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Draw UI
        frame = draw_ui(frame, nose_x, nose_y, current_action, fps, blink_detector.blink_count, ear_value)
        
        cv2.imshow('Face Control Test - Debug', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("Test complete.")


if __name__ == '__main__':
    main()