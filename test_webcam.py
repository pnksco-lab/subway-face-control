#!/usr/bin/env python3
"""
Webcam and Face Detection Test Script
Tests camera and MediaPipe face detection.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time

MODEL_FILE = 'face_landmarker.task'


def calculate_brightness(frame):
    """Calculate average brightness of frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


def main():
    print("=" * 50)
    print("WEBCAM & FACE DETECTION TEST")
    print("=" * 50)
    
    # Initialize camera
    print("\n[1] Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        return
    
    # Get camera info
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"    Camera opened: {width}x{height} @ {fps}fps")
    
    # Initialize MediaPipe Face Landmarker
    print("\n[2] Initializing MediaPipe Face Landmarker...")
    
    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        num_faces=1,
        running_mode=vision.RunningMode.VIDEO
    )
    
    detector = vision.FaceLandmarker.create_from_options(options)
    print("    Face Landmarker initialized.")
    
    print("\n[3] Starting detection test...")
    print("    Press 'q' to quit\n")
    
    prev_time = time.time()
    frame_count = 0
    face_detected_count = 0
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame")
            break
        
        # Calculate brightness
        brightness = calculate_brightness(frame)
        
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time
        
        frame_height, frame_width = frame.shape[:2]
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        
        # Detect face
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)
        
        face_found = False
        
        if detection_result.face_landmarks:
            face_found = True
            face_detected_count += 1
            
            # Draw landmarks
            for face_landmarks in detection_result.face_landmarks:
                for landmark in face_landmarks:
                    x = int(landmark.x * frame_width)
                    y = int(landmark.y * frame_height)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
            
            # Print to console
            print(f"[{frame_count}] FACE DETECTED! ({len(detection_result.face_landmarks[0])} landmarks)")
        
        # Display info on screen
        # FPS
        cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Face status
        if face_found:
            cv2.putText(frame, 'FACE DETECTED', (10, 60),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, 'NO FACE DETECTED', (10, 60),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Brightness
        brightness_status = "OK" if brightness > 50 else "LOW LIGHT"
        color = (0, 255, 0) if brightness > 50 else (0, 0, 255)
        cv2.putText(frame, f'Brightness: {int(brightness)} ({brightness_status})', (10, 90),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Show frame
        cv2.imshow('Face Detection Test', frame)
        
        frame_count += 1
        
        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nExiting...")
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    print(f"  Total frames: {frame_count}")
    print(f"  Face detected: {face_detected_count}/{frame_count}")
    print(f"  Detection rate: {face_detected_count/frame_count*100:.1f}%" if frame_count > 0 else "  N/A")
    print()
    
    if face_detected_count == 0:
        print("ISSUES DETECTED:")
        print("  - No face was detected in any frame")
        print("  - Check lighting conditions")
        print("  - Ensure face is visible to camera")
        print("  - Face should be 30-60cm from camera")
    else:
        print("SUCCESS: Face detection is working!")
        if face_detected_count/frame_count < 0.8:
            print("WARNING: Detection rate is low. Improve lighting.")


if __name__ == '__main__':
    main()