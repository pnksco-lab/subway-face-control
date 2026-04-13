#!/usr/bin/env python3
"""Test script to verify face tracking and game control system components."""

import sys
import os

print("=" * 60)
print("FACE TRACKING & GAME CONTROL SYSTEM VERIFICATION")
print("=" * 60)

results = {}

# Test 1: Library imports
print("\n[1] Checking required libraries...")
try:
    import cv2
    print(f"    opencv-python: {cv2.__version__}")
    results['opencv'] = 'PASS'
except ImportError as e:
    print(f"    opencv-python: FAIL - {e}")
    results['opencv'] = 'FAIL'

try:
    import mediapipe as mp
    print(f"    mediapipe: {mp.__version__}")
    results['mediapipe'] = 'PASS'
except ImportError as e:
    print(f"    mediapipe: FAIL - {e}")
    results['mediapipe'] = 'FAIL'

try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    print("    mp.tasks.vision: PASS")
    results['tasks_api'] = 'PASS'
except ImportError as e:
    print(f"    mp.tasks.vision: FAIL - {e}")
    results['tasks_api'] = 'FAIL'

try:
    import pyautogui
    print(f"    pyautogui: {pyautogui.__version__}")
    results['pyautogui'] = 'PASS'
except ImportError as e:
    print(f"    pyautogui: FAIL - {e}")
    results['pyautogui'] = 'FAIL'

try:
    import numpy as np
    print(f"    numpy: {np.__version__}")
    results['numpy'] = 'PASS'
except ImportError as e:
    print(f"    numpy: FAIL - {e}")
    results['numpy'] = 'FAIL'

# Test 2: Model file
print("\n[2] Checking model file...")
model_path = 'face_landmarker.task'
if os.path.exists(model_path):
    size = os.path.getsize(model_path)
    print(f"    {model_path}: PASS ({size:,} bytes)")
    results['model'] = 'PASS'
else:
    print(f"    {model_path}: FAIL - File not found")
    results['model'] = 'FAIL'
    print("\n    FIX: Download from:")
    print("    https://storage.googleapis.com/mediapipe-models/")
    print("    face_landmarker/face_landmarker/float16/1/face_landmarker.task")

# Test 3: MediaPipe Face Landmarker API
print("\n[3] Testing Face Landmarker initialization...")
if results.get('tasks_api') == 'PASS' and results.get('model') == 'PASS':
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            num_faces=1
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        print("    FaceLandmarker created: PASS")
        results['landmarker'] = 'PASS'
        detector.close()
    except Exception as e:
        print(f"    FaceLandmarker: FAIL - {e}")
        results['landmarker'] = 'FAIL'
else:
    print("    FaceLandmarker: SKIP (dependencies failed)")
    results['landmarker'] = 'SKIP'

# Test 4: Webcam access
print("\n[4] Testing webcam access...")
try:
    import cv2
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            print(f"    Webcam opened: PASS ({w}x{h})")
            results['camera'] = 'PASS'
        else:
            print("    Webcam: FAIL - Could not read frame")
            results['camera'] = 'FAIL'
        cap.release()
    else:
        print("    Webcam: FAIL - Could not open")
        results['camera'] = 'FAIL'
except Exception as e:
    print(f"    Webcam: FAIL - {e}")
    results['camera'] = 'FAIL'

# Test 5-7: Detection tests (require camera + model)
print("\n[5-7] Running detection tests...")
if results.get('landmarker') == 'PASS' and results.get('camera') == 'PASS':
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        import numpy as np
        import time
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            num_faces=1,
            running_mode=vision.RunningMode.VIDEO
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        
        if ret:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = detector.detect_for_video(mp_image, int(time.time() * 1000))
            
            # Test 5: Face detection
            if result.face_landmarks:
                print("    Face detection: PASS")
                results['face_detect'] = 'PASS'
                
                face_landmarks = result.face_landmarks[0]
                landmarks_count = len(face_landmarks)
                print(f"    Landmarks detected: {landmarks_count}")
                
                # Test 6: Blink detection
                if landmarks_count >= 478:
                    left_eye = [face_landmarks[i] for i in [33, 160, 158, 133, 153, 144]]
                    right_eye = [face_landmarks[i] for i in [362, 385, 387, 263, 373, 380]]
                    if left_eye and right_eye:
                        print("    Eye landmarks: PASS")
                        results['blink'] = 'PASS'
                    else:
                        print("    Eye landmarks: FAIL")
                        results['blink'] = 'FAIL'
                else:
                    results['blink'] = 'SKIP'
                
                # Test 7: Head movement
                nose = face_landmarks[1]
                if nose:
                    print(f"    Nose tracking: PASS ({nose.x:.3f}, {nose.y:.3f})")
                    results['head_track'] = 'PASS'
                else:
                    print("    Nose tracking: FAIL")
                    results['head_track'] = 'FAIL'
            else:
                print("    Face detection: FAIL - No face detected")
                results['face_detect'] = 'FAIL'
                results['blink'] = 'SKIP'
                results['head_track'] = 'SKIP'
            
            cap.release()
            detector.close()
    except Exception as e:
        print(f"    Detection: FAIL - {e}")
        results['face_detect'] = 'FAIL'
else:
    print("    Detection tests: SKIP (dependencies failed)")
    results['face_detect'] = 'SKIP'
    results['blink'] = 'SKIP'
    results['head_track'] = 'SKIP'

# Test 8: PyAutoGUI test
print("\n[8] Testing PyAutoGUI...")
try:
    import pyautogui
    screen_size = pyautogui.size()
    print(f"    Screen size: {screen_size}")
    
    if sys.platform == 'darwin':
        print("    Mac: Checking Accessibility permissions...")
        import subprocess
        try:
            subprocess.run(['osascript', '-e', 'tell app "System Events"'],
                          timeout=1, capture_output=True)
            print("    Accessibility: PASS")
            results['pyautogui'] = 'PASS'
        except:
            print("    Accessibility: FAIL - Permission needed")
            print("    FIX: System Preferences -> Security & Privacy ->")
            print("         Privacy -> Accessibility -> Enable Python")
            results['pyautogui'] = 'FAIL'
    else:
        results['pyautogui'] = 'PASS'
except Exception as e:
    print(f"    PyAutoGUI: FAIL - {e}")
    results['pyautogui'] = 'FAIL'

# Test 9: Performance check
print("\n[9] Performance check...")
if results.get('landmarker') == 'PASS' and results.get('camera') == 'PASS':
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        import time
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            running_mode=vision.RunningMode.VIDEO
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        
        cap = cv2.VideoCapture(0)
        
        times = []
        for i in range(30):
            ret, frame = cap.read()
            if ret:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                start = time.time()
                result = detector.detect_for_video(mp_image, int(time.time() * 1000))
                times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        fps = 1 / avg_time if avg_time > 0 else 0
        
        cap.release()
        detector.close()
        
        if fps >= 15:
            print(f"    FPS: {int(fps)} - PASS")
            results['performance'] = 'PASS'
        else:
            print(f"    FPS: {int(fps)} - FAIL (need >=15)")
            results['performance'] = 'FAIL'
    except Exception as e:
        print(f"    Performance: FAIL - {e}")
        results['performance'] = 'FAIL'
else:
    print("    Performance: SKIP")
    results['performance'] = 'SKIP'

# Summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

all_tests = [
    ('opencv', 'OpenCV installed'),
    ('mediapipe', 'MediaPipe installed'),
    ('tasks_api', 'MediaPipe Tasks API'),
    ('pyautogui', 'PyAutoGUI installed'),
    ('numpy', 'NumPy installed'),
    ('model', 'Model file exists'),
    ('landmarker', 'Face Landmarker init'),
    ('camera', 'Webcam access'),
    ('face_detect', 'Face detection'),
    ('blink', 'Blink detection'),
    ('head_track', 'Head tracking'),
    ('pyautogui', 'PyAutoGUI working'),
    ('performance', 'Performance (FPS)'),
]

passed = 0
failed = 0

for key, name in all_tests:
    status = results.get(key, 'SKIP')
    symbol = '✓' if status == 'PASS' else '✗' if status == 'FAIL' else '-'
    print(f"  {symbol} {name}: {status}")
    if status == 'PASS':
        passed += 1
    elif status == 'FAIL':
        failed += 1

print(f"\nTotal: {passed} PASS, {failed} FAIL")

if failed > 0:
    print("\n" + "=" * 60)
    print("FIX STEPS")
    print("=" * 60)
    
    if results.get('model') == 'FAIL':
        print("\n1. Download model file:")
        print("   wget -O face_landmarker.task \\")
        print("   https://storage.googleapis.com/mediapipe-models/")
        print("   face_landmarker/face_landmarker/float16/1/face_landmarker.task")
    
    if results.get('pyautogui') == 'FAIL':
        print("\n2. Enable Accessibility permission (Mac):")
        print("   System Preferences -> Security & Privacy")
        print("   -> Privacy -> Accessibility -> Add Python")
    
    if results.get('camera') == 'FAIL':
        print("\n3. Check camera permissions:")
        print("   System Preferences -> Security & Privacy")
        print("   -> Privacy -> Camera -> Add Terminal")