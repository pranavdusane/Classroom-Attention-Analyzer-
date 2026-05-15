"""Quick diagnostic: opens webcam for 5 seconds, prints pitch/yaw each frame.
Look straight at the camera while this runs so we can see the baseline values.
"""
import cv2, numpy as np, os, math
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

model_path = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.IMAGE,
    num_faces=1,
    output_facial_transformation_matrixes=True,
)
landmarker = FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
print("Look STRAIGHT at the camera. Values will print for ~5 seconds...")
print(f"{'Frame':>5}  {'Pitch':>8}  {'Yaw':>8}  {'Roll':>8}")
print("-" * 40)

import time
start = time.time()
frame_no = 0
while time.time() - start < 5:
    ret, frame = cap.read()
    if not ret:
        continue
    frame_no += 1
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_img)

    if result.facial_transformation_matrixes:
        mat = np.array(result.facial_transformation_matrixes[0])  # 4x4
        # Extract 3x3 rotation sub-matrix
        r = mat[:3, :3]
        # Decompose to Euler angles (degrees)
        sy = math.sqrt(r[0, 0]**2 + r[1, 0]**2)
        pitch = math.degrees(math.atan2(-r[2, 0], sy))
        yaw   = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        roll  = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        if frame_no % 5 == 0:  # print every 5th frame
            print(f"{frame_no:>5}  {pitch:>8.1f}  {yaw:>8.1f}  {roll:>8.1f}")

cap.release()
print("\nDone! The values above are what the system sees when you look at the camera.")
print("Pitch ~0 = looking straight, Yaw ~0 = facing center.")
