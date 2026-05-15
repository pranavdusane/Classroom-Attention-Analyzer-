import urllib.request
import os

pose_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

output_dir = os.path.dirname(__file__)
pose_path = os.path.join(output_dir, "pose_landmarker_lite.task")

print("Downloading pose landmarker...")
urllib.request.urlretrieve(pose_url, pose_path)
print("Pose model downloaded successfully.")
