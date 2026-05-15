import urllib.request
import os

proto_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
model_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

output_dir = os.path.dirname(__file__)

proto_path = os.path.join(output_dir, "deploy.prototxt")
model_path = os.path.join(output_dir, "res10_300x300_ssd_iter_140000.caffemodel")

print("Downloading prototxt...")
urllib.request.urlretrieve(proto_url, proto_path)
print("Downloading caffemodel (this may take a moment)...")
urllib.request.urlretrieve(model_url, model_path)
print("Downloads complete.")
