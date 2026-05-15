# Face Mask Detection System

A Django web application using Computer Vision and Deep Learning to detect face masks in real-time video streams. Built to help maintain healthy environments in shops and public places.

## Features

- Real-time face mask detection via webcam
- Web-based interface using Django
- SSD-based face detection with OpenCV DNN
- MobileNetV2-based mask classification

## Tech Stack

- **Backend**: Django 4.2+, Django REST Framework
- **ML/DL**: TensorFlow 2.12, Keras, OpenCV
- **Frontend**: Bootstrap 4.5, HTML5

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/krishnakiritigb/FaceMaskClassifier.git
cd FaceMaskClassifier
```

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

**For macOS (Apple Silicon):**
```bash
pip install -r requirements.txt
```

**For other platforms**, replace `tensorflow-macos` with `tensorflow==2.12.0` in requirements.txt first.

### 4. Download model files

The pre-trained model files are not included in the repository due to their size. Download them and place in `main/face_detector/`:

| File | Download Link |
|------|---------------|
| `deploy.prototxt` | [GitHub - opencv/opencv](https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt) |
| `res10_300x300_ssd_iter_140000.caffemodel` | [OpenCV DNN Samples](https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel) |
| `mask_detector.model` | *Train your own using [this tutorial](https://www.pyimagesearch.com/2020/05/04/covid-19-face-mask-detector-with-opencv-keras-tensorflow-and-deep-learning/) or contact the author* |

**Directory structure after download:**
```
face_detector/
├── deploy.prototxt
├── res10_300x300_ssd_iter_140000.caffemodel
└── mask_detector.model
```

### 5. Run the application

```bash
python manage.py migrate
DJANGO_DEBUG=true python manage.py runserver
```

Open http://127.0.0.1:8000 in your browser.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DJANGO_SECRET_KEY` | Django secret key | `dev-key-change-in-production` |
| `DJANGO_DEBUG` | Enable debug mode | `false` |
| `DJANGO_ALLOWED_HOSTS` | Comma-separated allowed hosts | `localhost,127.0.0.1` |

## How It Works

1. Webcam captures video frames
2. SSD face detector identifies faces in each frame
3. Detected faces are extracted and preprocessed
4. MobileNetV2 classifier predicts mask/no-mask
5. Results are displayed with bounding boxes (green=mask, red=no mask)

## License

MIT License
