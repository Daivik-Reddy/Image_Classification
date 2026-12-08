# CIFAR-10 Image Classifier

**Train two image classifiers, compare their predictions, and try them in a small web app.** This project uses TensorFlow and Streamlit to make computer vision approachable while still showing the pieces of a practical machine learning workflow.

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python 3.14 smoke check](https://github.com/Daivik-Reddy/Image_Classification/actions/workflows/python-314.yml/badge.svg)](https://github.com/Daivik-Reddy/Image_Classification/actions/workflows/python-314.yml)

## What it does

The project trains and compares two models on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), a collection of 60,000 small color images across ten classes:

| Model | How it learns | Saved model |
| --- | --- | --- |
| Custom CNN | Learns visual patterns from scratch using convolution, batch normalization, pooling, dropout, and image augmentation | `models/cnn.keras` |
| ResNet50 | Starts with ImageNet-pretrained features, then learns a CIFAR-10 classification head | `models/resnet50.keras` |

After training, the Streamlit app accepts an uploaded picture or a direct image URL and predicts one of the ten CIFAR-10 labels.

## Example result

In one Windows and Python 3.14 run, the custom CNN reached **59.4% test accuracy after five epochs**. Your result may differ with hardware, software versions, and training settings. Five epochs are a quick learning run, not a fully tuned benchmark.

## Try it on Windows

You need 64-bit Python 3.14 and Git. TensorFlow runs on the CPU on native Windows; ResNet50 training can take a while. For GPU training, use WSL2 or a cloud service such as Google Colab.

### 1. Download and open the project

In PowerShell, choose a location for the project and run:

```powershell
cd "$env:USERPROFILE\Documents"
git clone https://github.com/Daivik-Reddy/Image_Classification.git
cd Image_Classification
code .
```

If `code .` does not open VS Code, open VS Code and choose **File → Open Folder…**, then select the `Image_Classification` folder.

### 2. Create an isolated Python environment

In VS Code, choose **Terminal → New Terminal**. Run these commands from the `Image_Classification` folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check the installed versions:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import tensorflow as tf; print('TensorFlow', tf.__version__)"
```

The expected versions are Python 3.14.x and TensorFlow 2.22.0. The first install downloads TensorFlow and its dependencies, so it can take several minutes.

### 3. Check the models

```powershell
.\.venv\Scripts\python.exe smoke_check.py
```

This builds both model types and checks that they can make a prediction and save and reload a model. It does not train on CIFAR-10.

### 4. Train the custom CNN

```powershell
.\.venv\Scripts\python.exe train.py --model cnn --epochs 5
```

The first run downloads CIFAR-10. Training prints progress and saves the model to `models/cnn.keras`. Try more epochs later, for example `--epochs 20`, if your computer has enough time and memory.

### 5. Try transfer learning

```powershell
.\.venv\Scripts\python.exe train.py --model resnet50 --epochs 5
```

This downloads ResNet50's ImageNet weights, resizes CIFAR-10 images for the network, and saves `models/resnet50.keras`. This model needs more memory and can be much slower on a CPU.

### 6. Launch the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Choose a model in the page, upload a JPG/PNG/WebP picture or paste a direct image URL, and select **Classify**. Train the selected model first if the app says its model file is missing. Stop the app with **Ctrl+C** in the terminal.

## The ten labels

The classifier can predict only these CIFAR-10 categories:

`airplane` · `automobile` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

It is a learning demo, not a general-purpose image recognizer. The confidence shown by the model is not a guarantee that its guess is correct.

## Project files

```text
Image_Classification/
├── .github/workflows/python-314.yml   # Windows Python 3.14 compatibility check
├── .dockerignore                      # Files excluded from Docker builds
├── .vscode/settings.json              # Selects this project's virtual environment
├── .python-version                    # Python version hint for supported tools
├── compose.yaml                       # Container runtime and persistent model/cache volumes
├── Dockerfile                         # Python image, dependencies, and Streamlit entry point
├── app.py                             # Streamlit image classification app
├── requirements.txt                   # Python dependencies
├── smoke_check.py                     # Builds and checks both model types
└── train.py                           # CIFAR-10 training entry point
```

Trained `.keras` models are generated under `models/` and ignored by Git because they can be large. Train the model on each new computer, or copy the model files separately if you want to reuse an already-trained model.

## Python 3.14 check

GitHub Actions runs the dependency install, syntax check, package imports, and model build/predict/save/reload smoke check on a Windows Python 3.14 runner for pushes and pull requests to `main`.

## Run with Docker

Docker packages the Python runtime, application, and Python dependencies together. Install Docker Desktop (or Docker Engine with Compose), then run these commands from the repository folder:

```powershell
docker compose build
docker compose run --rm --entrypoint python image-classifier train.py --model cnn --epochs 5
docker compose run --rm --entrypoint python image-classifier train.py --model resnet50 --epochs 5
docker compose up
```

The first training run downloads CIFAR-10; ResNet50 also downloads its ImageNet weights. Wait for both training commands to finish, then start the app. Compose keeps both trained models and the Keras download cache in named volumes, so they remain available when the container is recreated. Open [http://localhost:8501](http://localhost:8501) and choose either model.

Change the browser-facing port with `HOST_PORT`, for example:

```powershell
$env:HOST_PORT = "8502"
docker compose up --build
```

Then open [http://localhost:8502](http://localhost:8502). The container listens on port 8501 by default. The image does not include trained model files; train once as shown above, or provide an existing `.keras` model in the `models` volume. The TensorFlow image is large, and another computer must download or receive the built image once; Docker avoids reinstalling each Python package separately on that computer.

## Research

The transfer learning model is based on the ResNet architecture introduced in [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) by He et al. (CVPR 2016).

## License

No license has been added to this repository yet.

