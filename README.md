<div align="center">

![Bird vs. Drone Classifier Thumbnail](thumbnail.png)

# 🦅 Bird vs. Drone Classifier 🛸

**Dual-Model Aerial Object Detection & Classification Pipeline powered by YOLOv8n + MobileNetV3-Large**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8n-Ultralytics-00FFFF?style=for-the-badge)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

[Overview](#-overview) • [Approach & Evolution](#-approach--evolution) • [Architecture](#-architecture) • [15-Image Test Run](#-15-image-validation-summary) • [Run Locally](#-run-locally) • [Deploy](#-deploy-on-streamlit-cloud)

</div>

---

## 🎯 Overview

Distinguishing **birds** from **drones** in real-world sky imagery is challenging because targets are often small against wide backgrounds, backlit, or motion-blurred. Instead of relying on a single classifier alone, this application combines:

1. **YOLOv8n (`yolov8n.pt`)** — Localizes flying objects in the frame, generates annotated bounding boxes, and isolates the target with a **15% padded crop**.
2. **Fine-Tuned MobileNetV3-Large (`fine_tuned_aerial_model.pth`)** — Classifies the focused crop (or full image fallback) into **Bird** vs. **Drone** with calibrated softmax probabilities.
3. **Confidence-Based Clash Resolution** — Compares both signals and resolves disagreements using the **highest confidence score**.

---

## 🧠 Approach & Evolution

<details open>
<summary><b>Step 1 — Starting with a Single Classifier (Baseline)</b></summary>

- **Initial setup:** Wrapped a standalone `EfficientNet-B0` binary classifier in Streamlit for single-image and batch inference.
- **Limitation observed:** Full-frame classifiers struggle when a drone or bird occupies only a tiny fraction of a wide sky/landscape photo, leading to background sensitivity and misclassifications.

</details>

<details>
<summary><b>Step 2 — Dual-Classifier Ensemble & Clash Resolution</b></summary>

- **Experiment:** Tested pairing `MobileNetV3-Large` (`fine_tuned_aerial_model.pth`) with `EfficientNet-B0` using a *"highest confidence wins on clash"* rule.
- **Takeaway:** While the clash-resolution mechanism worked well, `EfficientNet-B0` still suffered from full-frame background noise and was replaced.

</details>

<details open>
<summary><b>Step 3 — Final Pipeline: YOLOv8n Localization + MobileNetV3-Large Classification</b></summary>

- **Why YOLOv8n + MobileNetV3-Large works better:**
  1. **Target Isolation:** `YOLOv8n` finds the flying object and passes a **15%-padded crop** to `MobileNetV3-Large`, eliminating empty-sky distraction.
  2. **COCO Label Mapping:** `YOLOv8n` natively detects `bird` (class `14`) and flags aerial vehicles (`airplane` / `kite`) as a `Drone` signal (toggleable in the sidebar).
  3. **Graceful Fallback:** For tiny or distant targets where `YOLOv8n` finds no bounding box, `MobileNetV3-Large` classifies the full image directly.
  4. **Confidence Arbitration:** When both models emit a Bird/Drone prediction:
     - **Agreed** → Uses the shared label and averages their confidences.
     - **Clashed** → Picks whichever model has the **higher confidence**.

</details>

---

## 🏗️ Architecture

![Dual-Model Pipeline Architecture](architecture_diagram.png)

```mermaid
flowchart LR
    A["Input Aerial Image"] --> B["1. YOLOv8n Detector<br/>(yolov8n.pt)"]
    B -- "Bounding Box<br/>(15% padding)" --> C["2. MobileNetV3-Large<br/>(fine_tuned_aerial_model.pth)"]
    B -- "COCO Label + Conf<br/>(bird / airplane / kite)" --> D{"Ensemble Decision"}
    C -- "Softmax Probs<br/>(Bird % vs Drone %)" --> D
    D -- "Agreed" --> E["Shared Label<br/>(Avg Confidence)"]
    D -- "Clashed" --> F["Highest Confidence<br/>Winner"]
    D -- "No YOLO Box" --> G["MobileNetV3-Large<br/>Prediction"]
```

---

## ✨ App Features

- **📷 Single Image & Webcam Mode:** Upload `.jpg`, `.jpeg`, `.png`, `.webp`, or `.bmp` images (or capture via webcam) to view YOLOv8n bounding boxes, the cropped input fed to MobileNetV3-Large, individual model confidences, and the final decision.
- **🗂️ Batch Classification & CSV Export:** Process multiple images at once with summary metrics (`Total`, `Birds`, `Drones`, `YOLO Detections`) and one-click CSV download.
- **⚙️ Interactive Sidebar Controls:**
  - Toggle **MobileNetV3 Class Mapping** (`0: Bird, 1: Drone` or swapped)
  - Switch **Preprocessing** (`Resize 256 + CenterCrop 224` or `Direct Resize 224×224`)
  - Toggle **Crop YOLO detection for MobileNetV3** and **Map COCO airplane/kite → Drone**
  - Adjust **YOLOv8n** (`0.10–0.90`) and **Final Confidence** (`0.50–0.99`) thresholds

---

## 📊 15-Image Validation Summary

Tested across 15 mixed aerial images (see [`predictions.csv`](predictions.csv) for full per-image outputs):

| Metric | Result |
|---|---|
| **Total Images Tested** | `15` |
| **Predicted Drones** | `9` |
| **Predicted Birds** | `6` |
| **Model Agreements (YOLOv8n + MobileNetV3)** | `8` |
| **Clashes Resolved by Highest Confidence** | `2` (both won by `MobileNetV3-Large`) |
| **MobileNetV3-Large Fallbacks (no YOLO Bird/Drone box)** | `5` |

---

## 🚀 Run Locally

```bash
git clone https://github.com/Prktriesitout/BirdsOrDroneClassifier.git
cd BirdsOrDroneClassifier
pip install -r requirements.txt
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repository to GitHub (already configured with [`requirements.txt`](requirements.txt) and [`packages.txt`](packages.txt) for headless OpenCV support).
2. Go to [share.streamlit.io](https://share.streamlit.io/) → **Create app**.
3. Select `Prktriesitout/BirdsOrDroneClassifier`, branch `main`, and main file path `app.py`, then click **Deploy**.

---

## 📁 Repository Structure

```text
BirdsOrDroneClassifier/
├── app.py                         # Streamlit application (YOLOv8n + MobileNetV3-Large)
├── fine_tuned_aerial_model.pth    # Fine-tuned MobileNetV3-Large weights (2 classes)
├── yolov8n.pt                     # Ultralytics YOLOv8n object detector weights
├── requirements.txt               # Python dependencies
├── packages.txt                   # Linux system libraries (libgl1, libglib2.0-0)
├── predictions.csv                # Sample 15-image batch output
├── thumbnail.png                  # Project thumbnail
├── architecture_diagram.png       # Pipeline architecture infographic
└── README.md                      # Project documentation
```
