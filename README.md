# UMPSA Smart Waste Sorting Assistant

An AI-powered web application built for **BSD3513 (Introduction to Artificial Intelligence)** to assist students and staff at **Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA)** in sorting waste into the correct campus recycling bins using Computer Vision and Explainable AI (Grad-CAM).

* **Live Web Scanner:** [https://umpsa-waste-scanner.web.app/](https://umpsa-waste-scanner.web.app/)
* **AI Inference API:** [https://umpsa-smart-waste-sorting.onrender.com](https://umpsa-smart-waste-sorting.onrender.com)

---

## Key Features

* **4-Class Waste Classification:** Fine-tuned **EfficientNet-B0** model trained to classify waste items into UMPSA's four campus disposal categories.
* **Explainable AI (Grad-CAM):** Generates a real-time Gradient-weighted Class Activation Mapping heatmap alongside every prediction to highlight which visual features influenced the model's decision.
* **Cross-Device Camera & Upload:** Supports live webcam and mobile rear-camera capture via WebRTC (`getUserMedia`) as well as standard image uploads over HTTPS.
* **Client-Side Edge Preprocessing:** Resizes images to `224 × 224` pixels in the browser before transmission, cutting payload size by >95% (~25 KB per scan) for fast mobile uploads and low server memory usage.
* **Live Campus Scan Analytics:** Logs waste classifications, confidence scores, and campus zones (Gambang & Pekan) in real time using **Firebase Cloud Firestore**.

---

## UMPSA Recycling Bin Mapping

| AI Predicted Class | Designated Campus Bin | Disposal Guidelines |
| :--- | :--- | :--- |
| **Paper** | Blue Bin | Clean paper, cardboard, newspapers, and boxes (keep dry and free of food stains). |
| **Plastic and Metals** | Orange Bin | Plastic bottles, containers, aluminum drink cans, and tin cans (empty and rinse first). |
| **Glass** | Brown Bin | Glass bottles and jars (remove caps and rinse before disposal). |
| **Other Waste** | General Waste Bin | Food leftovers, contaminated packaging, tissues, and non-recyclable items. |

---

## System Architecture

```text
[ Mobile / Laptop Browser ]
   ├── WebRTC Camera / File Input -> Client-Side Canvas Resize (224x224 JPEG)
   ├── HTTPS POST /predict ──────► [ Render.com Docker Container ]
   │                                  ├── Flask + Gunicorn Server
   │                                  ├── PyTorch EfficientNet-B0 Inference
   │                                  └── Pure NumPy/PIL Grad-CAM Heatmap
   └── Real-Time Logging ────────► [ Firebase Cloud Firestore ]
```

### Tech Stack
* **Deep Learning & XAI:** PyTorch, Torchvision (`EfficientNet-B0`), NumPy, Pillow (PIL)
* **Backend & Deployment:** Python 3.10, Flask, Gunicorn, Docker, Render.com
* **Frontend & Cloud:** HTML5, CSS3, JavaScript (ES Modules), Firebase Hosting, Firebase Cloud Firestore

---

## Project Structure

```text
├── backend/
│   ├── app.py                           # Flask REST API, EfficientNet-B0 inference & Grad-CAM generator
│   ├── best_efficientnet_b0_4class.pth  # Trained 4-class EfficientNet-B0 model weights
│   ├── Dockerfile                       # Container configuration for Render deployment
│   └── requirements.txt                 # Lightweight Python dependencies (CPU PyTorch, Flask, PIL, NumPy)
├── public/
│   └── index.html                       # Responsive scanner UI, WebRTC camera, Firestore live stats
├── firebase.json                        # Firebase Hosting configuration
└── README.md                            # Project documentation
```

---

## API Reference

### Health Check
```http
GET /
```
**Response:**
```json
{
  "status": "UMPSA Smart Waste API is running"
}
```

### Waste Classification & Grad-CAM
```http
POST /predict
Content-Type: multipart/form-data
```
* **Form Field:** `image` (JPEG/PNG image file)

**Sample Response:**
```json
{
  "waste_type": "Plastic and Metals",
  "confidence": 96.42,
  "bin": "Orange Bin",
  "bin_color": "#ea580c",
  "instruction": "Empty and rinse plastic bottles or metal cans before placing them in the Orange Bin.",
  "gradcam_image": "data:image/jpeg;base64,..."
}
```

---

## Local Setup & Deployment

### 1. Run the AI Backend Locally (Docker)
```bash
cd backend
docker build -t umpsa-waste-api .
docker run -p 5000:5000 umpsa-waste-api
```
The API will be available at `http://localhost:5000`.

### 2. Deploy the Frontend (Firebase Hosting)
1. Add your Firebase Web App credentials to `firebaseConfig` and set `API_URL` in `public/index.html`.
2. Deploy to Firebase Hosting:
   ```bash
   firebase deploy --only hosting
   ```

---

## Course & Author Information

* **Course:** BSD3513 – Introduction to Artificial Intelligence
* **Institution:** Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA)
* **Developed By:** `<Your Name>` (`<Your Matric ID>`)
