# Lego Assembly Quality Control System

Computer vision-based quality control for manufacturing assembly verification, demonstrated with Lego Technic engine build.

## Problem

Manufacturing assembly errors cost billions annually:
- Automotive recalls due to assembly defects
- Aerospace safety incidents from incorrect builds
- Electronics failures from improper assembly
- Manual quality inspection is slow, error-prone, and expensive

Traditional quality control happens AFTER assembly completion - too late to prevent costly mistakes.

## Solution

Real-time AI-powered assembly verification that:
- Validates each assembly step before proceeding to next step
- Detects errors immediately (missing pieces, wrong pieces, incorrect orientation)
- Provides instant feedback to assembler
- Scales from simple demonstrations (Lego) to complex manufacturing processes

## Demo: Lego Technic Engine Assembly

Using a Lego Technic engine build as proof-of-concept, this system demonstrates how computer vision can verify assembly correctness in real-time.

**Current implementation (v1.0):**
- 5-step assembly verification
- Feature-based similarity matching
- Web UI with drag-and-drop photo upload
- Three-state verdict: Pass / Fail / Uncertain
- Local inference (runs on MacBook, no cloud required)

## Technical Approach

### Version 1.0 (Current): Feature Similarity Matching

**Architecture:**
- Pre-trained MobileNetV2 for feature extraction
- 1280-dimensional image embeddings
- Cosine similarity matching against reference database
- Confidence threshold: 80% (configurable)

**Workflow:**
1. Capture reference images of correct assembly states (3-10 images per step)
2. Extract feature vectors using MobileNetV2
3. Store reference features as L2-normalized centroids in database
4. For verification: extract features from test image
5. Compare to all reference steps using cosine similarity
6. Return three-state verdict (pass/fail/uncertain) with confidence score

**Advantages:**
- Fast inference (<100ms on MacBook)
- No training required (uses pre-trained model)
- Works with minimal reference images (3-10 per step)
- Lightweight and portable

**Limitations:**
- Cannot identify SPECIFIC errors (only "correct" vs "incorrect")
- Sensitive to camera angle and lighting variations
- No spatial understanding of piece locations

### Version 2.0 (Planned): Object Detection with YOLO

**Architecture:**
- YOLOv8 for real-time object detection
- Bounding box detection for individual Lego pieces
- Spatial relationship analysis
- Position and orientation verification

**Workflow:**
1. Annotate training data with bounding boxes for each piece
2. Train YOLOv8 model on annotated Lego assembly images
3. For verification: detect all pieces and their positions
4. Compare detected configuration to reference configuration
5. Identify specific errors (missing piece, wrong location, incorrect orientation)

**Advantages:**
- Identifies SPECIFIC errors ("missing red 2x4 brick in position X")
- Spatial understanding (piece positions matter)
- More robust to lighting/angle variations
- Can highlight exact problem area

**Comparison to v1.0:**
- More accurate error identification
- Requires more training data (bounding box annotations)
- Slightly slower inference (still real-time capable)
- Better for complex assemblies with many small pieces

**Both versions will be implemented and compared for:**
- Accuracy
- Inference speed
- Data requirements
- Error detection specificity
- Real-world deployment feasibility

## Quick Start

### Quick Demo (2 commands)

Reference images and the pre-built feature database are included in the repo — no setup needed:

```bash
pip install -r requirements.txt
python3 -m uvicorn app:app --port 8000
```

Then open **http://localhost:8000** and drag in a photo.

### Full Installation (from scratch)
```bash
# Clone repository
git clone https://github.com/YourUsername/lego-assembly-qc.git
cd lego-assembly-qc

# Install dependencies
pip install -r requirements.txt
```

### Build Reference Database (optional — already included)
```bash
# Only needed if you add new reference images or want to rebuild.
# Place reference images in data/reference/ folder:
# data/reference/step_452/IMG_001.jpg
# data/reference/step_501/IMG_001.jpg
# etc.

python3 feature_extractor.py
```

### Launch Web UI
```bash
python3 -m uvicorn app:app --reload --port 8000
```

Then open **http://localhost:8000** in your browser. Drag and drop a photo of your assembly to verify it.

The web UI shows:
- **Verdict** — Pass, Fail, or Uncertain with confidence percentage
- **Similarity scores** — bar chart comparing against all reference steps
- **Confusion warnings** — flags when two steps score within 5% of each other
- **Assembly progress** — current step, total steps, and next step
- **Expected vs Actual** — optional step selection to check for mismatches

### CLI Verification

**Test a single image:**
```bash
python3 test_verification.py path/to/test_image.jpg
```

**Test with expected step:**
```bash
python3 test_verification.py path/to/test_image.jpg --expected step_452
```

**Test all images in data/test/:**
```bash
python3 test_verification.py --test-all
```

**Custom threshold:**
```bash
python3 test_verification.py path/to/test_image.jpg --threshold 0.85
```

## Project Structure

```
lego-assembly-qc/
├── app.py                 # FastAPI backend (image upload + verification API)
├── feature_extractor.py   # MobileNetV2 feature extraction + reference DB builder
├── verifier.py            # Cosine similarity matching and verification logic
├── test_verification.py   # CLI testing script (single image or batch)
├── requirements.txt       # Python dependencies
├── README.md
├── anki_notecards.md      # ML/AI study notecards related to this project
├── .gitignore
├── static/
│   └── index.html         # Web UI (drag-and-drop upload, results dashboard)
├── data/
│   ├── reference/         # Reference images (3-10 per step)
│   │   ├── step_452/
│   │   ├── step_501/
│   │   ├── step_612/
│   │   ├── step_616/
│   │   └── step_617/
│   └── test/              # Test images for validation
├── models/                # Generated reference_features.pkl
└── output/                # Verification results
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Serves the web UI |
| GET | `/api/steps` | Returns ordered list of assembly steps |
| POST | `/api/verify` | Accepts image upload, returns verification result |

### POST /api/verify

**Request:** `multipart/form-data` with fields:
- `image` (file, required) — photo of assembly
- `expected_step` (string, optional) — e.g. `step_452`

**Response:**
```json
{
  "verdict": "pass",
  "matched_step": "step_452",
  "confidence": 0.9273,
  "all_scores": {
    "step_452": 0.9273,
    "step_501": 0.8436,
    "step_612": 0.7022,
    "step_616": 0.7013,
    "step_617": 0.7996
  },
  "expected_step": null,
  "confusion_warning": null,
  "progress": {
    "current": 1,
    "total": 5,
    "next_step": "step_501"
  },
  "threshold": 0.80
}
```

## Technologies

- **Python 3.9+**
- **PyTorch** — deep learning framework
- **MobileNetV2** — pre-trained feature extraction (v1.0)
- **FastAPI** — web backend and REST API
- **Uvicorn** — ASGI server
- **NumPy / scikit-learn** — similarity computation
- **YOLOv8** — object detection (v2.0, planned)
