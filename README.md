# PDF Layout Analysis & VLM OCR Pipeline

This project implements an intelligent, clean-architecture layout analysis and OCR pipeline for PDF documents. It integrates the **Huridocs PDF Document Layout Analysis** engine with **google/gemma-4-E2B-it** VLM to perform high-fidelity layout segmentation and OCR transcription on every document element.

---

## 🚀 Key Features

1. **Intelligent Layout Extraction**: Vision-based document layout segmentation via the Huridocs API.
2. **Robust VLM OCR**: Crops out each segment and feeds it to `google/gemma-4-E2B-it` for exact vision-to-text transcription.
3. **Logo & Figure Filtering**: Distinguishes between standard photographs, corporate logos, and data graphics using CLIP zero-shot classification.
4. **Chart Type Classification**: Identifies specific chart styles (Bar, Line, Pie, Flowchart, Radar, Scatter) using secondary CLIP scoring.
5. **OpenCV Bounding Box Refinement**: Dynamically expands and aligns chart bounding boxes using visual contour detection.
6. **Detailed Outputs**: Draws color-coded layout annotations on images and writes full segment bounding boxes, types, and transcriptions to a unified JSON database.
7. **Premium Gradio Web UI**: Interactive user interface running on port `7862` that allows users to upload PDFs, tune parameters, and view outputs dynamically.

---

## 🐳 Dockerized Execution (Recommended)

Everything is dockerized into a single, unified Docker Compose stack. A GPU is recommended/required for the pipeline runner services to run CLIP and Gemma-4.

* **Minimum VRAM**: 12 GB (to load the `google/gemma-4-E2B-it` model in `float16` along with CLIP).
* **Recommended VRAM**: 16 GB or more (e.g., NVIDIA T4, L4, RTX 4080, A10G) for optimal performance.
* **CPU Fallback**: If the GPU runs out of memory (OOM) or is unavailable, the pipeline automatically falls back to running the VLM OCR on the CPU in `bfloat16`.

### 1. Configure Hugging Face Token
Since `google/gemma-4-E2B-it` is a gated model, make sure you accept the model terms on Hugging Face and export your HF Token as an environment variable:
```bash
export HF_TOKEN="your_huggingface_token_here"
```

### 2. Running in CLI mode (Process `input.pdf` directly)
1. Place your target PDF at the root directory of the workspace, named `input.pdf`.
2. Run Docker Compose from the root directory:
   ```bash
   # Option A: With environment variable exported
   docker compose up --build pipeline-runner --remove-orphans

   # Option B: Inline token input (avoids warnings)
   HF_TOKEN="your_huggingface_token_here" docker compose up --build pipeline-runner --remove-orphans
   ```
   This command starts the services, executes the pipeline, and exits. Outputs are saved in `layout_output/`.

### 3. Running in Web UI mode (Interactive)
To start the pipeline with the premium Gradio Web interface:
```bash
# Option A: With environment variable exported
docker compose up --build -d pipeline-runner-gui --remove-orphans

# Option B: Inline token input (avoids warnings)
HF_TOKEN="your_huggingface_token_here" docker compose up --build -d pipeline-runner-gui --remove-orphans
```
Once up, open your web browser and navigate to:
👉 **`http://localhost:7862`**

### 4. Viewing Running Logs
Since the Web UI runs in detached mode (`-d`), you can view and monitor the running log files (such as model download progress and pipeline status) using:
```bash
# Stream all container logs
docker compose logs -f

# Stream logs for the GUI service specifically
docker compose logs -f pipeline-runner-gui
```

### 5. Stopping and Restarting the Containers

To stop the running container services without removing them:
```bash
docker compose stop
```

To start previously stopped containers:
```bash
docker compose start
```

To stop and completely remove the containers and network:
```bash
docker compose down
```

To restart the running container services (e.g., after updating configurations or environment variables):
```bash
docker compose restart
```

---

## 🖥️ Gradio Web UI Features

- **Interactive Settings**: Fine-tune PDF rendering zoom levels and bounding-box merge threshold parameters dynamically.
- **Model Toggles**: Enable or disable CLIP picture classification or Gemma VLM OCR tasks on demand.
- **Annotated Page Gallery**: Real-time rendering of segment bounding boxes overlaid on page images.
- **Reconstructed Text Panel**: Structured text transcriptions from all layout elements.
- **Interactive JSON Tree**: Explore structured layout metadata, coordinates, and labels directly in the browser.
- **Download Packages**: Direct exports of raw JSON results and ZIP bundles containing both JSON data and annotated page images.

---

## 🛠️ Manual / Local Execution (Fallback)

If you prefer to run the runner scripts locally outside of Docker:

### 1. Clone the Model Weights
Clone the DocLayout-YOLO model weights repository from Hugging Face:
```bash
git clone https://huggingface.co/juliozhao/DocLayout-YOLO-DocLayNet-from_scratch DocLayout-YOLO-DocLayNet-from_scratch
```

### 2. Setup Local Environment
```bash
source venv/bin/activate
pip install -r requirements-runner.txt
```

### 3. Run the CLI Pipeline
```bash
export HF_TOKEN="your_huggingface_token_here"
python main.py
```

### 4. Run the Web UI App
```bash
export HF_TOKEN="your_huggingface_token_here"
python app_gradio.py
```

---

## 📊 Outputs and Annotation Guidelines

All analysis outputs are saved under the `layout_output/` folder:

- **Annotated Images (`page_<N>_annotated.png`)**:
  Visual representations of the layout overlays. Bounding boxes are color-coded:
  - **Text / Paragraphs**: Red
  - **Section Headers**: Sky Blue
  - **Tables**: Dark Red
  - **Pictures (General)**: Purple
  - **Logos**: Pink
  - **Charts (Bar, Line, Pie, Flow, Radar, Scatter)**: Specific colors (Cyan, Orange, Yellow, etc.)

- **Unified Output Database (`layout_results.json`)**:
  A structured JSON export containing details of all detections across pages:
  ```json
  [
    {
      "page": 1,
      "detections": [
        {
          "type": "Section-header",
          "confidence": 1.0,
          "bbox": [157, 105, 439, 141],
          "text": "MEDIDAS PROVISIONALES SOLICITADAS POR..."
        },
        ...
      ]
    }
  ]
  ```
