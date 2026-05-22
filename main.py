"""
PDF Layout Analysis using LOCAL DocLayout-YOLO Model
----------------------------------------------------

Uses local model:
    doclayout_yolo_d4la_imgsz1600_from_scratch.pt

Features
--------
✓ PDF input
✓ Layout detection
✓ Detect:
    - Text
    - Tables
    - Pictures
    - Headers
    - Footers
    - Titles
    - Captions
✓ Annotated output images
✓ JSON export

Install
-------
pip install ultralytics pymupdf pillow opencv-python numpy torch

Usage
-----
python layout_yolo.py

Place:
    input.pdf
    doclayout_yolo_d4la_imgsz1600_from_scratch.pt

in same folder
"""

import os
import json
import fitz
import cv2
import numpy as np
import torch

from PIL import Image
import requests
from transformers import CLIPProcessor, CLIPModel
from ultralytics import YOLO
from doclayout_yolo import YOLOv10

# ============================================================
# MONKEYPATCH FOR DOCLAYOUT-YOLO
# ============================================================
try:
    import torch.nn.functional as F
    import doclayout_yolo.nn.modules.g2l_crm as g2l_crm

    def patched_dilated_conv(self, x, dilation):
        weight = self.dcv.conv.weight
        padding = dilation * (self.k // 2)
        x = F.conv2d(x, weight, stride=1, padding=padding, dilation=dilation)
        if hasattr(self.dcv, "bn"):
            x = self.dcv.bn(x)
        if hasattr(self.dcv, "act"):
            x = self.dcv.act(x)
        return x

    g2l_crm.DilatedBlock.dilated_conv = patched_dilated_conv
    print("Successfully monkeypatched doclayout_yolo.nn.modules.g2l_crm.CRM.dilated_conv (via DilatedBlock)")
except Exception as e:
    print(f"Note: doclayout_yolo monkeypatch not applied: {e}")

# ============================================================
# CONFIG
# ============================================================

PDF_PATH = "input.pdf"

OUTPUT_DIR = "layout_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# DEVICE & MODELS
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ============================================================
# LAZY MODEL INITIALIZATION
# ============================================================

layout_model = None
clip_model = None
clip_processor = None

def load_layout_model():
    global layout_model
    if layout_model is None:
        model_path = os.path.join(os.path.dirname(__file__), "DocLayout-YOLO-DocLayNet-from_scratch", "doclayout_yolo_doclaynet_imgsz1120_from_scratch.pt")
        if not os.path.exists(model_path):
            model_path = "doclayout_yolo_doclaynet_imgsz1120_from_scratch.pt"
        print(f"Loading local YOLO layout model from {model_path}...")
        layout_model = YOLOv10(model_path)
        print("Local YOLO layout model loaded successfully.")
    return layout_model

def load_clip():
    global clip_model, clip_processor
    if clip_model is None or clip_processor is None:
        print("Loading CLIP model (openai/clip-vit-base-patch32)...")
        try:
            try:
                # Try loading from local cache first
                clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(DEVICE)
                clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
                print("CLIP model loaded successfully from local cache.")
            except Exception:
                # Fallback to downloading/updating from hub
                clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
                clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                print("CLIP model loaded successfully from Hub.")
        except Exception as e:
            print(f"Error loading CLIP model: {e}")
    return clip_model, clip_processor

from transformers import AutoProcessor, AutoModelForImageTextToText

OCR_DEVICE = DEVICE
vlm_model = None
vlm_processor = None

def load_vlm():
    global vlm_model, vlm_processor, OCR_DEVICE
    if vlm_model is None or vlm_processor is None:
        print("Loading google/gemma-4-E2B-it VLM model for OCR...")
        try:
            # Attempt loading on CUDA in float16 first to fit in VRAM, fallback to CPU in bfloat16 on error/OOM
            try:
                try:
                    # Try local cache first
                    vlm_model = AutoModelForImageTextToText.from_pretrained(
                        "google/gemma-4-E2B-it",
                        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16,
                        low_cpu_mem_usage=True,
                        local_files_only=True
                    ).to(DEVICE)
                    vlm_processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it", local_files_only=True)
                    print(f"VLM OCR model loaded from local cache on {DEVICE}.")
                except Exception:
                    # Fallback to downloading/updating from hub
                    vlm_model = AutoModelForImageTextToText.from_pretrained(
                        "google/gemma-4-E2B-it",
                        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16,
                        low_cpu_mem_usage=True
                    ).to(DEVICE)
                    vlm_processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it")
                    print(f"VLM OCR model loaded from hub on {DEVICE}.")
            except Exception as oom:
                print(f"Failed to load VLM OCR model on {DEVICE} ({oom}). Falling back to CPU in bfloat16 to conserve memory.")
                try:
                    vlm_model = AutoModelForImageTextToText.from_pretrained(
                        "google/gemma-4-E2B-it",
                        torch_dtype=torch.bfloat16,
                        low_cpu_mem_usage=True,
                        local_files_only=True
                    ).to("cpu")
                    vlm_processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it", local_files_only=True)
                    print("VLM OCR model loaded from local cache on CPU.")
                except Exception:
                    vlm_model = AutoModelForImageTextToText.from_pretrained(
                        "google/gemma-4-E2B-it",
                        torch_dtype=torch.bfloat16,
                        low_cpu_mem_usage=True
                    ).to("cpu")
                    vlm_processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it")
                    print("VLM OCR model loaded from hub on CPU.")
                OCR_DEVICE = "cpu"

            print("VLM processor loaded.")
        except Exception as e:
            print(f"Warning: Could not load google/gemma-4-E2B-it VLM. OCR will be skipped. Error: {e}")
            vlm_model = None
            vlm_processor = None
    return vlm_model, vlm_processor


def perform_vlm_ocr(crop_img):
    load_vlm()
    if vlm_model is None or vlm_processor is None:
        return ""
    try:
        if crop_img.mode != "RGB":
            crop_img = crop_img.convert("RGB")

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Please transcribe the text from this image exactly. Only output the transcription, do not add any commentary."}
                    ]
                }
            ]
            prompt_text = vlm_processor.apply_chat_template(messages, add_generation_prompt=True)
        except Exception:
            prompt_text = "<image>Please transcribe the text from this image exactly."

        inputs = vlm_processor(images=crop_img, text=prompt_text, return_tensors="pt").to(OCR_DEVICE)
        with torch.no_grad():
            generated_ids = vlm_model.generate(**inputs, max_new_tokens=512)

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        text = vlm_processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return text
    except Exception as e:
        print(f"Error during VLM OCR: {e}")
        return ""

# ============================================================
# CLASS LABELS
# ============================================================

CLASS_NAMES = {
    0: "Caption",
    1: "Footnote",
    2: "Formula",
    3: "List-item",
    4: "Page-footer",
    5: "Page-header",
    6: "Picture",
    7: "Section-header",
    8: "Table",
    9: "Text",
    10: "Title"
}

# ============================================================
# COLORS
# ============================================================

COLORS = {
    "Caption": (255, 0, 255),
    "Footnote": (128, 0, 128),
    "Formula": (0, 255, 255),
    "List-item": (255, 128, 0),
    "Page-footer": (165, 42, 42),
    "Page-header": (255, 165, 0),
    "Picture": (128, 0, 255),
    "Section-header": (0, 128, 255),
    "Table": (255, 0, 0),
    "Text": (0, 0, 255),
    "Title": (0, 255, 0),
    "Chart (Bar)": (255, 255, 0),      # Cyan
    "Chart (Line)": (255, 128, 0),     # Orange
    "Chart (Pie)": (0, 255, 255),      # Yellow
    "Chart (Flow)": (0, 165, 255),     # Amber/Orange-red
    "Chart (Radar)": (0, 100, 80),     # Dark Green/Olive
    "Chart (Scatter)": (128, 128, 240),# Light Red/Coral
    "Chart (Other)": (0, 255, 128),    # Spring Green
    "Logo": (203, 192, 255)            # Pink/Orchid for Logo
}

# ============================================================
# PDF TO IMAGES
# ============================================================

def pdf_to_images(pdf_path, zoom=2):

    doc = fitz.open(pdf_path)

    pages = []

    for page_num in range(len(doc)):

        page = doc[page_num]

        pix = page.get_pixmap(
            matrix=fitz.Matrix(zoom, zoom)
        )

        img = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        pages.append(img)

    return pages

# ============================================================
# BOX MERGING UTILITIES
# ============================================================

def should_merge(bbox1, bbox2, threshold=80):
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Horizontal distance
    dx = max(0, x1_1 - x2_2, x1_2 - x2_1)
    # Vertical distance
    dy = max(0, y1_1 - y2_2, y1_2 - y2_1)
    
    return dx <= threshold and dy <= threshold

def merge_boxes(pic_boxes, threshold=80):
    merged = [dict(b) for b in pic_boxes]
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            for j in range(i + 1, n):
                b1 = merged[i]["bbox"]
                b2 = merged[j]["bbox"]
                if should_merge(b1, b2, threshold):
                    new_bbox = [
                        min(b1[0], b2[0]),
                        min(b1[1], b2[1]),
                        max(b1[2], b2[2]),
                        max(b1[3], b2[3])
                    ]
                    merged[i]["bbox"] = new_bbox
                    merged[i]["confidence"] = max(merged[i]["confidence"], merged[j]["confidence"])
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return merged

# ============================================================
# CHART BOUNDING BOX REFINE
# ============================================================

def refine_chart_bounding_boxes(pil_image, detections):
    load_clip()
    img_np = np.array(pil_image)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    refined_detections = []
    
    # Threshold: background is white (255), foreground is < 250
    _, base_binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    img_width, img_height = pil_image.width, pil_image.height
    
    for det in detections:
        if not det["type"].startswith("Chart"):
            refined_detections.append(det)
            continue
            
        x1, y1, x2, y2 = det["bbox"]
        
        # Mask out all OTHER detections
        binary = base_binary.copy()
        for odet in detections:
            if odet is det:
                continue
            ox1 = max(0, min(odet["bbox"][0], img_width))
            oy1 = max(0, min(odet["bbox"][1], img_height))
            ox2 = max(0, min(odet["bbox"][2], img_width))
            oy2 = max(0, min(odet["bbox"][3], img_height))
            binary[oy1:oy2, ox1:ox2] = 0
            
        # Dilate to connect nearby elements
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (80, 80))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_boxes = []
        for c in contours:
            cx, cy, cw, ch = cv2.boundingRect(c)
            contour_boxes.append([cx, cy, cx + cw, cy + ch])
            
        best_cbox = None
        max_overlap = 0.0
        
        # Find contour box with maximum overlap with the chart box
        for cb in contour_boxes:
            cx1, cy1, cx2, cy2 = cb
            ix1 = max(x1, cx1)
            iy1 = max(y1, cy1)
            ix2 = min(x2, cx2)
            iy2 = min(y2, cy2)
            
            if ix2 > ix1 and iy2 > iy1:
                intersection = (ix2 - ix1) * (iy2 - iy1)
                box_area = (x2 - x1) * (y2 - y1)
                overlap = intersection / box_area
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_cbox = cb
                    
        # Apply refinement if it overlaps significantly and is not the whole page
        if best_cbox is not None and max_overlap > 0.5:
            cx1, cy1, cx2, cy2 = best_cbox
            page_area = img_width * img_height
            cbox_area = (cx2 - cx1) * (cy2 - cy1)
            
            if cbox_area < 0.9 * page_area:
                try:
                    crop_img = pil_image.crop((cx1, cy1, cx2, cy2))
                    if crop_img.width > 0 and crop_img.height > 0:
                        prompts_3way = [
                            "a photograph of a real-world object, person, face, or scenery",
                            "a corporate logo, brand emblem, icon, trademark, or small sign",
                            "a chart, graph, plot, or data diagram containing axes, bars, lines, or circles"
                        ]
                        inputs = clip_processor(
                            text=prompts_3way,
                            images=crop_img,
                            return_tensors="pt",
                            padding=True
                        ).to(DEVICE)

                        with torch.no_grad():
                            outputs = clip_model(**inputs)
                            probs = outputs.logits_per_image.softmax(dim=-1)

                        idx_max = torch.argmax(probs, dim=-1).item()
                        if idx_max == 2:
                            print(f"-> Refined bbox for {det['type']} from [{x1}, {y1}, {x2}, {y2}] to [{cx1}, {cy1}, {cx2}, {cy2}]")
                            det["bbox"] = [cx1, cy1, cx2, cy2]
                except Exception as e:
                    print(f"Error during CLIP refinement verification: {e}")
                    
        refined_detections.append(det)
        
    return refined_detections

# ============================================================
# ANALYZE LAYOUT
# ============================================================

def analyze_layout(pil_image, page_segments=None, run_clip=True, run_ocr=True, zoom=2.0, merge_threshold=80):
    if run_clip:
        load_clip()
    if run_ocr:
        load_vlm()
    pic_detections = []
    other_detections = []

    if page_segments is None:
        model = load_layout_model()
        results = model.predict(pil_image, imgsz=1120, conf=0.2, device=DEVICE)
        for r in results:
            boxes = r.boxes
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu().item())
                cls_id = int(box.cls[0].cpu().item())
                label = CLASS_NAMES.get(cls_id, "Text")
                label = label.replace(" ", "-").replace("_", "-")
                det = {
                    "type": label,
                    "confidence": conf,
                    "bbox": [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])]
                }
                if label == "Picture":
                    pic_detections.append(det)
                else:
                    other_detections.append(det)
    else:
        for segment in page_segments:
            left = segment.get("left", 0)
            top = segment.get("top", 0)
            width = segment.get("width", 0)
            height = segment.get("height", 0)

            # Scale coordinates from PDF points to pixel coordinates
            x1 = int(left * zoom)
            y1 = int(top * zoom)
            x2 = int((left + width) * zoom)
            y2 = int((top + height) * zoom)

            img_width, img_height = pil_image.width, pil_image.height
            x1 = max(0, min(x1, img_width))
            y1 = max(0, min(y1, img_height))
            x2 = max(0, min(x2, img_width))
            y2 = max(0, min(y2, img_height))

            if x2 <= x1 or y2 <= y1:
                continue

            raw_label = segment.get("type", "Text")
            label = raw_label.replace(" ", "-").replace("_", "-")

            det = {
                "type": label,
                "confidence": 1.0,
                "bbox": [x1, y1, x2, y2]
            }

            if label == "Picture":
                pic_detections.append(det)
            else:
                other_detections.append(det)

    merged_pic_detections = merge_boxes(pic_detections, threshold=merge_threshold)
    if len(pic_detections) > len(merged_pic_detections):
        print(f"Merged picture boxes: {len(pic_detections)} -> {len(merged_pic_detections)}")

    if run_clip and clip_model is not None and clip_processor is not None:
        for det in merged_pic_detections:
            x1, y1, x2, y2 = det["bbox"]
            label = "Picture"

            width = x2 - x1
            height = y2 - y1

            if width >= 150 and height >= 120:
                try:
                    crop_img = pil_image.crop((int(x1), int(y1), int(x2), int(y2)))
                    if crop_img.width > 0 and crop_img.height > 0:
                        prompts_3way = [
                            "a photograph of a real-world object, person, face, or scenery",
                            "a corporate logo, brand emblem, icon, trademark, or small sign",
                            "a chart, graph, plot, or data diagram containing axes, bars, lines, or circles"
                        ]
                        inputs = clip_processor(
                            text=prompts_3way,
                            images=crop_img,
                            return_tensors="pt",
                            padding=True
                        ).to(DEVICE)

                        with torch.no_grad():
                            outputs = clip_model(**inputs)
                            logits_per_image = outputs.logits_per_image
                            probs = logits_per_image.softmax(dim=-1)

                        idx_max = torch.argmax(probs, dim=-1).item()
                        if idx_max == 1:
                            label = "Logo"
                            print(f"-> CLIP reclassified picture to Logo (prob: {probs[0][1].item():.2f}) at bbox [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
                        elif idx_max == 2:
                            # Secondary CLIP classification including radar and scatter charts
                            chart_prompts = [
                                "a bar chart, column chart, or bar graph",
                                "a line chart, line graph, or trend plot",
                                "a pie chart, donut chart, or circular sector chart",
                                "a flowchart, block diagram, process chart, or system map",
                                "a radar chart, spider chart, or polar chart",
                                "a scatter plot, scatter chart, or dot plot graph"
                            ]
                            inputs_chart = clip_processor(
                                text=chart_prompts,
                                images=crop_img,
                                return_tensors="pt",
                                padding=True
                            ).to(DEVICE)

                            with torch.no_grad():
                                outputs_chart = clip_model(**inputs_chart)
                                logits_chart = outputs_chart.logits_per_image
                                probs_chart = logits_chart.softmax(dim=-1)

                            idx_chart = torch.argmax(probs_chart, dim=-1).item()
                            if idx_chart == 0:
                                label = "Chart (Bar)"
                            elif idx_chart == 1:
                                label = "Chart (Line)"
                            elif idx_chart == 2:
                                label = "Chart (Pie)"
                            elif idx_chart == 3:
                                label = "Chart (Flow)"
                            elif idx_chart == 4:
                                label = "Chart (Radar)"
                            elif idx_chart == 5:
                                label = "Chart (Scatter)"
                            else:
                                label = "Chart (Other)"

                            print(f"-> CLIP reclassified picture to {label} (prob: {probs_chart[0][idx_chart].item():.2f}) at bbox [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
                except Exception as e:
                    print(f"Error running CLIP classification: {e}")

            det["type"] = label

    # Combine detections to refine bounding boxes
    all_detections = merged_pic_detections + other_detections
    if run_clip and clip_model is not None and clip_processor is not None:
        refined_detections = refine_chart_bounding_boxes(pil_image, all_detections)
    else:
        refined_detections = all_detections
    
    # Perform VLM OCR on every bounding box crop
    if run_ocr and vlm_model is not None and vlm_processor is not None:
        print(f"Performing VLM OCR on {len(refined_detections)} bounding boxes...")
        for idx, det in enumerate(refined_detections):
            bx1, by1, bx2, by2 = det["bbox"]
            try:
                crop_img = pil_image.crop((bx1, by1, bx2, by2))
                ocr_text = perform_vlm_ocr(crop_img)
                det["text"] = ocr_text
                if ocr_text:
                    print(f"-> Box {idx+1}/{len(refined_detections)} [{det['type']}]: {ocr_text[:60]}...")
                else:
                    print(f"-> Box {idx+1}/{len(refined_detections)} [{det['type']}]: No text extracted.")
            except Exception as ocr_err:
                print(f"Error transcribing box {idx+1}: {ocr_err}")
                det["text"] = ""
    else:
        for det in refined_detections:
            det["text"] = ""
    
    return refined_detections

# ============================================================
# DRAW ANNOTATIONS
# ============================================================

def draw_annotations(pil_image, detections):

    image = np.array(pil_image)

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    for det in detections:

        label = det["type"]

        conf = det["confidence"]

        x1, y1, x2, y2 = det["bbox"]

        color = COLORS.get(label, (0, 255, 255))

        # Draw rectangle
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        text = f"{label} {conf:.2f}"

        # Text size
        (tw, th), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            2
        )

        # Background
        cv2.rectangle(
            image,
            (x1, y1 - th - 10),
            (x1 + tw, y1),
            color,
            -1
        )

        # Text
        cv2.putText(
            image,
            text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    return image

# ============================================================
# MAIN
# ============================================================

def main():

    if not os.path.exists(PDF_PATH):
        print(f"PDF not found: {PDF_PATH}")
        return

    print("Converting PDF to images...")

    pages = pdf_to_images(PDF_PATH)

    print(f"Total pages: {len(pages)}")

    all_results = []

    for idx, page in enumerate(pages):

        page_num = idx + 1
        print(f"\nProcessing page {page_num}/{len(pages)}")

        detections = analyze_layout(page, None)

        all_results.append({
            "page": page_num,
            "detections": detections
        })

        annotated = draw_annotations(page, detections)

        save_path = os.path.join(
            OUTPUT_DIR,
            f"page_{page_num}_annotated.png"
        )

        cv2.imwrite(save_path, annotated)

        print(f"Saved: {save_path}")

    # Save JSON
    json_path = os.path.join(
        OUTPUT_DIR,
        "layout_results.json"
    )

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nDONE")
    print(f"Results saved to: {json_path}")

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()