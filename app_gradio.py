import os
import sys
import json
import time
import shutil
import tempfile
import zipfile
import requests
import fitz  # PyMuPDF
import cv2
import numpy as np
import torch
from PIL import Image
import gradio as gr

# Ensure we can import main
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
try:
    import main
    HAS_MAIN = True
except Exception as e:
    print(f"Error importing main.py: {e}")
    HAS_MAIN = False

# Check model load status
HAS_CLIP = HAS_MAIN and hasattr(main, 'clip_model') and main.clip_model is not None
HAS_VLM = HAS_MAIN and hasattr(main, 'vlm_model') and main.vlm_model is not None
OCR_DEVICE = main.OCR_DEVICE if HAS_MAIN and hasattr(main, 'OCR_DEVICE') else "unknown"

def check_backend_status():
    model_path = os.path.join(os.path.dirname(__file__), "DocLayout-YOLO-DocLayNet-from_scratch", "doclayout_yolo_doclaynet_imgsz1120_from_scratch.pt")
    if not os.path.exists(model_path):
        model_path = "doclayout_yolo_doclaynet_imgsz1120_from_scratch.pt"
    if os.path.exists(model_path):
        return f"🟢 Local DocLayout-YOLO model available ({model_path})"
    return f"🔴 Local DocLayout-YOLO model NOT found ({model_path})"

def get_system_info():
    info = []
    # CUDA Status
    cuda_avail = torch.cuda.is_available()
    info.append(f"🖥️ Device Type: {'GPU (CUDA)' if cuda_avail else 'CPU'}")
    if cuda_avail:
        try:
            info.append(f"💾 GPU Name: {torch.cuda.get_device_name(0)}")
            info.append(f"📊 Allocated VRAM: {torch.cuda.memory_allocated(0)/(1024**3):.2f} GB")
            info.append(f"📊 Reserved VRAM: {torch.cuda.memory_reserved(0)/(1024**3):.2f} GB")
        except Exception as e:
            info.append(f"💾 GPU Query Error: {e}")
    
    # Models status
    has_layout_loaded = HAS_MAIN and getattr(main, 'layout_model', None) is not None
    has_clip_loaded = HAS_MAIN and getattr(main, 'clip_model', None) is not None
    has_vlm_loaded = HAS_MAIN and getattr(main, 'vlm_model', None) is not None
    info.append(f"🎯 DocLayout-YOLO Model: {'✅ Loaded' if has_layout_loaded else '⏳ Lazy-loaded (on-demand)'}")
    info.append(f"🎨 CLIP Model: {'✅ Loaded' if has_clip_loaded else '⏳ Lazy-loaded (on-demand)'}")
    info.append(f"👁️ Gemma VLM OCR Model: {'✅ Loaded' if has_vlm_loaded else '⏳ Lazy-loaded (on-demand)'}")
    if has_vlm_loaded:
        ocr_dev = getattr(main, 'OCR_DEVICE', 'unknown')
        info.append(f"⚙️ VLM OCR Running Device: {ocr_dev}")
    
    # Environment
    info.append(f"🌐 Layout Engine Status: {check_backend_status()}")
    hf_token_set = "✅ Yes (Length: {})".format(len(os.environ.get("HF_TOKEN", ""))) if os.environ.get("HF_TOKEN") else "❌ No (Hugging Face OCR model might fail if not cached)"
    info.append(f"🔑 HuggingFace Token: {hf_token_set}")
    
    return "\n".join(info)


def process_pdf(pdf_file, zoom, merge_threshold, run_clip, run_ocr, progress=gr.Progress(track_tqdm=True)):
    if not pdf_file:
        raise gr.Error("Please upload a PDF file first.")
    
    if not HAS_MAIN:
        raise gr.Error("Failed to import core pipeline from main.py. Check app logs.")

    # Create temporary directory for annotated page images
    temp_dir = tempfile.mkdtemp()
    
    progress(0, desc="Starting PDF Processing...")
    
    # Step 1: Lazy load models once and convert PDF to images
    progress(0.1, desc="Loading layout model...")
    try:
        main.load_layout_model()
    except Exception as e:
        raise gr.Error(f"Error loading local DocLayout-YOLO model: {e}")
        
    progress(0.15, desc="Converting PDF pages to images...")
    try:
        pages = main.pdf_to_images(pdf_file.name, zoom=zoom)
    except Exception as e:
        raise gr.Error(f"Error rendering PDF pages to images: {e}")
        
    total_pages = len(pages)
    all_results = []
    annotated_image_paths = []
    
    # Lazy load requested models once
    if run_clip:
        progress(0.2, desc="Loading CLIP classification model...")
        main.load_clip()
        
    if run_ocr:
        progress(0.22, desc="Loading Gemma VLM OCR model...")
        main.load_vlm()
    
    # We will process pages sequentially and report progress
    for idx, page in enumerate(pages):
        page_num = idx + 1
        progress_val = 0.25 + (0.65 * (idx / total_pages))
        progress(progress_val, desc=f"Processing page {page_num}/{total_pages}...")
        
        # Call main.analyze_layout directly!
        refined_detections = main.analyze_layout(
            page,
            page_segments=None,
            run_clip=run_clip,
            run_ocr=run_ocr,
            zoom=zoom,
            merge_threshold=merge_threshold
        )

        # Draw annotations on the page image
        annotated_img_np = main.draw_annotations(page, refined_detections)
        
        # Save annotated image to temp directory
        annotated_path = os.path.join(temp_dir, f"page_{page_num}_annotated.png")
        cv2.imwrite(annotated_path, annotated_img_np)
        annotated_image_paths.append(annotated_path)
        
        all_results.append({
            "page": page_num,
            "detections": refined_detections
        })
        
    progress(0.9, desc="Preparing download packages...")
    
    # Save the JSON file in temp dir
    json_path = os.path.join(temp_dir, "layout_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
        
    # Zip up all annotated page images and JSON results
    zip_path = os.path.join(temp_dir, "layout_analysis_results.zip")
    with zipfile.ZipFile(zip_path, "w") as zipf:
        zipf.write(json_path, arcname="layout_results.json")
        for img_path in annotated_image_paths:
            zipf.write(img_path, arcname=os.path.basename(img_path))
            
    progress(1.0, desc="Done!")
    
    # Format a summary for user view
    summary = "### 🎉 Pipeline Execution Complete!\n\n"
    summary += f"- **Total Pages Processed**: {total_pages}\n"
    summary += f"- **Output Directory**: {temp_dir}\n\n"
    summary += "| Page | Segment Count | Detected Types | OCR Length |\n"
    summary += "| :--- | :--- | :--- | :--- |\n"
    
    full_reconstructed_text = ""
    
    for res in all_results:
        p = res["page"]
        dets = res["detections"]
        counts = {}
        ocr_chars = 0
        
        full_reconstructed_text += f"\n--- PAGE {p} ---\n\n"
        
        for d in dets:
            t = d["type"]
            counts[t] = counts.get(t, 0) + 1
            txt = d.get("text", "")
            if txt:
                ocr_chars += len(txt)
                full_reconstructed_text += f"[{t}] (bbox: {d['bbox']}):\n{txt}\n\n"
                
        type_summary = ", ".join([f"{k} ({v})" for k, v in counts.items()])
        summary += f"| Page {p} | {len(dets)} | {type_summary if type_summary else 'None'} | {ocr_chars} chars |\n"
        
    return (
        summary,
        annotated_image_paths,
        all_results,
        full_reconstructed_text,
        json_path,
        zip_path
    )

theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    font=[gr.themes.GoogleFont("Outfit"), "sans-serif"]
)

custom_css = """
    .gradio-container {
        max-width: 1400px !important;
        margin: 0 auto !important;
        padding: 24px !important;
    }
    .header-container {
        background: linear-gradient(135deg, #1e1b4b 0%, #311042 100%);
        color: white;
        padding: 32px;
        border-radius: 16px;
        margin-bottom: 24px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
    }
    .header-container h1 {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0 0 12px 0;
        letter-spacing: -0.025em;
        background: linear-gradient(to right, #a5b4fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .header-container p {
        font-size: 1.1rem;
        opacity: 0.85;
        margin: 0;
    }
    .card {
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        padding: 16px;
        background-color: white;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    }
    .dark .card {
        border-color: #334155;
        background-color: #1e293b;
    }
    .footer {
        text-align: center;
        margin-top: 48px;
        font-size: 0.875rem;
        color: #64748b;
    }
"""

# Create Gradio Block interface
with gr.Blocks(
    title="PDF Document Layout Analysis & VLM OCR",
) as demo:

    # Header section
    gr.HTML("""
    <div class="header-container">
        <h1>📄 VLM PDF Layout Analysis & OCR Pipeline</h1>
        <p>A high-performance clean-architecture pipeline that integrates Vision-based Document Layout Analysis with Google Gemma-4-E2B-it VLM and CLIP classification for premium-grade document digitization.</p>
    </div>
    """)

    # Main Row
    with gr.Row():
        # Left column (Inputs & System Status)
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### 📥 Input Document")
                pdf_input = gr.File(label="Upload PDF File", file_types=[".pdf"], file_count="single")
            
            with gr.Group():
                gr.Markdown("### ⚙️ Pipeline Settings")
                zoom_slider = gr.Slider(minimum=1.0, maximum=4.0, value=2.0, step=0.5, label="Page Rendering Zoom (Resolution multiplier)")
                merge_slider = gr.Slider(minimum=10, maximum=200, value=80, step=5, label="Bounding Box Merge Threshold (pixels)")
                
                clip_checkbox = gr.Checkbox(label="Run CLIP Picture Classification (Photo vs Logo vs Chart)", value=True)
                ocr_checkbox = gr.Checkbox(label="Run Gemma VLM OCR (Transcribe all segments)", value=True)
            
            run_btn = gr.Button("🚀 Run Layout & OCR Pipeline", variant="primary", size="lg")
            
            # System status accordion
            with gr.Accordion("🖥️ System Info & Service Status", open=True):
                system_info_box = gr.Textbox(
                    value=get_system_info(),
                    lines=8,
                    label="Active Environment Info",
                    interactive=False
                )
                refresh_status_btn = gr.Button("🔄 Refresh Status", size="sm")
                refresh_status_btn.click(fn=get_system_info, outputs=system_info_box)

        # Right column (Outputs)
        with gr.Column(scale=2):
            with gr.Tabs() as tabs:
                with gr.Tab("🎨 Layout Overlays", id="overlay_tab"):
                    summary_box = gr.Markdown("### 📊 Status\nUpload a PDF and click run to inspect layout segments.")
                    page_gallery = gr.Gallery(
                        label="Annotated Page Overlays",
                        show_label=False,
                        columns=[1, 2],
                        rows=[2],
                        object_fit="contain",
                        height=600
                    )
                
                with gr.Tab("📝 Extracted Text (OCR)", id="ocr_tab"):
                    ocr_box = gr.Textbox(
                        label="Reconstructed Document Text",
                        placeholder="OCR transcriptions will appear here...",
                        lines=25,
                        interactive=False,
                        buttons=["copy"]
                    )
                
                with gr.Tab("🗄️ Structured JSON Data", id="json_tab"):
                    json_output = gr.JSON(label="Layout Results Database")
                
                with gr.Tab("💾 Download Results", id="download_tab"):
                    gr.Markdown("### 📥 Exports")
                    with gr.Row():
                        json_download = gr.File(label="Download layout_results.json")
                        zip_download = gr.File(label="Download Complete Results ZIP (Images + JSON)")

    # Footer
    gr.HTML("""
    <div class="footer">
        VLM PDF Document Layout Analysis Tool • Designed for High-Fidelity OCR & Document Extraction
    </div>
    """)

    # Interactive connection
    run_btn.click(
        fn=process_pdf,
        inputs=[pdf_input, zoom_slider, merge_slider, clip_checkbox, ocr_checkbox],
        outputs=[summary_box, page_gallery, json_output, ocr_box, json_download, zip_download],
        show_progress="full"
    )

if __name__ == "__main__":
    demo.queue()
    # Port 7862 to avoid conflicts with port 7860 in the submodule
    demo.launch(
        server_name="0.0.0.0",
        server_port=7862,
        share=False,
        theme=theme,
        css=custom_css
    )
