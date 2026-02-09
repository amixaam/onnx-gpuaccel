import os
import sys
import cv2
import numpy as np
import onnxruntime as ort
import csv
import argparse
from pathlib import Path

os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"

def load_tags(csv_path):
    """Loads tags from the standard WD14 CSV format."""
    tags = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            tags.append(row[1])
    return tags

def get_input_dimensions(session):
    """Dynamically detects if the model expects NCHW or NHWC format."""
    input_info = session.get_inputs()[0]
    shape = input_info.shape
    if isinstance(shape[0], str) or shape[0] < 0:
        shape = list(shape)
        shape[0] = 1
    
    format_type = "NHWC" if shape[-1] == 3 else "NCHW"
    height = shape[1] if format_type == "NHWC" else shape[2]
    return shape, format_type, height

def preprocess_image(image_path, target_shape, format_type):
    """Reads and prepares the image for the model."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 

    h, w = target_shape[1:3] if format_type == "NHWC" else target_shape[2:4]
    
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    
    img = img.astype(np.float32)
    
    if format_type == "NCHW":
        img = np.transpose(img, (2, 0, 1)) # HWC -> CHW

    img = np.expand_dims(img, axis=0)
    return img

def main():
    parser = argparse.ArgumentParser(description="Simple ONNX Image Tagger for RX 6600M")
    parser.add_argument("--model", required=True, help="Path to model.onnx")
    parser.add_argument("--tags", required=True, help="Path to selected_tags.csv")
    parser.add_argument("--dir", required=True, help="Directory containing images")
    parser.add_argument("--threshold", type=float, default=0.35, help="Confidence threshold")
    args = parser.parse_args()

    # --- Session Options for MIGraphX on RX 6600M ---
    # These options are critical for performance on RDNA 2.
    sess_options = ort.SessionOptions()

    providers = [
        ('MIGraphXExecutionProvider', {
            'device_id': 0,
            'migraphx_fp16_enable': True,
            'migraphx_exhaustive_tune': True
        }),
        'CPUExecutionProvider'
    ]

    print(f"Loading Model: {args.model}...")
    try:
        session = ort.InferenceSession(args.model, sess_options, providers=providers)
    except Exception as e:
        print(f"Error initializing session: {e}")
        sys.exit(1)

    active_providers = session.get_providers()
    print(f"Active Provider: {active_providers[0]}")
    if 'MIGraphXExecutionProvider' not in active_providers:
        print("WARNING: MIGraphX not detected. Running in fallback mode.")
    else:
        print("SUCCESS: Running on AMD GPU via MIGraphX.")

    input_name = session.get_inputs()[0].name
    target_shape, format_type, size = get_input_dimensions(session)
    tags = load_tags(args.tags)

    print(f"Model Input: {format_type} {target_shape}")

    image_dir = Path(args.dir)
    supported_exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    
    for img_file in image_dir.iterdir():
        if img_file.suffix.lower() not in supported_exts:
            continue

        input_data = preprocess_image(img_file, target_shape, format_type)
        if input_data is None:
            continue

        preds = session.run(None, {input_name: input_data})[0][0]

        found_tags = []
        for i, probability in enumerate(preds):
            if probability > args.threshold:
                if i < len(tags):
                    found_tags.append((tags[i], probability))

        found_tags.sort(key=lambda x: x[1], reverse=True)

        print(f"\nImage: {img_file.name}")
        print(f"Tags: {', '.join([f'{t[0]}({t[1]:.2f})' for t in found_tags])}")

if __name__ == "__main__":
    main()
