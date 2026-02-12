# Deepfake Detector (Inference Only)

This project implements a deepfake video detection pipeline using a pretrained PyTorch model. It performs real inference only - no dummy/simulation modes are included.

## Project Structure

- `model/model_loader.py` – Load a pretrained (TorchScript or saved nn.Module) model for inference
- `face/face_detector.py` – Detect and crop faces using MTCNN (facenet-pytorch)
- `video/frame_extractor.py` – Read and sample frames from a video with OpenCV
- `inference/video_predictor.py` – Run per-frame inference and aggregate predictions
- `main.py` – CLI entrypoint

## Requirements

- Python 3.7+
- PyTorch
- TorchVision
- OpenCV
- Facenet-PyTorch (for MTCNN face detection)
- NumPy
- Pillow

## Installation

1. Create a Python virtual environment and activate it:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
```

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

For CPU-only PyTorch, install PyTorch separately first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --no-deps
```

## Usage

The program requires both a video file and a pretrained model file:

```bash
python -m deepfake_detector.main --video /path/to/video.mp4 --model /path/to/model.pth
```

### Arguments

- `--video` (required): Path to the input video file
- `--model` (required): Path to the pretrained model file (.pt or .pth)
- `--device`: Device to run inference on (cpu or cuda)
- `--frame-step`: Sample every N frames (default: 5)
- `--face-size`: Face crop size fed to the model (default: 224)
- `--threshold`: Threshold for FAKE vs REAL classification (default: 0.5)
- `--output-json`: Optional path to write JSON results

### Example

```bash
python -m deepfake_detector.main \
  --video ./videos/sample.mp4 \
  --model ./models/deepfake_detector.pth \
  --device cuda \
  --frame-step 3 \
  --output-json results.json
```

## Model Requirements

The model must be one of these formats:

1. TorchScript model (recommended for deployment)
2. Fully saved `nn.Module` object via `torch.save(model)`

Models containing only a `state_dict` are not supported as they require the exact model architecture definition.

## Output

The program outputs:
1. Final classification (REAL or FAKE)
2. Average fake probability score
3. Per-frame predictions
4. Optional JSON file with detailed results

## How It Works

1. **Frame Extraction**: The video is processed frame-by-frame, sampling every N frames (controlled by `--frame-step`)
2. **Face Detection**: MTCNN detects faces in each sampled frame
3. **Face Preprocessing**: Detected faces are cropped, resized, and normalized
4. **Inference**: Each face is passed through the pretrained model
5. **Aggregation**: Frame-level predictions are averaged to determine the final video classification

## Troubleshooting

- If you see `ModuleNotFoundError` for `facenet_pytorch`, ensure you installed requirements in the active environment.
- If the loader reports the file contains a `state_dict`, provide a scripted/full-saved model instead.
- For memory issues, try reducing `--face-size` or increasing `--frame-step`.

## License

This project is licensed under the MIT License.
