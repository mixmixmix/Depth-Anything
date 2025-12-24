# Depth Anything - AI Coding Agent Instructions

## Project Overview

Depth Anything is a monocular depth estimation model trained on 1.5M labeled + 62M unlabeled images. The architecture uses a DINOv2 ViT encoder with a DPT (Dense Prediction Transformer) head for depth prediction.

**Three model sizes available:** `vits` (24.8M), `vitb` (97.5M), `vitl` (335.3M)

## Architecture & Key Components

### Core Depth Estimation (`depth_anything/`)
- **`dpt.py`**: Main model definition. `DepthAnything` class inherits from `DPT_DINOv2` and `PyTorchModelHubMixin`
  - Uses DINOv2 ViT encoder (loaded from `torchhub/facebookresearch_dinov2_main/` locally or HuggingFace)
  - `localhub=True` flag loads DINOv2 locally to avoid network issues
  - DPT head processes 4 intermediate ViT features with specific out_channels: `[256, 512, 1024, 1024]`
- **`blocks.py`**: DPT components - `FeatureFusionBlock`, `ResidualConvUnit`, scratch layers
- **`util/transform.py`**: Image preprocessing pipeline (resize to 518x518, normalize with ImageNet stats)

### Model Loading Pattern
```python
# Standard loading from HuggingFace Hub
depth_anything = DepthAnything.from_pretrained('LiheYoung/depth_anything_{encoder}14')

# Local loading (when offline)
depth_anything = DepthAnything(model_configs[encoder])
depth_anything.load_state_dict(torch.load(f'./checkpoints/depth_anything_{encoder}14.pth'))
```

### Metric Depth Training (`metric_depth/`)
- Based on **ZoeDepth** framework for converting relative → metric depth
- **Training**: Fine-tune Depth Anything encoder on NYUv2 (indoor) or KITTI (outdoor)
- **Entry point**: `train_mono.py` - uses ZoeDepth's training infrastructure
- **Base model**: `zoedepth/models/base_models/depth_anything.py` integrates Depth Anything into ZoeDepth
- **Separate conda environment**: Uses `environment.yml` (not `requirements.txt`)

### Extensions
- **ControlNet (`controlnet/`)**: Depth-conditioned image synthesis using Diffusers
- **Semantic Segmentation (`semseg/`)**: Fine-tune encoder for segmentation (requires MMSegmentation)
  - Achieves 86.2 mIoU (Cityscapes), 59.4 mIoU (ADE20K)
  - Integration: Move config files to mmseg's config dir, add `dinov2.py` to mmseg backbones

## Development Workflows

### Running Inference

**Images:**
```bash
python run.py --encoder vitl --img-path <path> --outdir <output>
# Options: --pred-only (depth only), --grayscale (no color map)
```

**Videos:**
```bash
python run_video.py --encoder vitl --video-path <path> --outdir <output>
```

**Gradio Demo:**
```bash
python app.py  # Launches local demo at http://localhost:7860
```

### Image Preprocessing Convention
```python
transform = Compose([
    Resize(width=518, height=518, keep_aspect_ratio=True, 
           ensure_multiple_of=14, resize_method='lower_bound',
           image_interpolation_method=cv2.INTER_CUBIC),
    NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    PrepareForNet(),  # Transposes to CHW format
])
```
**Critical**: Different from MiDaS preprocessing - always use `ensure_multiple_of=14` for ViT-14 patch size

### Post-Processing Pattern
```python
depth = depth_anything(image)  # Returns (B, H/14, W/14)
depth = F.interpolate(depth[None], (h, w), mode='bilinear', align_corners=False)[0, 0]
# Normalize to 0-255 for visualization
depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
depth_colored = cv2.applyColorMap(depth.astype(np.uint8), cv2.COLORMAP_INFERNO)
```

### Device Handling
Always check device availability: `DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'`

## Project-Specific Patterns

### File Organization
- **User images**: `assets/examples/` (images), `assets/examples_video/` (videos)
- **Checkpoints**: Download to project root or specify with `--pretrained_resource="local::./checkpoints/..."`
- **Output**: Default to `vis_depth/` (images), `vis_video_depth/` (videos)

### Model Configuration
```python
model_configs = {
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
}
```

### Batch Processing
Both `run.py` and `run_video.py` support:
- Single file: `--img-path image.jpg`
- Directory: `--img-path ./images/`
- Text file: `--img-path files.txt` (one path per line)

## Integration Notes

### HuggingFace Hub
- Uses `PyTorchModelHubMixin` for seamless `.from_pretrained()` loading
- Models: `LiheYoung/depth_anything_vits14`, `vitb14`, `vitl14`
- Can delete `huggingface_hub` import and mixin for offline-only usage

### Transformers Library
```python
from transformers import pipeline
pipe = pipeline(task="depth-estimation", model="LiheYoung/depth-anything-small-hf")
depth = pipe(image)["depth"]
```

### Video Processing
- Uses OpenCV's `VideoWriter` with `mp4v` codec
- Frame-by-frame processing with side-by-side visualization (original | depth)
- Maintains original frame rate and resolution

## Common Pitfalls

1. **DINOv2 Loading**: Set `localhub=True` in `DPT_DINOv2.__init__()` for offline usage
2. **Image Format**: Input must be RGB (not BGR) and normalized to [0, 1] before transform
3. **Output Resolution**: Model outputs at ~518x518 (depends on aspect ratio), always interpolate back to original size
4. **Multiple of 14**: All dimensions must be multiples of 14 due to ViT-14 patch size
5. **Metric Depth**: Different environment and codebase (`metric_depth/zoedepth/`) - use conda env, not pip

## Testing & Validation

- No formal test suite in repository
- Validate on example images in `assets/examples/`
- For metric depth: Use `evaluate.py` with datasets (NYUv2, KITTI, etc.)

## Dependencies

- **Core**: `torch`, `torchvision`, `opencv-python`, `huggingface_hub`
- **Demo**: `gradio==4.14.0`, `gradio_imageslider`
- **Metric depth**: Separate conda environment with ZoeDepth dependencies

## Performance Notes

- V100 inference: 12ms (Small), 13ms (Base), 20ms (Large)
- A100 inference: 8ms (Small), 9ms (Base), 13ms (Large)
- TensorRT on RTX4090: 3ms (Small), 6ms (Base), 12ms (Large) - includes pre/post-processing
