# Metric Depth Processing Setup

## Installation with Pipenv

1. **Navigate to repository root:**
   ```bash
   cd /path/to/Depth-Anything
   ```

2. **Install pipenv if you don't have it:**
   ```bash
   pip install pipenv
   ```

3. **Install dependencies (from metric_depth directory):**
   ```bash
   cd metric_depth
   pipenv install
   cd ..
   ```

4. **Activate the environment:**
   ```bash
   cd metric_depth
   pipenv shell
   cd ..
   ```

## Download Required Models

You need both the base Depth Anything model AND the metric depth models:

### 1. Base Depth Anything Model (Required for initialization)

Download and save to `checkpoints/`:

```bash
# Create checkpoints directory if it doesn't exist
mkdir -p checkpoints
cd checkpoints

# Download base model (ViT-L)
wget https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints/depth_anything_vitl14.pth
```

### 2. Metric Depth Models

Download the pre-trained metric depth models and save them to `checkpoints/`:

- **Indoor model (NYUv2):** [depth_anything_metric_depth_indoor.pt](https://huggingface.co/spaces/LiheYoung/Depth-Anything/blob/main/checkpoints_metric_depth/depth_anything_metric_depth_indoor.pt)
- **Outdoor model (KITTI):** [depth_anything_metric_depth_outdoor.pt](https://huggingface.co/spaces/LiheYoung/Depth-Anything/blob/main/checkpoints_metric_depth/depth_anything_metric_depth_outdoor.pt)

```bash
# Download metric depth models (still in checkpoints/ directory)
wget https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints_metric_depth/depth_anything_metric_depth_indoor.pt
wget https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints_metric_depth/depth_anything_metric_depth_outdoor.pt

cd ..
```

## Usage

**Important:** Run from the repository root directory, not from `metric_depth/`

### Basic Usage (Indoor - outputs in meters):
```bash
cd metric_depth
pipenv run python ../batch_metric_depth.py --input-dir /path/to/images --model indoor
```

### Or if you're in pipenv shell:
```bash
cd metric_depth
pipenv shell
cd ..
python batch_metric_depth.py --input-dir /path/to/images --model indoor
```

### Outdoor scenes:
```bash
cd metric_depth
pipenv run python ../batch_metric_depth.py --input-dir /path/to/images --model outdoor
```

### With metric scale bar (shows actual meters):
```bash
cd metric_depth
pipenv run python ../batch_metric_depth.py --input-dir /path/to/images --model indoor --with-scale
```

### Save all information:
```bash
cd metric_depth  
pipenv run python ../batch_metric_depth.py --input-dir /path/to/images --model indoor --with-scale --save-stats --save-raw
```

### Custom checkpoint location:
```bash
pipenv run python batch_metric_depth.py --input-dir /path/to/images --model indoor --checkpoint /path/to/checkpoint.pt
```

## Output Files

- **`*_depth.png`**: Colored depth visualization (values in meters)
- **`*_depth_scale.png`**: Depth map with scale bar showing distances in meters (with `--with-scale`)
- **`*_depth_raw.npy`**: Raw depth values in meters as numpy arrays (with `--save-raw`)
- **`*_depth_stats.txt`**: Depth statistics in meters (with `--save-stats`)

## Depth Values

**The output depth values are in METERS:**
- Indoor model: Trained on NYUv2 dataset (indoor scenes, 0-10m range typically)
- Outdoor model: Trained on KITTI dataset (outdoor driving scenes, 0-80m range typically)

These are **absolute metric depths**, not relative values!

## Alternative: Without Pipenv

If you prefer the original conda approach:
```bash
cd metric_depth
conda env create -n depth_anything_metric --file environment.yml
conda activate depth_anything_metric
python ../batch_metric_depth.py --input-dir /path/to/images --model indoor
```
