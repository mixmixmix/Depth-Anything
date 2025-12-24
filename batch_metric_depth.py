import argparse
import cv2
import numpy as np
import os
import sys
import time
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# Add metric_depth to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'metric_depth'))

from zoedepth.models.builder import build_model
from zoedepth.utils.config import get_config


def create_depth_with_scale(depth_map, min_val, max_val, height, width, unit="meters"):
    """
    Create a depth visualization with a color scale bar on the right side.
    
    Args:
        depth_map: numpy array of depth values (H, W) in meters
        min_val: minimum depth value in meters
        max_val: maximum depth value in meters
        height: image height
        width: image width
        unit: measurement unit (default: "meters")
    
    Returns:
        Combined image with depth map and scale bar
    """
    # Normalize depth to 0-255 for visualization
    depth_normalized = ((depth_map - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
    
    # Create scale bar
    scale_width = 80
    scale_height = height
    scale_bar = np.zeros((scale_height, scale_width, 3), dtype=np.uint8)
    
    # Create gradient for scale
    for i in range(scale_height):
        value = int(255 * (1 - i / scale_height))
        scale_bar[i, 15:50, :] = cv2.applyColorMap(np.array([[value]], dtype=np.uint8), cv2.COLORMAP_INFERNO)[0, 0]
    
    # Add text labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.35
    font_thickness = 1
    
    # Add max value at top
    text_max = f"{max_val:.2f}m"
    cv2.putText(scale_bar, text_max, (5, 20), font, font_scale, (255, 255, 255), font_thickness)
    
    # Add min value at bottom
    text_min = f"{min_val:.2f}m"
    cv2.putText(scale_bar, text_min, (5, scale_height - 10), font, font_scale, (255, 255, 255), font_thickness)
    
    # Add middle value
    text_mid = f"{(max_val + min_val) / 2:.2f}m"
    cv2.putText(scale_bar, text_mid, (5, scale_height // 2), font, font_scale, (255, 255, 255), font_thickness)
    
    # Add quarter values
    text_q1 = f"{(max_val * 0.75 + min_val * 0.25):.2f}m"
    cv2.putText(scale_bar, text_q1, (5, scale_height // 4), font, font_scale, (255, 255, 255), font_thickness)
    
    text_q3 = f"{(max_val * 0.25 + min_val * 0.75):.2f}m"
    cv2.putText(scale_bar, text_q3, (5, 3 * scale_height // 4), font, font_scale, (255, 255, 255), font_thickness)
    
    # Add white separator
    separator = np.ones((height, 2, 3), dtype=np.uint8) * 255
    
    # Combine depth map with scale bar
    combined = cv2.hconcat([depth_colored, separator, scale_bar])
    
    return combined, depth_colored


def save_depth_info(filepath, min_val, max_val, mean_val, median_val, unit="meters"):
    """Save depth statistics to a text file."""
    with open(filepath, 'w') as f:
        f.write("Metric Depth Statistics\n")
        f.write("=" * 50 + "\n")
        f.write(f"Unit: {unit}\n")
        f.write(f"Minimum depth: {min_val:.4f} {unit}\n")
        f.write(f"Maximum depth: {max_val:.4f} {unit}\n")
        f.write(f"Mean depth: {mean_val:.4f} {unit}\n")
        f.write(f"Median depth: {median_val:.4f} {unit}\n")
        f.write(f"Range: {max_val - min_val:.4f} {unit}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch process images to generate METRIC depth maps (in meters)')
    parser.add_argument('--input-dir', type=str, required=True, help='Input directory containing images')
    parser.add_argument('--output-dir', type=str, default='./depth_results_metric', help='Output directory for depth maps')
    parser.add_argument('--model', type=str, default='indoor', choices=['indoor', 'outdoor'], 
                        help='Model type: indoor (NYUv2) or outdoor (KITTI)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint file (auto-detects if not provided)')
    parser.add_argument('--with-scale', action='store_true', 
                        help='Generate images with scale bar showing meters')
    parser.add_argument('--save-stats', action='store_true',
                        help='Save depth statistics to text files')
    parser.add_argument('--save-raw', action='store_true',
                        help='Save raw depth values as numpy array (.npy)')
    
    args = parser.parse_args()
    
    # Check if input directory exists
    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")
    
    # Determine checkpoint path
    if args.checkpoint is None:
        checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
        if args.model == 'indoor':
            args.checkpoint = os.path.join(checkpoint_dir, 'depth_anything_metric_depth_indoor.pt')
        else:
            args.checkpoint = os.path.join(checkpoint_dir, 'depth_anything_metric_depth_outdoor.pt')
    
    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"\nError: Checkpoint not found at: {args.checkpoint}")
        print("\nPlease download the metric depth models:")
        print("  Indoor: https://huggingface.co/spaces/LiheYoung/Depth-Anything/blob/main/checkpoints_metric_depth/depth_anything_metric_depth_indoor.pt")
        print("  Outdoor: https://huggingface.co/spaces/LiheYoung/Depth-Anything/blob/main/checkpoints_metric_depth/depth_anything_metric_depth_outdoor.pt")
        print(f"\nSave to: {checkpoint_dir}/")
        exit(1)
    
    # Load model
    print(f"Loading Metric Depth Anything model ({args.model})...")
    print(f"Checkpoint: {args.checkpoint}")
    
    config = get_config("zoedepth", "eval", "nyu" if args.model == "indoor" else "kitti")
    config.pretrained_resource = f"local::{args.checkpoint}"
    
    model = build_model(config).to(DEVICE).eval()
    print("Model loaded successfully!")
    
    # Get list of image files
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    filenames = []
    for filename in os.listdir(args.input_dir):
        if os.path.splitext(filename.lower())[1] in valid_extensions:
            filenames.append(os.path.join(args.input_dir, filename))
    
    filenames.sort()
    
    if not filenames:
        print(f"No image files found in '{args.input_dir}'")
        exit(1)
    
    print(f"Found {len(filenames)} images to process\n")
    
    # Warm up the model
    print("Warming up model...")
    dummy_input = torch.randn(1, 3, 384, 512).to(DEVICE)
    with torch.no_grad():
        _ = model(dummy_input)
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    print("Model ready!\n")
    
    # Process each image with timing
    total_inference_time = 0
    num_processed = 0
    
    for filename in tqdm(filenames, desc="Processing images"):
        try:
            # Read image
            image = Image.open(filename).convert('RGB')
            original_size = image.size  # (width, height)
            
            # Convert to numpy for OpenCV operations later
            image_np = np.array(image)
            h, w = image_np.shape[:2]
            
            # Time the inference
            if DEVICE == 'cuda':
                torch.cuda.synchronize()
            start_time = time.time()
            
            with torch.no_grad():
                # Model expects PIL image and returns metric depth in meters
                depth = model.infer_pil(image)
            
            if DEVICE == 'cuda':
                torch.cuda.synchronize()
            inference_time = time.time() - start_time
            total_inference_time += inference_time
            num_processed += 1
            
            # depth is already a numpy array in meters
            if len(depth.shape) == 3:
                depth = depth.squeeze()
            
            # Resize depth to match original image size if needed
            if depth.shape[0] != h or depth.shape[1] != w:
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # Get depth statistics in meters
            min_depth = depth.min()
            max_depth = depth.max()
            mean_depth = depth.mean()
            median_depth = np.median(depth)
            
            # Generate output filename
            base_name = os.path.splitext(os.path.basename(filename))[0]
            
            # Save raw depth as numpy array if requested
            if args.save_raw:
                raw_output_path = os.path.join(args.output_dir, f"{base_name}_depth_raw.npy")
                np.save(raw_output_path, depth)
            
            # Create colored depth map (always needed)
            depth_normalized = ((depth - min_depth) / (max_depth - min_depth) * 255.0).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
            
            # Save regular depth map
            depth_output_path = os.path.join(args.output_dir, f"{base_name}_depth.png")
            cv2.imwrite(depth_output_path, depth_colored)
            
            # Create and save visualization with scale if requested
            if args.with_scale:
                depth_with_scale, _ = create_depth_with_scale(depth, min_depth, max_depth, h, w, unit="meters")
                scale_output_path = os.path.join(args.output_dir, f"{base_name}_depth_scale.png")
                cv2.imwrite(scale_output_path, depth_with_scale)
            
            # Save statistics if requested
            if args.save_stats:
                stats_path = os.path.join(args.output_dir, f"{base_name}_depth_stats.txt")
                save_depth_info(stats_path, min_depth, max_depth, mean_depth, median_depth, unit="meters")
        
        except Exception as e:
            print(f"\nError processing {filename}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n✓ Processing complete! Output saved to: {args.output_dir}")
    
    # Print performance statistics
    if num_processed > 0:
        avg_inference_time = total_inference_time / num_processed
        fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0
        print(f"\n{'='*60}")
        print(f"Performance Statistics:")
        print(f"{'='*60}")
        print(f"  Images processed: {num_processed}")
        print(f"  Average inference time: {avg_inference_time*1000:.2f} ms per image")
        print(f"  Frame rate: {fps:.2f} FPS")
        print(f"  Total inference time: {total_inference_time:.2f} seconds")
        print(f"{'='*60}")
    
    print(f"\nOutput files (depths in METERS):")
    print(f"  - *_depth.png: Colored depth maps")
    if args.with_scale:
        print(f"  - *_depth_scale.png: Depth maps with metric scale bar (meters)")
    if args.save_raw:
        print(f"  - *_depth_raw.npy: Raw depth values in meters (numpy arrays)")
    if args.save_stats:
        print(f"  - *_depth_stats.txt: Depth statistics in meters")
