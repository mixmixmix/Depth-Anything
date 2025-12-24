import argparse
import cv2
import numpy as np
import os
import time
import torch
import torch.nn.functional as F
from torchvision.transforms import Compose
from tqdm import tqdm
from scipy import stats

from depth_anything.dpt import DepthAnything
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet


def create_depth_with_scale(depth_map, min_val, max_val, height, width):
    """
    Create a depth visualization with a color scale bar on the right side.
    
    Args:
        depth_map: numpy array of depth values (H, W)
        min_val: minimum depth value
        max_val: maximum depth value
        height: image height
        width: image width
    
    Returns:
        Combined image with depth map and scale bar
    """
    # Normalize depth to 0-255 for visualization
    depth_normalized = ((depth_map - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
    
    # Create scale bar
    scale_width = 60
    scale_height = height
    scale_bar = np.zeros((scale_height, scale_width, 3), dtype=np.uint8)
    
    # Create gradient for scale
    for i in range(scale_height):
        value = int(255 * (1 - i / scale_height))
        scale_bar[i, 10:40, :] = cv2.applyColorMap(np.array([[value]], dtype=np.uint8), cv2.COLORMAP_INFERNO)[0, 0]
    
    # Add text labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    font_thickness = 1
    
    # Add max value at top
    text_max = f"{max_val:.2f}"
    cv2.putText(scale_bar, text_max, (5, 20), font, font_scale, (255, 255, 255), font_thickness)
    
    # Add min value at bottom
    text_min = f"{min_val:.2f}"
    cv2.putText(scale_bar, text_min, (5, scale_height - 10), font, font_scale, (255, 255, 255), font_thickness)
    
    # Add middle value
    text_mid = f"{(max_val + min_val) / 2:.2f}"
    cv2.putText(scale_bar, text_mid, (5, scale_height // 2), font, font_scale, (255, 255, 255), font_thickness)
    
    # Add white separator
    separator = np.ones((height, 2, 3), dtype=np.uint8) * 255
    
    # Combine depth map with scale bar
    combined = cv2.hconcat([depth_colored, separator, scale_bar])
    
    return combined, depth_colored


def estimate_ground_plane(depth, sample_ratio=0.1, bottom_ratio=0.3):
    """
    Estimate ground plane using RANSAC on bottom portion of image.
    
    Args:
        depth: depth map (H, W)
        sample_ratio: ratio of points to sample for RANSAC
        bottom_ratio: ratio of image height to consider as potential ground
    
    Returns:
        Ground plane mask (True for ground pixels)
    """
    h, w = depth.shape
    
    # Focus on bottom portion of image where ground typically is
    bottom_start = int(h * (1 - bottom_ratio))
    bottom_depth = depth[bottom_start:, :]
    
    # Create coordinate grid for bottom portion
    y_coords, x_coords = np.mgrid[bottom_start:h, 0:w]
    
    # Flatten arrays
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    z_flat = bottom_depth.flatten()
    
    # Remove invalid values
    valid_mask = np.isfinite(z_flat) & (z_flat > 0)
    x_valid = x_flat[valid_mask]
    y_valid = y_flat[valid_mask]
    z_valid = z_flat[valid_mask]
    
    if len(x_valid) < 100:
        return np.zeros(depth.shape, dtype=bool)
    
    # Sample points for RANSAC
    n_samples = max(1000, int(len(x_valid) * sample_ratio))
    if n_samples > len(x_valid):
        n_samples = len(x_valid)
    
    indices = np.random.choice(len(x_valid), n_samples, replace=False)
    x_sample = x_valid[indices]
    y_sample = y_valid[indices]
    z_sample = z_valid[indices]
    
    # Fit plane using least squares: z = ax + by + c
    # Create design matrix
    A = np.column_stack([x_sample, y_sample, np.ones(len(x_sample))])
    
    try:
        # Solve for plane coefficients
        coeffs, residuals, rank, s = np.linalg.lstsq(A, z_sample, rcond=None)
        a, b, c = coeffs
        
        # Calculate distance of all points to plane
        y_coords_full, x_coords_full = np.mgrid[0:h, 0:w]
        predicted_depth = a * x_coords_full + b * y_coords_full + c
        
        # Points close to predicted plane are ground
        distance_to_plane = np.abs(depth - predicted_depth)
        
        # Adaptive threshold based on depth variation
        threshold = np.std(distance_to_plane) * 0.5
        threshold = max(threshold, depth.std() * 0.1)
        
        # Ground mask: points close to plane and in lower part of image
        ground_mask = (distance_to_plane < threshold)
        
        # Additional constraint: ground should be in bottom 60% of image
        y_mask = np.zeros(depth.shape, dtype=bool)
        y_mask[int(h * 0.4):, :] = True
        ground_mask = ground_mask & y_mask
        
        # Morphological operations to clean up mask
        kernel = np.ones((5, 5), np.uint8)
        ground_mask = cv2.morphologyEx(ground_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        ground_mask = cv2.morphologyEx(ground_mask, cv2.MORPH_OPEN, kernel)
        
        return ground_mask.astype(bool)
    
    except np.linalg.LinAlgError:
        return np.zeros(depth.shape, dtype=bool)


def remove_ground_plane(depth, ground_mask):
    """
    Remove ground plane by setting ground pixels to maximum depth.
    
    Args:
        depth: depth map (H, W)
        ground_mask: boolean mask of ground pixels
    
    Returns:
        Depth map with ground removed
    """
    depth_no_ground = depth.copy()
    max_depth = depth.max()
    depth_no_ground[ground_mask] = max_depth
    return depth_no_ground


def save_depth_info(filepath, min_val, max_val, mean_val, median_val, ground_ratio=None):
    """Save depth statistics to a text file."""
    with open(filepath, 'w') as f:
        f.write("Depth Statistics\n")
        f.write("=" * 50 + "\n")
        f.write(f"Minimum depth: {min_val:.6f}\n")
        f.write(f"Maximum depth: {max_val:.6f}\n")
        f.write(f"Mean depth: {mean_val:.6f}\n")
        f.write(f"Median depth: {median_val:.6f}\n")
        f.write(f"Range: {max_val - min_val:.6f}\n")
        if ground_ratio is not None:
            f.write(f"Ground plane coverage: {ground_ratio*100:.2f}%\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch process images to generate depth maps with all outputs')
    parser.add_argument('--input-dir', type=str, required=True, help='Input directory containing images')
    parser.add_argument('--output-dir', type=str, default='./depth_output', help='Output directory for depth maps')
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl'], 
                        help='Model size to use')
    
    args = parser.parse_args()
    
    # Always enable all outputs
    args.with_scale = True
    args.save_stats = True
    args.save_raw = True
    args.remove_ground = True
    
    # Check if input directory exists
    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")
    
    # Load model
    print(f"Loading Depth Anything model (encoder: {args.encoder})...")
    depth_anything = DepthAnything.from_pretrained(f'LiheYoung/depth_anything_{args.encoder}14').to(DEVICE).eval()
    
    total_params = sum(param.numel() for param in depth_anything.parameters())
    print(f'Total parameters: {total_params / 1e6:.2f}M')
    
    # Setup transform
    transform = Compose([
        Resize(
            width=518,
            height=518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method='lower_bound',
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])
    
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
    
    # Warm up the model (first inference is often slower)
    print("Warming up model...")
    dummy_input = torch.randn(1, 3, 518, 518).to(DEVICE)
    with torch.no_grad():
        _ = depth_anything(dummy_input)
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    print("Model ready!\n")
    
    # Process each image with timing
    total_inference_time = 0
    num_processed = 0
    
    for filename in tqdm(filenames, desc="Processing images"):
        try:
            # Read image
            raw_image = cv2.imread(filename)
            if raw_image is None:
                print(f"\nWarning: Could not read {filename}, skipping...")
                continue
            
            image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
            h, w = image.shape[:2]
            
            # Transform and predict
            image_transformed = transform({'image': image})['image']
            image_tensor = torch.from_numpy(image_transformed).unsqueeze(0).to(DEVICE)
            
            # Time the inference
            if DEVICE == 'cuda':
                torch.cuda.synchronize()
            start_time = time.time()
            
            with torch.no_grad():
                depth = depth_anything(image_tensor)
            
            if DEVICE == 'cuda':
                torch.cuda.synchronize()
            inference_time = time.time() - start_time
            total_inference_time += inference_time
            num_processed += 1
            
            # Interpolate to original size
            depth = F.interpolate(depth[None], (h, w), mode='bilinear', align_corners=False)[0, 0]
            depth = depth.cpu().numpy()
            
            # Get depth statistics
            min_depth = depth.min()
            max_depth = depth.max()
            mean_depth = depth.mean()
            median_depth = np.median(depth)
            
            # Ground plane estimation and removal
            ground_mask = None
            ground_ratio = None
            if args.remove_ground:
                ground_mask = estimate_ground_plane(depth)
                ground_ratio = ground_mask.sum() / ground_mask.size
                depth_no_ground = remove_ground_plane(depth, ground_mask)
            
            # Generate output filename
            base_name = os.path.splitext(os.path.basename(filename))[0]
            
            # Save raw depth as 16-bit if requested
            if args.save_raw:
                # Normalize to 0-65535 range for 16-bit
                depth_16bit = ((depth - min_depth) / (max_depth - min_depth) * 65535.0).astype(np.uint16)
                raw_output_path = os.path.join(args.output_dir, f"{base_name}_depth_raw.png")
                cv2.imwrite(raw_output_path, depth_16bit)
            
            # Create and save visualizations
            if args.with_scale:
                # Create depth map with scale bar
                depth_with_scale, depth_colored = create_depth_with_scale(depth, min_depth, max_depth, h, w)
                scale_output_path = os.path.join(args.output_dir, f"{base_name}_depth_scale.png")
                cv2.imwrite(scale_output_path, depth_with_scale)
            
            # Always save the regular colored depth map
            if not args.with_scale:
                depth_normalized = ((depth - min_depth) / (max_depth - min_depth) * 255.0).astype(np.uint8)
                depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
            
            depth_output_path = os.path.join(args.output_dir, f"{base_name}_depth.png")
            cv2.imwrite(depth_output_path, depth_colored)
            
            # Save ground-removed version if requested
            if args.remove_ground and ground_mask is not None:
                # Visualize ground-removed depth
                depth_ng_normalized = ((depth_no_ground - min_depth) / (max_depth - min_depth) * 255.0).astype(np.uint8)
                depth_ng_colored = cv2.applyColorMap(depth_ng_normalized, cv2.COLORMAP_INFERNO)
                
                no_ground_output_path = os.path.join(args.output_dir, f"{base_name}_depth_no_ground.png")
                cv2.imwrite(no_ground_output_path, depth_ng_colored)
                
                # Save ground mask visualization
                ground_mask_vis = (ground_mask * 255).astype(np.uint8)
                ground_mask_colored = cv2.applyColorMap(ground_mask_vis, cv2.COLORMAP_JET)
                mask_output_path = os.path.join(args.output_dir, f"{base_name}_ground_mask.png")
                cv2.imwrite(mask_output_path, ground_mask_colored)
            
            # Save statistics if requested
            if args.save_stats:
                stats_path = os.path.join(args.output_dir, f"{base_name}_depth_stats.txt")
                save_depth_info(stats_path, min_depth, max_depth, mean_depth, median_depth, ground_ratio)
        
        except Exception as e:
            print(f"\nError processing {filename}: {str(e)}")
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
    
    print(f"\nOutput files:")
    print(f"  - *_depth.png: Colored depth maps (RELATIVE DEPTH - unitless)")
    if args.with_scale:
        print(f"  - *_depth_scale.png: Depth maps with scale bar (relative values)")
    if args.save_raw:
        print(f"  - *_depth_raw.png: Raw 16-bit depth values")
    if args.save_stats:
        print(f"  - *_depth_stats.txt: Depth statistics")
    if args.remove_ground:
        print(f"  - *_depth_no_ground.png: Depth with ground plane removed")
        print(f"  - *_ground_mask.png: Ground plane mask visualization")
