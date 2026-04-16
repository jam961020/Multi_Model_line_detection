"""
Parameter-independent environment feature extraction

Key principles:
- Fully independent of decision variables (edgeThresh, simThresh, etc.)
- Uses only intrinsic image properties
- Uses only fixed algorithm parameters
"""
import cv2
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm


def extract_parameter_independent_environment(image, roi=None):
    """
    Extract parameter-independent image environment features
    
    Args:
        image: BGR image
        roi: (x1, y1, x2, y2) or None (full image)
    
    Returns:
        env: {
            'brightness': float [0, 1],
            'contrast': float [0, 1],
            'edge_density': float [0, 1],
            'texture_complexity': float [0, 1],
            'blur_level': float [0, 1],
            'noise_level': float [0, 1]
        }
    """
    # Extract ROI
    if roi:
        x1, y1, x2, y2 = roi
        img = image[y1:y2, x1:x2]
    else:
        img = image
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Brightness
    # Further from midpoint (128) = harder
    brightness_mean = gray.mean()
    brightness_score = abs(brightness_mean - 128) / 128  # 0=ideal, 1=extreme
    
    # 2. Contrast
    # Lower = harder
    contrast_range = gray.max() - gray.min()
    contrast_score = 1.0 - (contrast_range / 255.0)  # 0=high contrast, 1=low contrast
    
    # 3. Edge Density
    # Fixed-parameter Canny (parameter-independent!)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.sum() / (edges.size * 255)
    # 적당한 밀도(0.1~0.3)가 Ideal range, 너무 많거나 적으면 어려움
    if edge_density < 0.1:
        edge_score = 1.0 - (edge_density / 0.1)  # Too few edges
    elif edge_density > 0.3:
        edge_score = (edge_density - 0.3) / 0.7  # Too many edges (noise)
    else:
        edge_score = 0.0  # Ideal range
    edge_score = np.clip(edge_score, 0.0, 1.0)
    
    # 4. Texture Complexity
    # Measured by Laplacian variance
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    texture_var = laplacian.var()
    # Higher = more complex = harder
    texture_score = np.clip(texture_var / 1000, 0.0, 1.0)
    
    # 5. Blur Level
    # Low Laplacian variance = blurry
    blur_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = 1.0 - np.clip(blur_variance / 500, 0.0, 1.0)
    
    # 6. Noise Level
    # Estimated from high-frequency ratio
    # Difference after Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = np.abs(gray.astype(float) - blurred.astype(float))
    noise_score = np.clip(noise.mean() / 50, 0.0, 1.0)

    # 7. Gradient Strength
    # Sobel gradient magnitude
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobelx**2 + sobely**2)
    gradient_strength = np.clip(gradient_mag.mean() / 100, 0.0, 1.0)

    # 8. Sharpness
    # Laplacian variance (higher = sharper)
    sharpness_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_score = np.clip(sharpness_var / 500, 0.0, 1.0)

    # 9. Local Contrast
    # Mean of local std within small windows
    kernel_size = 15
    local_mean = cv2.blur(gray.astype(float), (kernel_size, kernel_size))
    local_sq_mean = cv2.blur((gray.astype(float))**2, (kernel_size, kernel_size))
    local_var = local_sq_mean - local_mean**2
    local_std = np.sqrt(np.maximum(local_var, 0))
    local_contrast_score = np.clip(local_std.mean() / 50, 0.0, 1.0)

    env = {
        'brightness': float(brightness_score),
        'contrast': float(contrast_score),
        'edge_density': float(edge_score),
        'texture_complexity': float(texture_score),
        'blur_level': float(blur_score),
        'noise_level': float(noise_score),
        'gradient_strength': float(gradient_strength),
        'sharpness': float(sharpness_score),
        'local_contrast': float(local_contrast_score)
    }

    return env


def compute_difficulty_score(env, weights=None):
    """
    Compute overall difficulty from environment features
    
    Args:
        env: Environment dict
        weights: Weight dict (None = equal weights)
    
    Returns:
        difficulty: float [0, 1]
    """
    if weights is None:
        weights = {
            'brightness': 0.15,
            'contrast': 0.20,
            'edge_density': 0.20,
            'texture_complexity': 0.15,
            'blur_level': 0.15,
            'noise_level': 0.15
        }
    
    difficulty = sum(env[k] * weights[k] for k in weights.keys())
    return float(difficulty)


def batch_extract_environments(image_dir, output_file, yolo_detector=None):
    """
    Extract environment features for entire dataset
    
    Args:
        image_dir: Image directory
        output_file: Output JSON file
        yolo_detector: YOLO detector (for ROI-based extraction)
    """
    image_dir = Path(image_dir)
    images = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
    
    if not images:
        print(f"No images found in {image_dir}")
        return
    
    results = {}
    
    for img_path in tqdm(images, desc="Extracting environments"):
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            
            # Extract environment from full image
            env = extract_parameter_independent_environment(image, roi=None)
            
            # Compute difficulty score
            difficulty = compute_difficulty_score(env)
            env['difficulty'] = difficulty
            
            results[img_path.stem] = env
            
        except Exception as e:
            print(f"[ERROR] {img_path.name}: {e}")
            continue
    
    # Save
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nSaved to: {output_file}")
    
    # Statistics
    if results:
        difficulties = [data['difficulty'] for data in results.values()]
        brightnesses = [data['brightness'] for data in results.values()]
        contrasts = [data['contrast'] for data in results.values()]
        
        print(f"\n=== 환경 Statistics ({len(results)}장) ===")
        print(f"Overall difficulty: {min(difficulties):.3f} ~ {max(difficulties):.3f} (평균: {np.mean(difficulties):.3f})")
        print(f"Brightness issue:   {min(brightnesses):.3f} ~ {max(brightnesses):.3f} (평균: {np.mean(brightnesses):.3f})")
        print(f"Contrast issue:   {min(contrasts):.3f} ~ {max(contrasts):.3f} (평균: {np.mean(contrasts):.3f})")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Image directory")
    parser.add_argument("--output", default="environment_independent.json", help="Output file")
    args = parser.parse_args()
    
    batch_extract_environments(args.input_dir, args.output)
