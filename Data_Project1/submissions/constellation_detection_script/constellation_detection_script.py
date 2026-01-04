#!/usr/bin/env python3
"""
Student Template for Constellation Classification with Random Simulation

REQUIREMENTS:
1. Command line: python constellation_detection_script.py <root_folder> [target_folder]
2. Output CSV: {script_name}_{folder_name}_results.csv saved in same directory as this script
3. CSV format: See specification below

"""

import pandas as pd
import argparse
import sys
import random
import os
import re
from pathlib import Path
from PIL import Image

import itertools
import cv2
import numpy as np
import os
import re
# import matplotlib.pyplot as plt

def natural_sort_key(folder_path):
    """
    Generate a sort key for natural (numeric) sorting of folder names.
    E.g., constellation_1, constellation_2, ..., constellation_10, constellation_11
    """
    folder_name = folder_path.name
    # Extract numbers from the folder name and convert to integers for proper sorting
    numbers = re.findall(r'\d+', folder_name)
    # Create a key that sorts alphabetic parts normally and numeric parts as integers
    parts = re.split(r'(\d+)', folder_name)
    key = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part)
    return key

def get_image_dimensions(image_path):
    """Get dimensions of an image file"""
    try:
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    except Exception as e:
        print(f"Warning: Could not read image {image_path}: {e}")
        return (1000, 1000)  # Default fallback dimensions

def get_constellation_names_from_patterns(patterns_path):
    """Extract constellation names from pattern files"""
    constellation_names = []
    if patterns_path.exists():
        for pattern_file in patterns_path.iterdir():
            if pattern_file.is_file() and pattern_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                # Remove '_pattern' suffix and file extension
                name = pattern_file.stem
                if name.endswith('_pattern'):
                    name = name[:-8]  # Remove '_pattern'
                constellation_names.append(name.lower())
    
    # Add some default constellation names if none found
    if not constellation_names:
        constellation_names = [
            'orion', 'bootes', 'cassiopeia', 'ursa-major', 'ursa-minor',
            'corona-australis', 'leo', 'virgo', 'scorpius', 'unknown'
        ]
    
    return constellation_names

def find_sky_image(constellation_folder):
    """Find the sky image in a constellation folder (not in patches subfolder)"""
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.tif'}
    
    for file in constellation_folder.iterdir():
        if file.is_file() and file.suffix.lower() in image_extensions:
            # Make sure it's not in the patches subfolder
            if file.parent.name != 'patches':
                return file
    
    return None

def get_patch_files(patches_folder):
    """Get all patch files from the patches folder"""
    if not patches_folder.exists():
        return []
    
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}
    patch_files = []
    
    for file in patches_folder.iterdir():
        if file.is_file() and file.suffix.lower() in image_extensions:
            patch_files.append(file)
    
    return sorted(patch_files, key=lambda x: x.name)

def process_constellation_data(root_folder, target_folder, verbose=True):
    """
    Main processing function - implement your constellation classification here
    
    Args:
        root_folder: Path to root data directory (contains patterns/, test/, etc.)
        target_folder: Folder to process ('test', 'validation', etc.)
        verbose: Whether to print detailed output (default: True)
    
    Returns:
        pandas.DataFrame: Results in required CSV format
    """
    
    root_path = Path(root_folder)
    target_path = root_path / target_folder
    patterns_path = root_path / "patterns"
    
    if verbose:
        print(f"Root folder: {root_path}")
        print(f"Target folder: {target_path}")
        print(f"Patterns folder: {patterns_path}")
    
    # Get constellation names from patterns
    constellation_names = get_constellation_names_from_patterns(patterns_path)
    if verbose:
        print(f"Available constellations: {constellation_names}")
    
    # Find constellation folders
    constellation_folders = [f for f in target_path.iterdir() 
                           if f.is_dir() and not f.name.startswith('.')]
    constellation_folders = sorted(constellation_folders, key=natural_sort_key)
    
    if verbose:
        print(f"Found {len(constellation_folders)} constellation folders")
    
    # Set random seed for reproducible results (optional)
    random.seed(42)
    
    all_results = []
    max_patches = 0  # Will be determined dynamically by scanning folders
    
    # First pass: determine maximum number of patches
    for constellation_folder in constellation_folders:
        patches_folder = constellation_folder / "patches"
        patch_files = get_patch_files(patches_folder)
        max_patches = max(max_patches, len(patch_files))
    
    if verbose:
        print(f"Maximum patches found in any folder: {max_patches}")
    

    ## ~~~ Function Definition Section ~~~

    # Template matching to match a patch image to a sky image
    def match_patch_to_sky(sky_img, patch_img, threshold=0.99):
        """Return (cx, cy) if matched else -1, with score."""
        res = cv2.matchTemplate(sky_img, patch_img, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= threshold:
            w, h = patch_img.shape
            cx, cy = max_loc[0] + w//2, max_loc[1] + h//2
            return f"({cx},{cy})", max_val
        else:
            return -1, max_val

    # Reuse pattern star extractor 
    def extract_pattern_stars(pattern_path):
        img = cv2.imread(pattern_path)  # color
        b, g, r = cv2.split(img)
        mask_white = (r > 200) & (g > 200) & (b > 200)
        mask_close = (np.abs(r-g) < 30) & (np.abs(r-b) < 30) & (np.abs(g-b) < 30)
        mask = (mask_white & mask_close).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        coords = []
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if 3 < area < 200:
                cx, cy = centroids[i]
                coords.append((int(cx), int(cy)))
        return coords

    # Normalization of the coordinates for a connected component (per set) 
    def normalize_coords(coords):
        if not coords:
            return []
        xs, ys = zip(*coords)
        xs, ys = np.array(xs), np.array(ys)
        min_x, max_x = xs.min(), xs.max()
        min_y, max_y = ys.min(), ys.max()
        norm_x = (xs - min_x) / max(1, (max_x - min_x))
        norm_y = (ys - min_y) / max(1, (max_y - min_y))
        return list(zip(norm_x, norm_y))

    # Compare subset vs pattern 
    def compare_subset_vs_pattern(patch_subset, pattern_coords, tol=0.1):
        norm_patch = normalize_coords(patch_subset)
        norm_pattern = normalize_coords(pattern_coords)

        matched = 0
        for (px, py) in norm_patch:
            dists = [np.linalg.norm(np.array([px,py]) - np.array([qx,qy])) for (qx,qy) in norm_pattern]
            if dists and min(dists) <= tol:
                matched += 1
        return matched / len(norm_pattern)

    # Search over all combinations in the patch with respect to the size of the pattern 
    def best_patch_subset(patch_coords, pattern_coords, tol=0.1, max_combos=5000, debug=False):
        m = len(patch_coords)
        n = len(pattern_coords)
        if n == 0 or m < n:
            return 0.0, []

        combos = itertools.combinations(patch_coords, n)
        best_score = -1
        best_subset = None

        for idx, subset in enumerate(combos):
            score = compare_subset_vs_pattern(subset, pattern_coords, tol)
            if score > best_score:
                best_score, best_subset = score, subset
            if idx >= max_combos:  # cap to avoid explosion
                break

        # if debug:
        #     print(f"[DEBUG] tested={min(idx+1, max_combos)} combos | best={best_score:.3f}")
        #     # Plot best alignment
        #     if best_subset:
        #         plt.figure(figsize=(5,5))
        #         xp, yp = zip(*normalize_coords(best_subset))
        #         plt.scatter(xp, yp, c="red", marker="x", label="best patch subset")
        #         xs, ys = zip(*normalize_coords(pattern_coords))
        #         plt.scatter(xs, ys, c="blue", marker="o", label="pattern")
        #         plt.legend()
        #         plt.title(f"Best subset score={best_score:.3f}")
        #         plt.show()

        return best_score, best_subset
    
    # ~~~ Function Definition Section End ~~~
    
    for i, constellation_folder in enumerate(constellation_folders, 1):
        folder_name = constellation_folder.name
        
        if verbose:
            print(f"\nProcessing folder {i}: {folder_name}")
        
        # Find sky image
        sky_image_path = find_sky_image(constellation_folder)
        if sky_image_path is None:
            if verbose:
                print(f"Warning: No sky image found in {constellation_folder}")
            image_width, image_height = 1000, 1000  # Default dimensions
        else:
            image_width, image_height = get_image_dimensions(sky_image_path)
            if verbose:
                print(f"Sky image: {sky_image_path.name} ({image_width}x{image_height})")
        
        # Get patches
        patches_folder = constellation_folder / "patches"
        patch_files = get_patch_files(patches_folder)
        
        if verbose:
            print(f"Found {len(patch_files)} patch files")
        
        # =================================================================
        # TEMPLATE MATCHING ALGORITHM
        # =================================================================
        # 1. Load and process the sky image
        # 2. For each patch, do template matching against the sky image
        # 3. Apply thresholding to determine if match is good enough
        # 4. Store coordinates (x,y) of best matches or (-1,-1) for no match
        #
        # EXPECTED OUTPUT FORMAT:
        # patch_results = {
        #     "patch_01.png": (x, y),     # Found at coordinates (x, y)
        #     "patch_02.png": (-1, -1),   # Not found / rejected
        #     "patch_03.png": (x2, y2),   # Found at coordinates (x2, y2)
        #     ...
        # }


        # Process each patch
        patch_results = {}

        if sky_image_path:
            sky_img_gray = cv2.imread(str(sky_image_path), cv2.IMREAD_GRAYSCALE)
            if sky_img_gray is None:
                 if verbose:
                    print(f"Warning: Could not read sky image {sky_image_path.name}. All patches marked as NOT FOUND.")
            else:
                if verbose:
                    print(f"Sky image: {sky_image_path.name} ({sky_img_gray.shape[1]}x{sky_img_gray.shape[0]})")
        
        for patch_file in patch_files:
            # TEMPLATE MATCHING:
            if not sky_image_path or sky_img_gray is None:
                patch_results[patch_file.name] = (-1, -1)
                continue

            patch_img_gray = cv2.imread(str(patch_file), cv2.IMREAD_GRAYSCALE)
            if patch_img_gray is None:
                if verbose:
                    print(f"{patch_file.name}: Unreadable, marked as NOT FOUND.")
                patch_results[patch_file.name] = (-1, -1)
                continue

            # Perform template matching
            coord, score = match_patch_to_sky(sky_img_gray, patch_img_gray, threshold=0.99)
            
            if coord != -1:
                # Parse string "(x,y)" into a tuple of integers
                x, y = map(int, coord.strip("()").split(","))
                patch_results[patch_file.name] = (x, y)
                if verbose:
                    print(f"{patch_file.name}: found at ({x}, {y}) with a score of {score:.3f}")
            else:
                patch_results[patch_file.name] = (-1, -1)
                if verbose:
                    print(f"{patch_file.name}: not found (score {score:.3f})")
        
        # =================================================================
        # CONSTELLATION CLASSIFICATION
        # =================================================================
        # 1. Analyze the found patch positions
        # 2. Compare against known constellation patterns from patterns/ folder
        # 3. Use pattern matching, geometric analysis, or ML to classify
        # 4. Return the best matching constellation name (lowercase)
        
        pattern_star_counts = {}
        for pattern_file in patterns_path.iterdir():
            if pattern_file.is_file() and pattern_file.name.endswith("_pattern.png"):
                patt_name = pattern_file.name.replace("_pattern.png", "")
                patt_coords = extract_pattern_stars(pattern_file)
                pattern_star_counts[patt_name] = len(patt_coords)

         # Extract valid coordinates from template matching results
        found_patch_coords = [coords for coords in patch_results.values() if coords != (-1, -1)]
        
        best_overall_score = -1
        constellation_prediction = "unknown"  # default "unknown" if no match is found
        
        if found_patch_coords:
            # Iterate through all known patterns
            patterns_with_counts = []
            for pattern_file in patterns_path.iterdir():
                if pattern_file.is_file() and pattern_file.name.endswith("_pattern.png"):
                    patt_coords = extract_pattern_stars(pattern_file)
                    patterns_with_counts.append((len(patt_coords), pattern_file, patt_coords))
            
            # sort by descending number of stars
            patterns_with_counts.sort(key=lambda x: x[0], reverse=True)
            
            for star_count, pattern_file, patt_coords in patterns_with_counts:
                patt_name = pattern_file.name.replace("_pattern.png", "")
                if not patt_coords:
                    continue
                score, _ = best_patch_subset(found_patch_coords, patt_coords, tol=0.01, max_combos=5000)
                if score > best_overall_score:
                    best_overall_score = score
                    constellation_prediction = patt_name

        # =================================================================
        # END OF ALGORITHM SECTIONS 
        # =================================================================
        # The following code handles CSV formatting and output
        
        if verbose:
            print(f"Constellation prediction: {constellation_prediction}")
        
        # Store results
        result_row = {
            "S.no": i,
            "Folder No.": folder_name,
            "patch_results": patch_results,
            "Constellation prediction": constellation_prediction
        }
        all_results.append(result_row)
    
    # Format results for CSV output with proper padding
    for result in all_results:
        patch_results = result.pop("patch_results")
        sorted_patches = sorted(patch_results.items(), key=lambda x: x[0])
        
        # Add patch columns (patch 1, patch 2, ..., patch max_patches)
        for patch_idx in range(1, max_patches + 1):
            col_name = f"patch {patch_idx}"
            
            if patch_idx <= len(sorted_patches):
                patch_name, (x, y) = sorted_patches[patch_idx - 1]
                if x == -1 and y == -1:
                    result[col_name] = "-1"
                else:
                    result[col_name] = f"({x},{y})"
            else:
                # Padding with -1 for folders with fewer patches
                result[col_name] = "-1"
    
    # Create DataFrame with proper column order
    df = pd.DataFrame(all_results)
    
    # Ensure correct column order
    base_cols = ["S.no", "Folder No."]
    patch_cols = [f"patch {i}" for i in range(1, max_patches + 1)]
    final_cols = base_cols + patch_cols + ["Constellation prediction"]
    
    df = df.reindex(columns=final_cols)
    
    if verbose:
        print(f"\nFinal results shape: {df.shape}")
        print("Sample output:")
        print(df.head())
    
    return df

def main():
    parser = argparse.ArgumentParser(description="Constellation Classification Assignment")
    parser.add_argument("root_folder", help="Root folder containing data and patterns")
    parser.add_argument("target_folder", nargs='?', default="test", 
                       help="Target folder to process (default: 'test')")
    
    args = parser.parse_args()
    
    try:
        # Validate paths
        root_path = Path(args.root_folder)
        if not root_path.exists():
            raise FileNotFoundError(f"Root folder not found: {root_path}")
        
        target_path = root_path / args.target_folder
        if not target_path.exists():
            raise FileNotFoundError(f"Target folder not found: {target_path}")
        
        # Process the data (always verbose)
        results_df = process_constellation_data(
            args.root_folder,
            args.target_folder,
            verbose=True
        )
        
        # Save results in the same directory as this script
        script_dir = Path(__file__).parent
        script_name = Path(__file__).stem  # Get filename without extension (the netid)
        output_file = script_dir / f"{script_name}_{args.target_folder}_results.csv"
        results_df.to_csv(output_file, index=False)
        
        print(f"Results saved to: {output_file}")
        print(f"Output file will be: {script_name}_{args.target_folder}_results.csv")
        print(f"Output file size: {output_file.stat().st_size} bytes")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()


# ==============================================================================
# INPUT/OUTPUT SPECIFICATION
# ==============================================================================

"""
INPUT STRUCTURE:
root_folder/
├── test/                    # Your target folder (or validation/, etc.)
│   ├── constellation_1/
│   │   ├── [sky_image]      # Image file
│   │   └── patches/         # Subfolder with patch templates
│   │       ├── patch_01.png
│   │       ├── patch_02.png
│   │       └── ...
│   ├── constellation_2/
│   │   └── ...
│   └── ...
├── patterns/                # Reference constellation patterns
│   ├── constellation_name_pattern.png
│   └── ...
└── submissions/constellation_detection_script/       # Your script location
    └── constellation_detection_script.py

REQUIRED OUTPUT CSV FORMAT:
- Filename: {script_name}_{folder_name}_results.csv (e.g., constellation_detection_script_test_results.csv)
- Location: Same directory as your script
- Columns: S.no, Folder No., patch 1, patch 2, ..., patch N, Constellation prediction

EXAMPLE OUTPUT:
S.no,Folder No.,patch 1,patch 2,patch 3,patch 4,...,patch N,Constellation prediction
1,constellation_1,(3055,6543),(3895,4611),(4463,4661),-1,...,-1,bootes
2,constellation_2,-1,(2456,3789),-1,-1,...,-1,orion
3,constellation_3,-1,-1,-1,-1,...,-1,unknown

(Note: N = maximum number of patches found across all folders)

COORDINATE FORMAT:
- Successful match: (x,y) - center coordinates of matched patch
- No match/rejected: -1
- Number of patch columns: Dynamically determined by folder with most patches

CONSTELLATION NAMES:
- Lowercase format (e.g., 'bootes', 'orion', 'corona-australis')
- Extract from pattern filenames (remove '_pattern' suffix)

USAGE:
python constellation_detection_script.py /path/to/Data_Project1 test
python constellation_detection_script.py /path/to/Data_Project1 validation
python constellation_detection_script.py /path/to/Data_Project1  # defaults to 'test' folder

"""