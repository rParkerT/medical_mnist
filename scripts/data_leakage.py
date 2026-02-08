from PIL import Image
import imagehash
from pathlib import Path


# --- CONFIGURATION ---
BASE_DIR = Path('./data/medical-mnist')
TRAIN_DIR = BASE_DIR / "train"
VAL_DIR = BASE_DIR / "val"
TEST_DIR = BASE_DIR / "test"

# 0 = identical, 2 = very similar, 5 = loose match
THRESHOLD = 3 

def get_hashes_from_dir(directory):
    """Indexes all hashes in a directory into a dictionary mapping hash -> path."""
    hash_map = {}
    print(f"[INFO] Indexing hashes in: {directory}")
    
    # Get all .jpeg files (adjust extension if needed)
    image_paths = list(directory.rglob("*.jpeg"))
    
    for img_path in image_paths:
        try:
            with Image.open(img_path) as img:
                h = imagehash.dhash(img)
                hash_map[h] = img_path
        except Exception as e:
            print(f"[ERROR] Could not hash {img_path}: {e}")
            
    return hash_map


def check_and_clean(target_dir, reference_maps, threshold):
    """
    Checks images in target_dir against multiple reference maps.
    If a match is found within threshold, the file is unlinked.
    """
    removed_count = 0
    # Convert reference keys to lists once for faster iteration in the near-match check
    ref_keys = [list(m.keys()) for m in reference_maps]
    
    target_files = list(target_dir.rglob("*.jpeg"))
    print(f"[INFO] Auditing {target_dir.name} ({len(target_files)} images)...")

    for img_path in target_files:
        try:
            with Image.open(img_path) as img:
                curr_hash = imagehash.dhash(img)

            is_leaked = False
            
            # Check against each reference map (e.g., Train, then Val)
            for i, r_map in enumerate(reference_maps):
                # 1. Fast exact check
                if curr_hash in r_map:
                    is_leaked = True
                    break
                
                # 2. Threshold check (only if not exact match)
                for r_hash in ref_keys[i]:
                    if curr_hash - r_hash <= threshold:
                        is_leaked = True
                        break
                if is_leaked: break

            if is_leaked:
                img_path.unlink()
                removed_count += 1
                
        except Exception:
            continue
            
    return removed_count


def print_stats(directory):
    """Prints the number of images remaining in each class."""
    print(f"\n--- Statistics for {directory.name} ---")
    total = 0
    for class_dir in sorted(directory.iterdir()):
        if class_dir.is_dir():
            count = len(list(class_dir.glob("*.jpeg")))
            print(f"  {class_dir.name}: {count}")
            total += count
    print(f"Total images: {total}")


def clean_data():
    # 1. Index the "Master" Train set
    train_map = get_hashes_from_dir(TRAIN_DIR)
    
    # 2. Clean Validation against Train
    # We pass [train_map] as the reference
    val_removed = check_and_clean(VAL_DIR, [train_map], THRESHOLD)
    print(f"[RESULT] Removed {val_removed} leaked images from Validation set.")
    
    # 3. Index the (now clean) Validation set to check against Test
    val_map = get_hashes_from_dir(VAL_DIR)
    
    # 4. Clean Test against BOTH Train and Validation
    # We pass [train_map, val_map] as the references
    test_removed = check_and_clean(TEST_DIR, [train_map, val_map], THRESHOLD)
    print(f"[RESULT] Removed {test_removed} leaked images from Test set.")
    
    # 5. Final Dataset Integrity Check
    print("\n" + "="*30)
    print("FINAL DATASET AUDIT")
    print("="*30)
    print_stats(TRAIN_DIR)
    print_stats(VAL_DIR)
    print_stats(TEST_DIR)


