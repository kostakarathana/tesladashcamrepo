#!/usr/bin/env python3
"""
Detect and extract unique cars/vehicles from extracted frames using YOLOv8.
"""
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import re

# Configuration
FRAMES_DIR = "frames"
CARS_DIR = "cars"
CONFIDENCE_THRESHOLD = 0.5
MIN_CAR_SIZE = 50  # Minimum width/height in pixels to filter out tiny detections
SIMILARITY_THRESHOLD = 0.92  # Hash similarity threshold for duplicate detection

# COCO dataset vehicle classes
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck'
}

def extract_timestamp_from_filename(filename):
    """Extract timestamp from frame filename like '2025-12-07_15-03-06-back_frame_0000.jpg'."""
    # Pattern: YYYY-MM-DD_HH-MM-SS
    match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', filename)
    if match:
        timestamp_str = match.group(1)
        # Convert to readable format
        timestamp_str = timestamp_str.replace('_', ' ')
        return timestamp_str
    return "unknown"

def compute_image_hash(image):
    """Compute perceptual hash of an image for similarity comparison."""
    # Resize to 8x8 and convert to grayscale
    small = cv2.resize(image, (8, 8))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    
    # Compute average
    avg = gray.mean()
    
    # Create hash
    hash_val = 0
    for i in range(8):
        for j in range(8):
            if gray[i, j] > avg:
                hash_val |= 1 << (i * 8 + j)
    
    return hash_val

def hamming_distance(hash1, hash2):
    """Calculate hamming distance between two hashes."""
    x = hash1 ^ hash2
    set_bits = 0
    while x:
        set_bits += x & 1
        x >>= 1
    return set_bits

def is_similar(image, vehicle_hashes, threshold=0.92):
    """Check if image is similar to any existing vehicle."""
    img_hash = compute_image_hash(image)
    
    for existing_hash in vehicle_hashes:
        distance = hamming_distance(img_hash, existing_hash)
        similarity = 1 - (distance / 64.0)
        if similarity >= threshold:
            return True
    
    return False

def detect_and_save_cars(model, frames_dir, cars_dir, confidence_threshold=0.5, min_size=50):
    """Process all frames and extract unique cars/vehicles."""
    
    # Get all frame files
    frame_files = sorted(Path(frames_dir).glob("*.jpg"))
    print(f"Processing {len(frame_files)} frames...")
    
    car_count = 0
    car_hashes = []
    
    for i, frame_path in enumerate(frame_files, 1):
        if i % 100 == 0:
            print(f"[{i}/{len(frame_files)}] Processed {i} frames, found {car_count} unique vehicles so far...")
        
        # Extract timestamp from filename
        timestamp = extract_timestamp_from_filename(frame_path.name)
        
        # Read frame
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        
        # Run detection
        results = model(frame, verbose=False)
        
        # Process detections
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                
                # Check if it's a vehicle
                if class_id in VEHICLE_CLASSES and float(box.conf[0]) >= confidence_threshold:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Filter out tiny detections
                    width = x2 - x1
                    height = y2 - y1
                    if width < min_size or height < min_size:
                        continue
                    
                    # Extract vehicle crop
                    car_crop = frame[y1:y2, x1:x2]
                    
                    # Check if this vehicle is similar to existing ones
                    if not is_similar(car_crop, car_hashes, SIMILARITY_THRESHOLD):
                        # Save new unique vehicle with timestamp and type
                        vehicle_type = VEHICLE_CLASSES[class_id]
                        car_filename = f"vehicle_{car_count:04d}_{vehicle_type}_{timestamp.replace(' ', '_').replace(':', '-')}.jpg"
                        car_path = os.path.join(cars_dir, car_filename)
                        cv2.imwrite(car_path, car_crop)
                        
                        # Store hash
                        car_hashes.append(compute_image_hash(car_crop))
                        car_count += 1
    
    return car_count

def main():
    """Main function."""
    print("Loading YOLOv8 model...")
    # Use YOLOv8n (nano) for speed, or yolov8s/m/l/x for better accuracy
    model = YOLO('yolov8n.pt')
    
    # Create cars directory
    os.makedirs(CARS_DIR, exist_ok=True)
    
    print(f"Detecting vehicles in frames from {FRAMES_DIR}/")
    print(f"Saving unique vehicles to {CARS_DIR}/")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Minimum vehicle size: {MIN_CAR_SIZE}px")
    print(f"Similarity threshold: {SIMILARITY_THRESHOLD}")
    print(f"Vehicle types: {list(VEHICLE_CLASSES.values())}")
    print("-" * 60)
    
    total_cars = detect_and_save_cars(
        model, 
        FRAMES_DIR, 
        CARS_DIR, 
        CONFIDENCE_THRESHOLD,
        MIN_CAR_SIZE
    )
    
    print("-" * 60)
    print(f"Complete! Found {total_cars} unique vehicles")
    print(f"Saved to {CARS_DIR}/")

if __name__ == "__main__":
    main()
