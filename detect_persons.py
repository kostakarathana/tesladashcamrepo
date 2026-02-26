#!/usr/bin/env python3
"""
Detect and extract unique persons from extracted frames using YOLOv8.
"""
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import hashlib
import re
from datetime import datetime

# Configuration
FRAMES_DIR = "frames"
PERSONS_DIR = "persons"
CONFIDENCE_THRESHOLD = 0.5
MIN_PERSON_SIZE = 50  # Minimum width/height in pixels to filter out tiny detections
SIMILARITY_THRESHOLD = 0.92  # Hash similarity threshold for duplicate detection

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

def is_similar(image, person_hashes, threshold=0.92):
    """Check if image is similar to any existing person."""
    img_hash = compute_image_hash(image)
    
    for existing_hash in person_hashes:
        distance = hamming_distance(img_hash, existing_hash)
        similarity = 1 - (distance / 64.0)
        if similarity >= threshold:
            return True
    
    return False

def detect_and_save_persons(model, frames_dir, persons_dir, confidence_threshold=0.5, min_size=50):
    """Process all frames and extract unique persons."""
    
    # Get all frame files
    frame_files = sorted(Path(frames_dir).glob("*.jpg"))
    print(f"Processing {len(frame_files)} frames...")
    
    person_count = 0
    person_hashes = []
    
    for i, frame_path in enumerate(frame_files, 1):
        if i % 100 == 0:
            print(f"[{i}/{len(frame_files)}] Processed {i} frames, found {person_count} unique persons so far...")
        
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
                # Check if it's a person (class 0 in COCO dataset)
                if int(box.cls[0]) == 0 and float(box.conf[0]) >= confidence_threshold:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Filter out tiny detections
                    width = x2 - x1
                    height = y2 - y1
                    if width < min_size or height < min_size:
                        continue
                    
                    # Extract person crop
                    person_crop = frame[y1:y2, x1:x2]
                    
                    # Check if this person is similar to existing ones
                    if not is_similar(person_crop, person_hashes, SIMILARITY_THRESHOLD):
                        # Save new unique person with timestamp in filename
                        person_filename = f"person_{person_count:04d}_{timestamp.replace(' ', '_').replace(':', '-')}.jpg"
                        person_path = os.path.join(persons_dir, person_filename)
                        cv2.imwrite(person_path, person_crop)
                        
                        # Store hash
                        person_hashes.append(compute_image_hash(person_crop))
                        person_count += 1
    
    return person_count

def main():
    """Main function."""
    print("Loading YOLOv8 model...")
    # Use YOLOv8n (nano) for speed, or yolov8s/m/l/x for better accuracy
    model = YOLO('yolov8n.pt')
    
    # Create persons directory
    os.makedirs(PERSONS_DIR, exist_ok=True)
    
    print(f"Detecting persons in frames from {FRAMES_DIR}/")
    print(f"Saving unique persons to {PERSONS_DIR}/")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Minimum person size: {MIN_PERSON_SIZE}px")
    print(f"Similarity threshold: {SIMILARITY_THRESHOLD}")
    print("-" * 60)
    
    total_persons = detect_and_save_persons(
        model, 
        FRAMES_DIR, 
        PERSONS_DIR, 
        CONFIDENCE_THRESHOLD,
        MIN_PERSON_SIZE
    )
    
    print("-" * 60)
    print(f"Complete! Found {total_persons} unique persons")
    print(f"Saved to {PERSONS_DIR}/")

if __name__ == "__main__":
    main()
