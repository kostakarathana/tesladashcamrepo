#!/usr/bin/env python3
"""
Extract frames from Tesla dashcam videos at 2 fps (every 0.5 seconds).
"""
import os
import cv2
from pathlib import Path

# Configuration
VIDEO_DIR = "tesla_camera_videos"
OUTPUT_DIR = "frames"
FPS = 2  # Extract 2 frames per second

def extract_frames_from_video(video_path, output_dir, fps=2):
    """Extract frames from a single video at specified fps."""
    video_name = Path(video_path).stem
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return 0
    
    # Get video properties
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if video_fps == 0:
        print(f"Warning: Could not get FPS for {video_path}")
        cap.release()
        return 0
    
    # Calculate frame interval
    frame_interval = int(video_fps / fps)
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save frame at the specified interval
        if frame_count % frame_interval == 0:
            output_path = os.path.join(output_dir, f"{video_name}_frame_{saved_count:04d}.jpg")
            cv2.imwrite(output_path, frame)
            saved_count += 1
        
        frame_count += 1
    
    cap.release()
    return saved_count

def main():
    """Main function to process all videos."""
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get all video files
    video_files = []
    for ext in ['*.mp4', '*.MP4']:
        video_files.extend(Path(VIDEO_DIR).glob(ext))
    
    video_files = sorted(video_files)
    
    print(f"Found {len(video_files)} video files")
    print(f"Extracting frames at {FPS} fps to {OUTPUT_DIR}/")
    print("-" * 60)
    
    total_frames = 0
    for i, video_path in enumerate(video_files, 1):
        print(f"[{i}/{len(video_files)}] Processing {video_path.name}...", end=" ")
        saved = extract_frames_from_video(str(video_path), OUTPUT_DIR, FPS)
        total_frames += saved
        print(f"{saved} frames extracted")
    
    print("-" * 60)
    print(f"Complete! Total frames extracted: {total_frames}")

if __name__ == "__main__":
    main()
