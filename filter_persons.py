#!/usr/bin/env python3
"""
Filter persons in the persons directory based on physical descriptions.
Uses CLIP (vision-language model) to match images with text descriptions.
"""
import os
import shutil
from pathlib import Path
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import numpy as np

# Configuration
PERSONS_DIR = "persons"
OUTPUT_DIR = "filtered_persons"
DESCRIPTION = "short male fat person"
NEGATIVE_DESCRIPTIONS = [
    "tall person",
    "thin person",
    "slim person",
    "female person",
    "woman"
]
THRESHOLD = 0.22  # Similarity threshold for matching

def load_clip_model():
    """Load CLIP model for image-text matching."""
    print("Loading CLIP model...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

def score_image(image_path, model, processor, target_description, negative_descriptions):
    """Score an image based on how well it matches the description."""
    try:
        image = Image.open(image_path).convert("RGB")
        
        # Prepare all descriptions
        all_descriptions = [target_description] + negative_descriptions
        
        # Process image and text
        inputs = processor(
            text=all_descriptions,
            images=image,
            return_tensors="pt",
            padding=True
        )
        
        # Get similarity scores
        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)
        
        # Score is the probability for the target description
        target_score = probs[0][0].item()
        
        return target_score
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return 0.0

def filter_persons(persons_dir, output_dir, description, negative_descriptions, threshold):
    """Filter persons matching the description."""
    
    # Load model
    model, processor = load_clip_model()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all person images
    person_files = sorted(Path(persons_dir).glob("*.jpg"))
    print(f"\nProcessing {len(person_files)} person images...")
    print(f"Looking for: {description}")
    print(f"Threshold: {threshold}")
    print("-" * 60)
    
    matches = []
    
    for i, person_path in enumerate(person_files, 1):
        if i % 50 == 0:
            print(f"[{i}/{len(person_files)}] Processed {i} images, found {len(matches)} matches so far...")
        
        score = score_image(person_path, model, processor, description, negative_descriptions)
        
        if score >= threshold:
            matches.append((person_path, score))
    
    # Sort matches by score (highest first)
    matches.sort(key=lambda x: x[1], reverse=True)
    
    # Copy matching images to output directory
    print("-" * 60)
    print(f"\nFound {len(matches)} matching persons")
    print("\nTop 10 matches:")
    
    for i, (person_path, score) in enumerate(matches[:10], 1):
        print(f"{i}. {person_path.name} (score: {score:.3f})")
    
    print(f"\nCopying {len(matches)} matching images to {output_dir}/")
    
    for person_path, score in matches:
        # Copy file with score in filename
        base_name = person_path.stem
        new_name = f"{base_name}_score_{score:.3f}.jpg"
        dest_path = os.path.join(output_dir, new_name)
        shutil.copy2(person_path, dest_path)
    
    return len(matches)

def main():
    """Main function."""
    total_matches = filter_persons(
        PERSONS_DIR,
        OUTPUT_DIR,
        DESCRIPTION,
        NEGATIVE_DESCRIPTIONS,
        THRESHOLD
    )
    
    print("-" * 60)
    print(f"Complete! {total_matches} persons matched the description")
    print(f"Results saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
