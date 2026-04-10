import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import os
from torchvision import transforms

def preprocess_ava_txt(raw_txt_path, output_csv_path):
    """
    Parses AVA.txt to calculate mean scores and normalized distributions.
    AVA format: index image_id rating1 rating2 ... rating10 tag1 tag2 semantic_id
    """
    print(f"Parsing {raw_txt_path}...")
    
    # AVA.txt is space-separated
    # Columns 2-11 are the rating counts for scores 1 through 10
    columns = ["index", "image_id"] + [f"count_{i}" for i in range(1, 11)] + ["tag1", "tag2", "challenge_id"]
    df = pd.read_csv(raw_txt_path, sep=' ', names=columns, index_col=False)
    
    # 1. Calculate Mean Score
    # Formula: sum(score * count) / sum(counts)
    counts = df[[f"count_{i}" for i in range(1, 11)]].values
    ratings = np.arange(1, 11)
    
    df['mean_score'] = np.sum(counts * ratings, axis=1) / np.sum(counts, axis=1)
    
    # 2. Calculate Normalized Distribution (for EMD Loss later)
    # This turns counts into probabilities that sum to 1
    row_sums = counts.sum(axis=1)[:, np.newaxis]
    dist_cols = [f"p_{i}" for i in range(1, 11)]
    df[dist_cols] = counts / row_sums
    
    # Keep only what we need
    final_df = df[["image_id", "mean_score"] + dist_cols]
    final_df.to_csv(output_csv_path, index=False)
    print(f"Cleaned metadata saved to {output_csv_path}")

class CompositionDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_id = str(self.data.iloc[idx]['image_id'])
        img_path = os.path.join(self.img_dir, f"{img_id}.jpg")
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            # Handle missing or corrupt images
            print(f"Error loading image {img_id}: {e}")
            return None

        # Get the 1-10 distribution as a tensor
        distribution = self.data.iloc[idx, 2:].values.astype('float32')
        mean_score = self.data.iloc[idx]['mean_score'].astype('float32')

        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(distribution), torch.tensor(mean_score)

if __name__ == "__main__":
    # This block allows you to test the parser independently
    # Usage: python src/data_loader.py
    RAW_PATH = "data/raw/AVA.txt"
    OUT_PATH = "data/metadata/cleaned_ava.csv"
    
    if os.path.exists(RAW_PATH):
        preprocess_ava_txt(RAW_PATH, OUT_PATH)
    else:
        print("Waiting for AVA.txt to be placed in data/raw/...")