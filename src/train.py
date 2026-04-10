import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm  # For a nice progress bar
import os

# Import our custom modules
from data_loader import CompositionDataset
from model import CompositionModel
from loss import EMDLoss

def train():
    # 1. Hyperparameters
    BATCH_SIZE = 32
    EPOCHS = 10
    LR = 0.0001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # 2. Data Preparation
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Path check
    CSV_PATH = "data/metadata/cleaned_ava.csv"
    IMG_DIR = "data/raw/" # Ensure images are extracted here!
    
    if not os.path.exists(CSV_PATH):
        print("Error: cleaned_ava.csv not found. Run data_loader.py first!")
        return

    full_dataset = CompositionDataset(CSV_PATH, IMG_DIR, transform=transform)
    
    # Split into Train (80%) and Validation (20%)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 3. Model, Optimizer, and Loss
    model = CompositionModel().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = EMDLoss().to(DEVICE)

    # 4. The Training Loop
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        
        loop = tqdm(train_loader, leave=True)
        for batch_idx, (images, distributions, _) in enumerate(loop):
            images, distributions = images.to(DEVICE), distributions.to(DEVICE)

            # Forward pass
            outputs = model(images)
            loss = criterion(distributions, outputs)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())

        # Validation Step
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, distributions, _ in val_loader:
                images, distributions = images.to(DEVICE), distributions.to(DEVICE)
                outputs = model(images)
                loss = criterion(distributions, outputs)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} finished. Avg Val Loss: {avg_val_loss:.4f}")

        # Save Checkpoint
        torch.save(model.state_dict(), f"models/checkpoints/epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train()