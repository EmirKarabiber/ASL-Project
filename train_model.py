import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
import cv2

# Constants
IMG_HEIGHT = 64
IMG_WIDTH = 64
BATCH_SIZE = 32
EPOCHS = 20
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class ASLDataset(Dataset):
    def __init__(self, images, labels):
        self.images = torch.FloatTensor(images)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

class ASLNet(nn.Module):
    def __init__(self, num_classes):
        super(ASLNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def load_and_preprocess_data(data_dir):
    print(f"\nLoading data from {data_dir}")
    images = []
    labels = []
    class_names = []
    
    # Get all directories (classes) excluding .DS_Store
    class_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    class_dirs.sort()  # Sort to ensure consistent ordering
    
    print(f"Found {len(class_dirs)} classes")
    
    for class_idx, class_name in enumerate(class_dirs):
        print(f"\nProcessing class {class_name} ({class_idx + 1}/{len(class_dirs)})")
        class_dir = os.path.join(data_dir, class_name)
        class_names.append(class_name)
        
        # Get all image files in the class directory
        image_files = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Found {len(image_files)} images for class {class_name}")
        
        for img_idx, img_name in enumerate(image_files):
            if img_idx % 100 == 0:  # Print progress every 100 images
                print(f"Processing image {img_idx + 1}/{len(image_files)} for class {class_name}")
                
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not read image {img_path}")
                continue
                
            img = cv2.resize(img, (IMG_HEIGHT, IMG_WIDTH))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
            img = img.transpose(2, 0, 1)  # Change to (C, H, W) format
            img = img / 255.0  # Normalize
            images.append(img)
            labels.append(class_idx)
    
    print(f"\nTotal images loaded: {len(images)}")
    print(f"Total classes: {len(class_names)}")
    return np.array(images), np.array(labels), class_names

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs):
    print("\nStarting training...")
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 20)
        
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 10 == 0:  # Print progress every 10 batches
                print(f"Batch {batch_idx + 1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}, "
                      f"Acc: {100. * correct / total:.2f}%")
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        print("\nValidation phase...")
        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(val_loader):
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                if batch_idx % 10 == 0:  # Print progress every 10 batches
                    print(f"Validation batch {batch_idx + 1}/{len(val_loader)}, "
                          f"Loss: {loss.item():.4f}, "
                          f"Acc: {100. * correct / total:.2f}%")
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * correct / total
        
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'asl_model.pth')
            print(f"New best model saved! Validation accuracy: {val_acc:.2f}%")

def main():
    print("Initializing ASL Sign Detection Model Training")
    print(f"Using device: {DEVICE}")
    
    # Load training data
    print("\nLoading training data...")
    X_train, y_train, class_names = load_and_preprocess_data('data/asl_alphabet_train/asl_alphabet_train')
    
    # Split into training and validation sets
    print("\nSplitting data into training and validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    print(f"Training set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)}")
    
    # Create datasets and dataloaders
    print("\nCreating datasets and dataloaders...")
    train_dataset = ASLDataset(X_train, y_train)
    val_dataset = ASLDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Create model
    print("\nCreating model...")
    model = ASLNet(len(class_names)).to(DEVICE)
    print(f"Model architecture:\n{model}")
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())
    
    # Train model
    print("\nStarting training process...")
    train_model(model, train_loader, val_loader, criterion, optimizer, EPOCHS)
    
    # Save class names
    np.save('class_names.npy', class_names)
    print("\nTraining completed!")
    print("Model saved as 'asl_model.pth'")
    print("Class names saved as 'class_names.npy'")

if __name__ == "__main__":
    main() 