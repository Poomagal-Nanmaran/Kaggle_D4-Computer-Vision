# =========================================================
# D-4 Computer Vision Competition - EfficientNet-B3 Baseline
# =========================================================

# =====================
# 1. Imports & Setup
# =====================
import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision import models
from tqdm import tqdm

# Paths
# Paths (adjust if needed)
Image_dir = "./images/kaggle/working/Reorganized_Data/images"
labels_file = "./train.csv"


df = pd.read_csv(labels_file)

# =====================
# Remove missing images
# =====================
available_images = set(os.listdir(Image_dir))
df = df[df['Images'].isin(available_images)].reset_index(drop=True)
print(f"Filtered dataset: {len(df)} images remain after removing missing files.")

print("Data samples:")
print(df.head())
print("\nClass distribution:")
print(df['Labels'].value_counts())

# =====================
# 2. Dataset & Augmentations
# =====================
class LeafDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]['Images']
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        label = self.df.iloc[idx]['Labels']
        if self.transform:
            image = self.transform(image)
        return image, label

# Train/valid split
train_df, valid_df = train_test_split(df, test_size=0.2, stratify=df['Labels'], random_state=42)

# Transforms
train_transforms = transforms.Compose([
    transforms.Resize((300, 300)),  # EfficientNet-B3 prefers larger input
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

valid_transforms = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = LeafDataset(train_df, Image_dir, transform=train_transforms)
valid_dataset = LeafDataset(valid_df, Image_dir, transform=valid_transforms)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

# =====================
# 3. Model - EfficientNet-B3
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pre-trained EfficientNet
model = models.efficientnet_b3(pretrained=True)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(df['Labels'].unique()))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# =====================
# 4. Training Loop
# =====================
def evaluate(model, dataloader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    return accuracy_score(targets, preds)

epochs = 7  # Slightly more epochs since EfficientNet trains slower
for epoch in range(epochs):
    model.train()
    train_loss = 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    val_acc = evaluate(model, valid_loader)
    print(f"Epoch {epoch+1}: Loss={train_loss/len(train_loader):.4f}, Val Acc={val_acc:.4f}")

# =====================
# 5. Predictions for Submission
# =====================
test_file = "./test.csv"


df = pd.read_csv(test_file)


model.eval()
preds = []
test_images =[]
with torch.no_grad():
    for img_name in df['Images']:
        if not os.path.exists(os.path.join(Image_dir, img_name)):
            print(f"Skipping missing test image: {img_name}")
            preds.append(0)  # fallback class if missing
            continue
        img = Image.open(os.path.join(Image_dir, img_name)).convert('RGB')
        img = valid_transforms(img).unsqueeze(0).to(device)
        output = model(img)
        pred = torch.argmax(output, dim=1).item()
        preds.append(pred)
        test_images.append(img_name)

submission = pd.DataFrame({'Images': test_images, 'Labels': preds})
submission.to_csv('submission.csv', index=False)
print("Submission file created: submission.csv")
