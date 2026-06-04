!pip install transformers -q

import os, glob, random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from transformers import BertTokenizer, BertModel

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    roc_auc_score
)

DATASET_ROOT = "/kaggle/input/datasets/manancuiet/comics/COMICS"

CLASS_FOLDERS = {
    "Happy": "Happy Dataset Images",
    "Sad": "Sad Dataset Images",
    "Neutral": "Neutral Dataset Images",
    "Surprise": "Surprise Dataset Images",
    "Angry": "Angry Dataset Images"
}

CLASS_NAMES = ["Happy", "Sad", "Neutral", "Surprise", "Angry"]
CLASS_TO_IDX = {cls: i for i, cls in enumerate(CLASS_NAMES)}

NUM_CLASSES = 5
BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.5
FREEZE_ENCODERS = True
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

IMG_EXTS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]

if not os.path.exists(DATASET_ROOT):
    raise FileNotFoundError(f"Dataset root not found: {DATASET_ROOT}")

print("Using dataset root:", DATASET_ROOT)
print(os.listdir(DATASET_ROOT))

def get_all_images(folder):
    images = []
    for ext in IMG_EXTS:
        images.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return sorted(images)

rows = []

for cls in CLASS_NAMES:
    folder_path = os.path.join(DATASET_ROOT, CLASS_FOLDERS[cls])

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    images = get_all_images(folder_path)
    print(f"{cls}: {len(images)} images found")

    for i in range(0, len(images) - 2, 3):
        rows.append({
            "img1": images[i],
            "img2": images[i + 1],
            "img3": images[i + 2],
            "text": "no dialogue",
            "label": CLASS_TO_IDX[cls]
        })

df = pd.DataFrame(rows)

if df.empty:
    raise ValueError("No panels created. Check folder structure.")

print("\nInitial class distribution:")
print(df["label"].value_counts().sort_index())

min_panels = df["label"].value_counts().min()

balanced_rows = []

for label_id in range(NUM_CLASSES):
    class_df = df[df["label"] == label_id].sample(n=min_panels, random_state=SEED)
    balanced_rows.append(class_df)

df = pd.concat(balanced_rows).reset_index(drop=True)

print("\nBalanced class distribution:")
print(df["label"].value_counts().sort_index())

train_parts, val_parts, test_parts = [], [], []

for label_id in range(NUM_CLASSES):
    class_df = df[df["label"] == label_id].sample(frac=1, random_state=SEED).reset_index(drop=True)
    n = len(class_df)

    n_train = max(1, int(0.70 * n))
    n_val = max(1, int(0.15 * n))
    n_test = n - n_train - n_val

    if n_test < 1:
        n_test = 1
        n_train = n - n_val - n_test

    train_parts.append(class_df.iloc[:n_train])
    val_parts.append(class_df.iloc[n_train:n_train+n_val])
    test_parts.append(class_df.iloc[n_train+n_val:])

train_df = pd.concat(train_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
val_df = pd.concat(val_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
test_df = pd.concat(test_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)

print("\nTrain panels:", len(train_df))
print("Validation panels:", len(val_df))
print("Test panels:", len(test_df))

print("\nTrain distribution:")
print(train_df["label"].value_counts().sort_index())
print("\nValidation distribution:")
print(val_df["label"].value_counts().sort_index())
print("\nTest distribution:")
print(test_df["label"].value_counts().sort_index())

class ComicPanelDataset(Dataset):
    def __init__(self, dataframe, tokenizer, transform):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def load_img(self, path):
        image = Image.open(path).convert("RGB")
        return self.transform(image)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img1 = self.load_img(row["img1"])
        img2 = self.load_img(row["img2"])
        img3 = self.load_img(row["img3"])

        images = torch.stack([img1, img2, img3], dim=0)

        encoded = self.tokenizer(
            str(row["text"]),
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )

        return (
            images,
            encoded["input_ids"].squeeze(0),
            encoded["attention_mask"].squeeze(0),
            torch.tensor(row["label"], dtype=torch.long)
        )

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

train_loader = DataLoader(
    ComicPanelDataset(train_df, tokenizer, train_transform),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    ComicPanelDataset(val_df, tokenizer, test_transform),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

test_loader = DataLoader(
    ComicPanelDataset(test_df, tokenizer, test_transform),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        self.image_encoder = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1
        )
        self.image_encoder.fc = nn.Identity()

        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")

        if FREEZE_ENCODERS:
            for param in self.image_encoder.parameters():
                param.requires_grad = False

            for param in self.text_encoder.parameters():
                param.requires_grad = False

    def forward(self, images, input_ids, attention_mask):
        b, n, c, h, w = images.shape

        x = images.view(b * n, c, h, w)

        img_feat = self.image_encoder(x)
        img_feat = img_feat.view(b, n, -1)

        face_feat = img_feat.mean(dim=1)
        bg_feat = img_feat.mean(dim=1)

        text_output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        text_feat = text_output.pooler_output

        return face_feat, text_feat, bg_feat

class BaselineModel(nn.Module):
    def __init__(self, mode):
        super().__init__()

        self.mode = mode
        self.extractor = FeatureExtractor()

        img_dim = 2048
        text_dim = 768
        hidden_dim = 512

        self.proj_face = nn.Linear(img_dim, hidden_dim)
        self.proj_text = nn.Linear(text_dim, hidden_dim)
        self.proj_bg = nn.Linear(img_dim, hidden_dim)

        if mode == "face_only":
            fusion_dim = img_dim

        elif mode == "text_only":
            fusion_dim = text_dim

        elif mode == "background_only":
            fusion_dim = img_dim

        elif mode == "face_text":
            fusion_dim = img_dim + text_dim

        elif mode == "face_background":
            fusion_dim = img_dim + img_dim

        elif mode == "text_background":
            fusion_dim = text_dim + img_dim

        elif mode == "early_fusion":
            fusion_dim = img_dim + text_dim + img_dim

        elif mode == "late_fusion":
            self.face_cls = nn.Linear(img_dim, NUM_CLASSES)
            self.text_cls = nn.Linear(text_dim, NUM_CLASSES)
            self.bg_cls = nn.Linear(img_dim, NUM_CLASSES)
            fusion_dim = None

        elif mode == "cross_attention":
            fusion_dim = hidden_dim
            self.attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=8,
                batch_first=True
            )

        elif mode == "transformer_fusion":
            fusion_dim = hidden_dim
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dropout=DROPOUT,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=2)

        else:
            raise ValueError("Invalid mode")

        if mode != "late_fusion":
            self.classifier = nn.Sequential(
                nn.Linear(fusion_dim, 512),
                nn.ReLU(),
                nn.Dropout(DROPOUT),
                nn.Linear(512, NUM_CLASSES)
            )

    def forward(self, images, input_ids, attention_mask):
        face, text, bg = self.extractor(images, input_ids, attention_mask)

        if self.mode == "face_only":
            logits = self.classifier(face)

        elif self.mode == "text_only":
            logits = self.classifier(text)

        elif self.mode == "background_only":
            logits = self.classifier(bg)

        elif self.mode == "face_text":
            logits = self.classifier(torch.cat([face, text], dim=1))

        elif self.mode == "face_background":
            logits = self.classifier(torch.cat([face, bg], dim=1))

        elif self.mode == "text_background":
            logits = self.classifier(torch.cat([text, bg], dim=1))

        elif self.mode == "early_fusion":
            logits = self.classifier(torch.cat([face, text, bg], dim=1))

        elif self.mode == "late_fusion":
            face_logits = self.face_cls(face)
            text_logits = self.text_cls(text)
            bg_logits = self.bg_cls(bg)
            logits = (face_logits + text_logits + bg_logits) / 3

        elif self.mode == "cross_attention":
            f = self.proj_face(face).unsqueeze(1)
            t = self.proj_text(text).unsqueeze(1)
            b = self.proj_bg(bg).unsqueeze(1)

            tokens = torch.cat([f, t, b], dim=1)
            attended, _ = self.attn(tokens, tokens, tokens)

            logits = self.classifier(attended.mean(dim=1))

        elif self.mode == "transformer_fusion":
            f = self.proj_face(face).unsqueeze(1)
            t = self.proj_text(text).unsqueeze(1)
            b = self.proj_bg(bg).unsqueeze(1)

            tokens = torch.cat([f, t, b], dim=1)
            encoded = self.transformer(tokens)

            logits = self.classifier(encoded.mean(dim=1))

        return logits

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

def train_one_epoch(model, loader, optimizer):
    model.train()

    total_loss = 0
    preds_all = []
    labels_all = []

    for images, input_ids, attention_mask, labels in loader:
        images = images.to(DEVICE)
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images, input_ids, attention_mask)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)

        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)

    return total_loss / len(loader), acc

def evaluate(model, loader):
    model.eval()

    total_loss = 0
    preds_all = []
    labels_all = []
    probs_all = []

    with torch.no_grad():
        for images, input_ids, attention_mask, labels in loader:
            images = images.to(DEVICE)
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images, input_ids, attention_mask)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            total_loss += loss.item()

            probs_all.extend(probs.cpu().numpy())
            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels_all,
        preds_all,
        average="macro",
        zero_division=0
    )

    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        labels_all,
        preds_all,
        average="weighted",
        zero_division=0
    )

    try:
        roc_auc = roc_auc_score(
            labels_all,
            np.array(probs_all),
            multi_class="ovr",
            average="macro"
        )
    except:
        roc_auc = 0.0

    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(labels_all, preds_all),
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "mcc": matthews_corrcoef(labels_all, preds_all),
        "roc_auc_macro": roc_auc
    }

METHODS = {
    "Face Only": "face_only",
    "Text Only": "text_only",
    "Background Only": "background_only",
    "Face + Text": "face_text",
    "Face + Background": "face_background",
    "Text + Background": "text_background",
    "Early Fusion": "early_fusion",
    "Late Fusion": "late_fusion",
    "Cross-Attention Fusion": "cross_attention",
    "Transformer-Based Fusion": "transformer_fusion"
}

results = []

for method_name, mode in METHODS.items():

    print("\n================================================")
    print("Training:", method_name)
    print("================================================")

    model = BaselineModel(mode).to(DEVICE)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    best_val_acc = -1
    best_state = None

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer)
        val_metrics = evaluate(model, val_loader)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()
            }

    model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader)

    results.append({
        "Method": method_name,
        "Accuracy": round(test_metrics["accuracy"], 4),
        "Macro Precision": round(test_metrics["macro_precision"], 4),
        "Macro Recall": round(test_metrics["macro_recall"], 4),
        "Macro F1": round(test_metrics["macro_f1"], 4),
        "Weighted Precision": round(test_metrics["weighted_precision"], 4),
        "Weighted Recall": round(test_metrics["weighted_recall"], 4),
        "Weighted F1": round(test_metrics["weighted_f1"], 4),
        "MCC": round(test_metrics["mcc"], 4),
        "ROC-AUC Macro": round(test_metrics["roc_auc_macro"], 4)
    })

    del model
    torch.cuda.empty_cache()

results_df = pd.DataFrame(results)

print("\n================ FINAL BASELINE COMPARISON TABLE ================")
print(results_df)

results_df.to_csv("baseline_comparison_30_epochs_corrected.csv", index=False)

print("\nSaved file: baseline_comparison_30_epochs_corrected.csv")