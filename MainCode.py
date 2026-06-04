# depencencies ( running environment setup )

import os, sys, subprocess

def run(cmd):
    print("\n>>>", cmd)
    subprocess.run(cmd, shell=True, check=True)

run(f"{sys.executable} -m pip uninstall -y numpy scipy scikit-learn pandas transformers tokenizers torchao")

run(f"{sys.executable} -m pip install --no-cache-dir numpy==1.26.4")
run(f"{sys.executable} -m pip install --no-cache-dir scipy==1.11.4")
run(f"{sys.executable} -m pip install --no-cache-dir pandas==2.2.2")
run(f"{sys.executable} -m pip install --no-cache-dir scikit-learn==1.4.2")
run(f"{sys.executable} -m pip install --no-cache-dir transformers==4.38.2 tokenizers==0.15.2")
run(f"{sys.executable} -m pip install --no-cache-dir timm pytesseract facenet-pytorch")

print("\nDONE. Now restart session/runtime before running main code.")

# main code 

import os, sys, subprocess, random, copy, json, warnings
warnings.filterwarnings("ignore")

def install(pkg):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

for pkg in ["timm", "transformers", "facenet-pytorch", "pytesseract"]:
    try:
        __import__(pkg.replace("-", "_"))
    except:
        install(pkg)

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import timm
import torchvision.transforms as T
from facenet_pytorch import MTCNN
import pytesseract
from transformers import AutoTokenizer, BertModel

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    roc_auc_score, precision_recall_curve, average_precision_score,
    balanced_accuracy_score, matthews_corrcoef, log_loss
)
from sklearn.preprocessing import label_binarize

import matplotlib.pyplot as plt


SEED = 42
NUM_EPOCHS = 100
IMG_SIZE = 224
MAX_TEXT_LEN = 128
HIDDEN_DIM = 256
LR = 1e-4
WEIGHT_DECAY = 1e-4

CLASS_NAMES = ["happy", "sad", "neutral", "surprise", "angry"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
NUM_CLASSES = len(CLASS_NAMES)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    BATCH_SIZE = 8
    NUM_WORKERS = 2
    FACIAL_BACKBONE = "vit"
else:
    BATCH_SIZE = 2
    NUM_WORKERS = 0
    FACIAL_BACKBONE = "cnn"

OUTPUT_DIR = "/kaggle/working/emotion_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

BASE_PATH = "/kaggle/input/datasets/manancuiet/comics/COMICS"

CLASS_FOLDERS = {
    "angry": os.path.join(BASE_PATH, "Angry Dataset Images"),
    "happy": os.path.join(BASE_PATH, "Happy Dataset Images"),
    "neutral": os.path.join(BASE_PATH, "Neutral Dataset Images"),
    "sad": os.path.join(BASE_PATH, "Sad Dataset Images"),
    "surprise": os.path.join(BASE_PATH, "Surprise Dataset Images"),
}

print("\nDataset Paths:")
for k, v in CLASS_FOLDERS.items():
    print(f"{k:10s} -> {v}")

for cls, path in CLASS_FOLDERS.items():
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing folder: {path}")


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
samples = []

for cls in CLASS_NAMES:
    folder = CLASS_FOLDERS[cls]
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(IMG_EXTS):
                samples.append((os.path.join(root, f), CLASS_TO_IDX[cls]))

if len(samples) == 0:
    raise RuntimeError("No images found inside COMICS class folders.")

df = pd.DataFrame(samples, columns=["image_path", "label"])
df["class_name"] = df["label"].map(IDX_TO_CLASS)

print("\nClass distribution:")
print(df["class_name"].value_counts())


train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print(f"\nTrain size: {len(train_df)}")
print(f"Validation size: {len(val_df)}")
print(f"Test size: {len(test_df)}")


imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

train_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
    T.ToTensor(),
    T.Normalize(imagenet_mean, imagenet_std)
])

eval_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(imagenet_mean, imagenet_std)
])


face_detector = MTCNN(keep_all=False, device=DEVICE)

def extract_face_or_fallback(pil_img):
    try:
        boxes, _ = face_detector.detect(pil_img)
        if boxes is not None and len(boxes) > 0:
            x1, y1, x2, y2 = [int(max(0, b)) for b in boxes[0]]
            x2 = min(x2, pil_img.width)
            y2 = min(y2, pil_img.height)
            if x2 > x1 and y2 > y1:
                return pil_img.crop((x1, y1, x2, y2))
    except:
        pass
    return pil_img


OCR_CACHE_PATH = os.path.join(OUTPUT_DIR, "ocr_cache.json")

if os.path.exists(OCR_CACHE_PATH):
    with open(OCR_CACHE_PATH, "r", encoding="utf-8") as f:
        OCR_CACHE = json.load(f)
else:
    OCR_CACHE = {}

def extract_text_with_ocr(image_path):
    if image_path in OCR_CACHE:
        return OCR_CACHE[image_path]

    try:
        img = Image.open(image_path).convert("RGB")
        text = pytesseract.image_to_string(img)
        text = " ".join(text.strip().split())
        if len(text) == 0:
            text = "[NO_TEXT]"
    except:
        text = "[NO_TEXT]"

    OCR_CACHE[image_path] = text
    return text

def save_ocr_cache():
    with open(OCR_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(OCR_CACHE, f, ensure_ascii=False, indent=2)

print("\nCreating OCR cache...")
for p in df["image_path"].tolist():
    _ = extract_text_with_ocr(p)
save_ocr_cache()
print("OCR cache saved.")


class ComicEmotionDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        label = int(row["label"])

        img = Image.open(image_path).convert("RGB")

        face_img = extract_face_or_fallback(img)
        bg_img = img
        text = extract_text_with_ocr(image_path)

        face_tensor = self.transform(face_img)
        bg_tensor = self.transform(bg_img)

        return {
            "face_image": face_tensor,
            "bg_image": bg_tensor,
            "text": text,
            "label": torch.tensor(label, dtype=torch.long)
        }

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def collate_fn(batch):
    face_images = torch.stack([x["face_image"] for x in batch])
    bg_images = torch.stack([x["bg_image"] for x in batch])
    labels = torch.stack([x["label"] for x in batch])
    texts = [x["text"] for x in batch]

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_TEXT_LEN,
        return_tensors="pt"
    )

    return {
        "face_images": face_images,
        "bg_images": bg_images,
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": labels
    }

train_dataset = ComicEmotionDataset(train_df, train_transform)
val_dataset = ComicEmotionDataset(val_df, eval_transform)
test_dataset = ComicEmotionDataset(test_df, eval_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    collate_fn=collate_fn
)


class MultimodalEmotionModel(nn.Module):
    def __init__(self, facial_backbone="vit", hidden_dim=256, num_classes=5):
        super().__init__()

        if facial_backbone == "vit":
            self.face_encoder = timm.create_model(
                "vit_base_patch16_224",
                pretrained=True,
                num_classes=0,
                global_pool="avg"
            )
        else:
            self.face_encoder = timm.create_model(
                "resnet50",
                pretrained=True,
                num_classes=0,
                global_pool="avg"
            )

        face_dim = self.face_encoder.num_features

        self.bg_encoder = timm.create_model(
            "resnet50",
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        bg_dim = self.bg_encoder.num_features

        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        text_dim = self.text_encoder.config.hidden_size

        self.face_proj = nn.Sequential(
            nn.Linear(face_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.bg_proj = nn.Sequential(
            nn.Linear(bg_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.face_mediator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.text_mediator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.bg_mediator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.face_med_proj = nn.Linear(1, hidden_dim)
        self.text_med_proj = nn.Linear(1, hidden_dim)
        self.bg_med_proj = nn.Linear(1, hidden_dim)

        self.fusion_logits = nn.Parameter(torch.ones(6))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, num_classes)
        )

    def mediator_to_level(self, x):
        levels = torch.zeros_like(x)
        levels = torch.where((x > 0.30) & (x <= 0.70), torch.ones_like(x), levels)
        levels = torch.where(x > 0.70, torch.full_like(x, 2.0), levels)
        return levels

    def forward(self, face_images, bg_images, input_ids, attention_mask):
        face_raw = self.face_encoder(face_images)
        face_feat = self.face_proj(face_raw)

        bg_raw = self.bg_encoder(bg_images)
        bg_feat = self.bg_proj(bg_raw)

        text_out = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_cls = text_out.last_hidden_state[:, 0, :]
        text_feat = self.text_proj(text_cls)

        face_med = torch.sigmoid(self.face_mediator(face_feat))
        text_med = torch.sigmoid(self.text_mediator(text_feat))
        bg_med = torch.sigmoid(self.bg_mediator(bg_feat))

        face_level = self.mediator_to_level(face_med)
        text_level = self.mediator_to_level(text_med)
        bg_level = self.mediator_to_level(bg_med)

        face_med_vec = self.face_med_proj(face_med)
        text_med_vec = self.text_med_proj(text_med)
        bg_med_vec = self.bg_med_proj(bg_med)

        fusion_w = torch.softmax(self.fusion_logits, dim=0)

        fused = (
            fusion_w[0] * face_feat +
            fusion_w[1] * text_feat +
            fusion_w[2] * bg_feat +
            fusion_w[3] * face_med_vec +
            fusion_w[4] * text_med_vec +
            fusion_w[5] * bg_med_vec
        )

        logits = self.classifier(fused)
        probs = torch.softmax(logits, dim=1)

        return {
            "logits": logits,
            "probs": probs,
            "face_med": face_med,
            "text_med": text_med,
            "bg_med": bg_med,
            "face_level": face_level,
            "text_level": text_level,
            "bg_level": bg_level,
            "fusion_w": fusion_w
        }

model = MultimodalEmotionModel(
    facial_backbone=FACIAL_BACKBONE,
    hidden_dim=HIDDEN_DIM,
    num_classes=NUM_CLASSES
).to(DEVICE)

for p in model.text_encoder.parameters():
    p.requires_grad = False

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS
)


def train_one_epoch(model, loader):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []

    for batch in loader:
        face_images = batch["face_images"].to(DEVICE, non_blocking=True)
        bg_images = batch["bg_images"].to(DEVICE, non_blocking=True)
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(face_images, bg_images, input_ids, attention_mask)

        loss = criterion(outputs["logits"], labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        preds = torch.argmax(outputs["logits"], dim=1)
        y_true.extend(labels.detach().cpu().numpy())
        y_pred.extend(preds.detach().cpu().numpy())

    return total_loss / len(loader.dataset), accuracy_score(y_true, y_pred)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss = 0.0

    y_true, y_pred, y_prob = [], [], []
    face_med_all, text_med_all, bg_med_all = [], [], []
    face_lvl_all, text_lvl_all, bg_lvl_all = [], [], []

    for batch in loader:
        face_images = batch["face_images"].to(DEVICE, non_blocking=True)
        bg_images = batch["bg_images"].to(DEVICE, non_blocking=True)
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        outputs = model(face_images, bg_images, input_ids, attention_mask)

        loss = criterion(outputs["logits"], labels)
        total_loss += loss.item() * labels.size(0)

        probs = outputs["probs"]
        preds = torch.argmax(probs, dim=1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

        face_med_all.extend(outputs["face_med"].cpu().numpy().flatten())
        text_med_all.extend(outputs["text_med"].cpu().numpy().flatten())
        bg_med_all.extend(outputs["bg_med"].cpu().numpy().flatten())

        face_lvl_all.extend(outputs["face_level"].cpu().numpy().flatten())
        text_lvl_all.extend(outputs["text_level"].cpu().numpy().flatten())
        bg_lvl_all.extend(outputs["bg_level"].cpu().numpy().flatten())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "log_loss": log_loss(y_true, y_prob, labels=list(range(NUM_CLASSES)))
    }

    try:
        metrics["roc_auc_ovr_macro"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        metrics["roc_auc_ovr_weighted"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
    except:
        metrics["roc_auc_ovr_macro"] = float("nan")
        metrics["roc_auc_ovr_weighted"] = float("nan")

    extras = {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "face_med": np.array(face_med_all),
        "text_med": np.array(text_med_all),
        "bg_med": np.array(bg_med_all),
        "face_lvl": np.array(face_lvl_all),
        "text_lvl": np.array(text_lvl_all),
        "bg_lvl": np.array(bg_lvl_all)
    }

    return metrics, extras


history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
    "val_f1_macro": []
}

best_val_f1 = -1.0
best_state = None

print("\nStarting training...\n")

for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader)
    val_metrics, _ = evaluate(model, val_loader)
    scheduler.step()

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_metrics["loss"])
    history["val_acc"].append(val_metrics["accuracy"])
    history["val_f1_macro"].append(val_metrics["f1_macro"])

    print(
        f"Epoch [{epoch+1:02d}/{NUM_EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Acc: {val_metrics['accuracy']:.4f} | "
        f"Val F1: {val_metrics['f1_macro']:.4f}"
    )

    if val_metrics["f1_macro"] > best_val_f1:
        best_val_f1 = val_metrics["f1_macro"]
        best_state = copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
print("\nBest Validation Macro-F1:", best_val_f1)


test_metrics, test_extra = evaluate(model, test_loader)

print("\n================ TEST METRICS ================\n")
for k, v in test_metrics.items():
    print(f"{k}: {v:.6f}")

print("\nClassification Report:\n")
print(classification_report(
    test_extra["y_true"],
    test_extra["y_pred"],
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
))


cm = confusion_matrix(test_extra["y_true"], test_extra["y_pred"])
print("\nConfusion Matrix Values:")
print(cm)

plt.figure(figsize=(7, 6))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()
ticks = np.arange(NUM_CLASSES)
plt.xticks(ticks, CLASS_NAMES, rotation=45)
plt.yticks(ticks, CLASS_NAMES)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.show()


y_true_bin = label_binarize(test_extra["y_true"], classes=list(range(NUM_CLASSES)))
y_prob = test_extra["y_prob"]

fpr, tpr, roc_auc = {}, {}, {}

for i in range(NUM_CLASSES):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(8, 6))
for i, class_name in enumerate(CLASS_NAMES):
    plt.plot(fpr[i], tpr[i], lw=2, label=f"{class_name} AUC={roc_auc[i]:.4f}")

plt.plot([0, 1], [0, 1], linestyle="--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=300)
plt.show()


pr_auc = {}

plt.figure(figsize=(8, 6))
for i, class_name in enumerate(CLASS_NAMES):
    precision_i, recall_i, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
    ap_i = average_precision_score(y_true_bin[:, i], y_prob[:, i])
    pr_auc[i] = ap_i
    plt.plot(recall_i, precision_i, lw=2, label=f"{class_name} AP={ap_i:.4f}")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "precision_recall_curves.png"), dpi=300)
plt.show()


epochs_range = range(1, NUM_EPOCHS + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_loss"], label="Train Loss")
plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_acc"], label="Train Accuracy")
plt.plot(epochs_range, history["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"), dpi=300)
plt.show()


def level_name(x):
    x = int(x)
    if x == 0:
        return "Low"
    if x == 1:
        return "Medium"
    return "High"

mediator_df = pd.DataFrame({
    "face_mediator": test_extra["face_med"],
    "text_mediator": test_extra["text_med"],
    "background_mediator": test_extra["bg_med"],
    "face_level": [level_name(x) for x in test_extra["face_lvl"]],
    "text_level": [level_name(x) for x in test_extra["text_lvl"]],
    "background_level": [level_name(x) for x in test_extra["bg_lvl"]],
    "true_label": [IDX_TO_CLASS[i] for i in test_extra["y_true"]],
    "predicted_label": [IDX_TO_CLASS[i] for i in test_extra["y_pred"]]
})

mediator_df.to_csv(os.path.join(OUTPUT_DIR, "mediator_outputs.csv"), index=False)

fusion_weights = torch.softmax(model.fusion_logits.detach().cpu(), dim=0).numpy()

fusion_names = [
    "Facial Features",
    "Text Features",
    "Background Features",
    "Facial Mediator",
    "Text Mediator",
    "Background Mediator"
]

fusion_df = pd.DataFrame({
    "Component": fusion_names,
    "Weight": fusion_weights
})

fusion_df.to_csv(os.path.join(OUTPUT_DIR, "fusion_weights.csv"), index=False)

plt.figure(figsize=(8, 5))
plt.bar(fusion_df["Component"], fusion_df["Weight"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Normalized Weight")
plt.title("Learned Fusion Weights")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fusion_weights.png"), dpi=300)
plt.show()


results_summary = {
    "test_metrics": {
        k: float(v) if isinstance(v, (float, np.floating)) else v
        for k, v in test_metrics.items()
    },
    "confusion_matrix": cm.tolist(),
    "per_class_roc_auc": {
        CLASS_NAMES[i]: float(roc_auc[i])
        for i in range(NUM_CLASSES)
    },
    "per_class_average_precision": {
        CLASS_NAMES[i]: float(pr_auc[i])
        for i in range(NUM_CLASSES)
    },
    "fusion_weights": {
        fusion_names[i]: float(fusion_weights[i])
        for i in range(len(fusion_names))
    }
}

with open(os.path.join(OUTPUT_DIR, "results_summary.json"), "w") as f:
    json.dump(results_summary, f, indent=2)

torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))

print("\n================ RESULTS SECTION HELPER ================\n")
print(f"Accuracy: {test_metrics['accuracy']:.4f}")
print(f"Macro Precision: {test_metrics['precision_macro']:.4f}")
print(f"Macro Recall: {test_metrics['recall_macro']:.4f}")
print(f"Macro F1-score: {test_metrics['f1_macro']:.4f}")
print(f"Weighted Precision: {test_metrics['precision_weighted']:.4f}")
print(f"Weighted Recall: {test_metrics['recall_weighted']:.4f}")
print(f"Weighted F1-score: {test_metrics['f1_weighted']:.4f}")
print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
print(f"MCC: {test_metrics['mcc']:.4f}")
print(f"ROC-AUC Macro: {test_metrics['roc_auc_ovr_macro']:.4f}")
print(f"ROC-AUC Weighted: {test_metrics['roc_auc_ovr_weighted']:.4f}")

print("\nAll outputs saved at:")
print(OUTPUT_DIR)


