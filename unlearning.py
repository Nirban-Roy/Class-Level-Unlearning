"""Class-level machine unlearning on Oxford 102 Flowers.

Run: python unlearning.py
"""

import os
import sys
import io
import json
import time
import math
import random
import shutil
import zipfile
import warnings
import copy
from datetime import datetime
from collections import defaultdict, OrderedDict

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

import torchvision
from torchvision import transforms
from torchvision.datasets import Flowers102

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    matthews_corrcoef, cohen_kappa_score, balanced_accuracy_score,
    confusion_matrix, roc_auc_score, roc_curve, hamming_loss,
    top_k_accuracy_score, log_loss, brier_score_loss, jaccard_score
)
from scipy import stats

# Config
CONFIG = {
    "quick_test": False,
    "seed_base": 42,
    "n_seeds_main": 3,
    "img_size": 128,
    "batch_size": 32,
    "num_workers": 0,
    "epochs_multiclass": 25,
    "epochs_binary_scratch": 20,
    "epochs_unlearn": 10,
    "lr": 3e-4,
    "weight_decay": 5e-4,
    "target_class_name": "bird of paradise",
    "target_class_idx0": 7,
    "negative_pool_per_class": 3,
    "kaggle_indep_dataset": "kacpergregorowicz/house-plant-species",
    "hf_fallback_dataset": "Multimodal-Fatima/OxfordFlowers_train",
    "es_patience": 6,
}

if CONFIG["quick_test"]:
    CONFIG.update(dict(
        epochs_multiclass=2, epochs_binary_scratch=2, epochs_unlearn=2,
        n_seeds_main=1, negative_pool_per_class=1,
    ))

# Paths
ON_KAGGLE = os.path.exists("/kaggle")
OUTPUT_DIR = "/kaggle/working/outputs" if ON_KAGGLE else "./outputs"
TEMP_DIR = "/kaggle/temp/unlearn_flowers_s1" if ON_KAGGLE else "./local_temp/unlearn_flowers_s1"
DATA_DIR = os.path.join(TEMP_DIR, "data")
CKPT_DIR = os.path.join(TEMP_DIR, "checkpoints")
LOG_DIR = os.path.join(TEMP_DIR, "logs")

for d in [OUTPUT_DIR, DATA_DIR, CKPT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

METRICS_CSV = os.path.join(OUTPUT_DIR, "metrics.csv")

if os.path.exists(METRICS_CSV):
    try:
        _existing_metrics = pd.read_csv(METRICS_CSV)

        required_current_columns = {
            "phase",
            "arch",
            "method",
            "run_id",
        }

        if not required_current_columns.issubset(
            set(_existing_metrics.columns)
        ):
            print(
                "[metrics] Existing metrics.csv has an old/incompatible "
                "schema; removing it so the current experiment starts "
                "with a clean metrics file."
            )
            os.remove(METRICS_CSV)

    except Exception as e:
        print(
            f"[metrics] Could not validate existing metrics.csv ({e}); "
            "removing it and starting a fresh metrics file."
        )
        try:
            os.remove(METRICS_CSV)
        except OSError:
            pass
EPOCHLOG_CSV = os.path.join(OUTPUT_DIR, "epoch_logs.csv")
DATASET_REPORT = os.path.join(OUTPUT_DIR, "dataset_report.txt")
RUN_REGISTRY = os.path.join(CKPT_DIR, "run_registry.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = torch.cuda.device_count()
print(f"[env] device={DEVICE} n_gpus={N_GPUS} on_kaggle={ON_KAGGLE}")

# Reproducibility
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def to_parallel(model):
    model = model.to(DEVICE)

    if N_GPUS > 1:
        model = nn.DataParallel(
            model,
            device_ids=list(range(N_GPUS)),
            output_device=0,
        )

    return model

def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def cleanup_cuda():
    import gc

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


# Run registry
def load_registry():
    if os.path.exists(RUN_REGISTRY):
        with open(RUN_REGISTRY) as f:
            return json.load(f)
    return {}


def save_registry(reg):
    with open(RUN_REGISTRY, "w") as f:
        json.dump(reg, f, indent=2)


REGISTRY = load_registry()


def mark_done(run_id, payload):
    REGISTRY[run_id] = {"done": True, **payload}
    save_registry(REGISTRY)


def is_done(run_id):
    return REGISTRY.get(run_id, {}).get("done", False)


# Checkpointing
def ckpt_path(run_id):
    return os.path.join(CKPT_DIR, f"{run_id}.pt")


def save_checkpoint(run_id, model, optimizer, epoch, extra=None):
    state = {
        "epoch": epoch,
        "model_state": unwrap(model).state_dict(),
        "optim_state": optimizer.state_dict() if optimizer is not None else None,
        "rng_state": torch.get_rng_state(),
        "extra": extra or {},
    }
    torch.save(state, ckpt_path(run_id))


def load_checkpoint(run_id, model, optimizer=None, map_location=None):
    p = ckpt_path(run_id)
    if not os.path.exists(p):
        return None
    state = torch.load(p, map_location=map_location or DEVICE)
    unwrap(model).load_state_dict(state["model_state"])
    if optimizer is not None and state.get("optim_state") is not None:
        try:
            optimizer.load_state_dict(state["optim_state"])
        except Exception:
            pass
    try:
        torch.set_rng_state(state["rng_state"].to("cpu"))
    except Exception:
        pass
    return state


# Class name mapping
FLOWER_NAMES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise", "monkshood",
    "globe thistle", "snapdragon", "colt's foot", "king protea", "spear thistle",
    "yellow iris", "globe-flower", "purple coneflower", "peruvian lily",
    "balloon flower", "giant white arum lily", "fire lily", "pincushion flower",
    "fritillary", "red ginger", "grape hyacinth", "corn poppy",
    "prince of wales feathers", "stemless gentian", "artichoke", "sweet william",
    "carnation", "garden phlox", "love in the mist", "mexican aster",
    "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort",
    "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily",
    "poinsettia", "bolero deep blue", "wallflower", "marigold", "buttercup",
    "oxeye daisy", "common dandelion", "petunia", "wild pansy", "primula",
    "sunflower", "pelargonium", "bishop of llandaff", "gaura", "geranium",
    "orange dahlia", "pink-yellow dahlia", "cautleya spicata", "japanese anemone",
    "black-eyed susan", "silverbush", "californian poppy", "osteospermum",
    "spring crocus", "bearded iris", "windflower", "tree poppy", "gazania",
    "azalea", "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani", "clematis",
    "hibiscus", "columbine", "desert-rose", "tree mallow", "magnolia", "cyclamen",
    "watercress", "canna lily", "hippeastrum", "bee balm", "ball moss", "foxglove",
    "bougainvillea", "camellia", "mallow", "mexican petunia", "bromelia",
    "blanket flower", "trumpet creeper", "blackberry lily",
]
assert len(FLOWER_NAMES) == 102
assert FLOWER_NAMES[CONFIG["target_class_idx0"]] == CONFIG["target_class_name"]
NUM_CLASSES_MULTI = 102
TARGET_IDX = CONFIG["target_class_idx0"]

# Dataset acquisition
IMG_SIZE = CONFIG["img_size"]

TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.15, 0.15, 0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_oxford102():
    try:
        train = Flowers102(root=DATA_DIR, split="train", download=True, transform=None)
        val = Flowers102(root=DATA_DIR, split="val", download=True, transform=None)
        test = Flowers102(root=DATA_DIR, split="test", download=True, transform=None)
        return ("torchvision", train, val, test)
    except Exception as e:
        print(f"[data] torchvision download failed ({e}); trying HuggingFace fallback...")
        try:
            from datasets import load_dataset
            hf_token = os.environ.get("HF_TOKEN")
            ds = load_dataset(CONFIG["hf_fallback_dataset"], token=hf_token)
            return ("hf", ds, None, None)
        except Exception as e2:
            raise RuntimeError(
                "Could not obtain Oxford-102 Flowers from torchvision or "
                f"HuggingFace. Check that internet is ON for this Kaggle "
                f"notebook. Original errors: {e} | {e2}"
            )


class TVWrap(Dataset):
    def __init__(self, base, transform):
        self.base = base
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class HFWrap(Dataset):
    def __init__(self, hf_split, transform):
        self.ds = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        row = self.ds[idx]
        img = row["image"].convert("RGB")
        label = row["label"]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class ListImageDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        from PIL import Image
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def setup_kaggle_api():
    kdir = os.path.expanduser("~/.kaggle")
    kjson = os.path.join(kdir, "kaggle.json")
    if os.path.exists(kjson):
        return True
    user = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if user and key:
        os.makedirs(kdir, exist_ok=True)
        with open(kjson, "w") as f:
            json.dump({"username": user, "key": key}, f)
        os.chmod(kjson, 0o600)
        return True
    print("[data] WARNING: no Kaggle credentials found (KAGGLE_USERNAME/KAGGLE_KEY "
          "or ~/.kaggle/kaggle.json). Independent verification set will be skipped.")
    return False


def get_independent_target_images():
    out_dir = os.path.join(DATA_DIR, "house_plant_species")
    if not os.path.exists(out_dir):
        if not setup_kaggle_api():
            return []
        try:
            import kaggle
            kaggle.api.authenticate()
            os.makedirs(out_dir, exist_ok=True)
            kaggle.api.dataset_download_files(
                CONFIG["kaggle_indep_dataset"], path=out_dir, unzip=True, quiet=False
            )
        except Exception as e:
            print(f"[data] Could not download independent verification set: {e}")
            return []
    candidates = []
    for root, dirs, files in os.walk(out_dir):
        base = os.path.basename(root).lower()
        if "bird" in base and "paradise" in base:
            candidates.append(root)
    if not candidates:
        print("[data] Bird of Paradise folder not found in independent dataset.")
        return []
    folder = candidates[0]
    paths = [os.path.join(folder, f) for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    print(f"[data] independent verification images found: {len(paths)} in {folder}")
    return paths


# Build all splits
def _stratified_resplit(base_a, base_b, val_fraction=0.2, seed=0):
    class _Concat(Dataset):
        def __init__(self, a, b):
            self.a, self.b = a, b
        def __len__(self):
            return len(self.a) + len(self.b)
        def __getitem__(self, idx):
            return self.a[idx] if idx < len(self.a) else self.b[idx - len(self.a)]

    combined = _Concat(base_a, base_b)
    labels = [base_a[i][1] for i in range(len(base_a))] + [base_b[i][1] for i in range(len(base_b))]
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[y].append(i)
    train_idx, val_idx = [], []
    for y, idxs in by_class.items():
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_fraction)))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return combined, labels, train_idx, val_idx


def build_all_data():
    src, train_raw, val_raw, test_raw = get_oxford102()

    if src == "torchvision":
        combined, combined_labels, tr_idx, va_idx = _stratified_resplit(train_raw, val_raw, val_fraction=0.2, seed=0)
        multi_train = TVWrap(Subset(combined, tr_idx), TRAIN_TF)
        multi_val = TVWrap(Subset(combined, va_idx), EVAL_TF)
        multi_test = TVWrap(test_raw, EVAL_TF)
        train_labels = [combined_labels[i] for i in tr_idx]
        val_labels = [combined_labels[i] for i in va_idx]
        test_labels = [test_raw[i][1] for i in range(len(test_raw))]
        base_train = Subset(combined, tr_idx)
        base_val = Subset(combined, va_idx)
        base_test = test_raw
    else:
        hf = train_raw
        split_name = "train" if "train" in hf else list(hf.keys())[0]
        full = hf[split_name]
        n = len(full)
        idx = list(range(n))
        random.Random(0).shuffle(idx)
        n_val = int(0.1 * n)
        n_test = int(0.2 * n)
        val_idx, test_idx, train_idx = idx[:n_val], idx[n_val:n_val + n_test], idx[n_val + n_test:]
        multi_train = HFWrap(full.select(train_idx), TRAIN_TF)
        multi_val = HFWrap(full.select(val_idx), EVAL_TF)
        multi_test = HFWrap(full.select(test_idx), EVAL_TF)
        train_labels = [full[i]["label"] for i in train_idx]
        val_labels = [full[i]["label"] for i in val_idx]
        test_labels = [full[i]["label"] for i in test_idx]
        base_train = HFWrap(full.select(train_idx), None)
        base_val = HFWrap(full.select(val_idx), None)
        base_test = HFWrap(full.select(test_idx), None)

    def binary_subset(base, labels, transform, seed):
        rng = random.Random(seed)
        pos_idx = [i for i, y in enumerate(labels) if y == TARGET_IDX]
        neg_pool = defaultdict(list)
        for i, y in enumerate(labels):
            if y != TARGET_IDX:
                neg_pool[y].append(i)
        neg_idx = []
        for c, idxs in neg_pool.items():
            rng.shuffle(idxs)
            neg_idx.extend(idxs[:CONFIG["negative_pool_per_class"]])
        items_pos = [(base[i][0], 1) for i in pos_idx]
        items_neg = [(base[i][0], 0) for i in neg_idx]
        return items_pos, items_neg

    class BinaryFromRaw(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            img, label = self.items[idx]
            if isinstance(img, str):
                from PIL import Image
                img = Image.open(img).convert("RGB")
            else:
                img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            return img, label

    pos_tr, neg_tr = binary_subset(base_train, train_labels, TRAIN_TF, seed=1)
    pos_va, neg_va = binary_subset(base_val, val_labels, EVAL_TF, seed=2)
    pos_te, neg_te = binary_subset(base_test, test_labels, EVAL_TF, seed=3)

    binary_train = BinaryFromRaw(pos_tr + neg_tr, TRAIN_TF)
    binary_val = BinaryFromRaw(pos_va + neg_va, EVAL_TF)
    binary_test = BinaryFromRaw(pos_te + neg_te, EVAL_TF)

    forget_idx = [i for i, y in enumerate(train_labels) if y != TARGET_IDX]
    retain_idx = [i for i, y in enumerate(train_labels) if y == TARGET_IDX]
    forget_set = Subset(multi_train, forget_idx)
    retain_set = Subset(multi_train, retain_idx)

    indep_paths = get_independent_target_images()
    indep_items = [(p, 1) for p in indep_paths]
    indep_set = ListImageDataset(indep_items, EVAL_TF) if indep_items else None

    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES_MULTI)

    report = {
        "multiclass_dataset": "Oxford 102 Flowers (Nilsback & Zisserman, 2008) via " + src,
        "license": "Research/educational use; original images collected by VGG, "
                    "Oxford, for non-commercial research (see "
                    "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/).",
        "n_train": len(multi_train), "n_val": len(multi_val), "n_test": len(multi_test),
        "n_classes": NUM_CLASSES_MULTI,
        "target_class": CONFIG["target_class_name"], "target_idx0": TARGET_IDX,
        "target_train_images": int(class_counts[TARGET_IDX]),
        "min_class_count": int(class_counts.min()), "max_class_count": int(class_counts.max()),
        "binary_train_pos_neg": [len(pos_tr), len(neg_tr)],
        "binary_val_pos_neg": [len(pos_va), len(neg_va)],
        "binary_test_pos_neg": [len(pos_te), len(neg_te)],
        "independent_verification_images": len(indep_items),
        "independent_dataset": CONFIG["kaggle_indep_dataset"],
        "possible_leakage_notes": [
            "The official Oxford-102 split is unusually small for train/val "
            "(~10 images/class each) and large for test (~60 images/class). "
            "Following common practice in the Oxford-102 literature, we pool "
            "the official train+val (~20 images/class) and re-split it 80/20 "
            "into an effective train/val, leaving the official test split "
            "completely untouched as the held-out test set -- every image "
            "still belongs to exactly one of {train, val, test}.",
            "The independent verification set is sourced from an entirely "
            "different collection (Bing Images, house-plant photography) and "
            "shares no images with Oxford-102; it is used only at evaluation "
            "time, never for training or unlearning, so it cannot leak.",
            "Negative-pool sampling for the binary task draws a small, fixed "
            "number of images per non-target class per split, with disjoint "
            "seeds across train/val/test to avoid cross-split duplication.",
        ],
    }
    with open(DATASET_REPORT, "w") as f:
        f.write(json.dumps(report, indent=2))
    print("=" * 80)
    print("[data] DATASET REPORT")
    print(json.dumps(report, indent=2))
    print("=" * 80)

    return dict(
        multi_train=multi_train, multi_val=multi_val, multi_test=multi_test,
        binary_train=binary_train, binary_val=binary_val, binary_test=binary_test,
        forget_set=forget_set, retain_set=retain_set, indep_set=indep_set,
        class_counts=class_counts, report=report,
    )


def loaders(ds, batch_size=None, shuffle=False):
    return DataLoader(
        ds,
        batch_size=batch_size or CONFIG["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


# Architectures
def conv_bn_act(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, p, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class BasicCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_act(3, 32), conv_bn_act(32, 32), nn.MaxPool2d(2),
            conv_bn_act(32, 64), conv_bn_act(64, 64), nn.MaxPool2d(2),
            conv_bn_act(64, 128), conv_bn_act(128, 128), nn.MaxPool2d(2),
            conv_bn_act(128, 256), conv_bn_act(256, 256), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Sequential()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = conv_bn_act(3, 32)
        self.layer1 = nn.Sequential(ResBlock(32, 64, 2), ResBlock(64, 64, 1))
        self.layer2 = nn.Sequential(ResBlock(64, 128, 2), ResBlock(128, 128, 1))
        self.layer3 = nn.Sequential(ResBlock(128, 256, 2), ResBlock(256, 256, 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)


class DenseBlock(nn.Module):
    def __init__(self, cin, growth, n_layers):
        super().__init__()
        self.layers = nn.ModuleList()
        c = cin
        for _ in range(n_layers):
            self.layers.append(conv_bn_act(c, growth))
            c += growth
        self.out_channels = c

    def forward(self, x):
        feats = [x]
        for layer in self.layers:
            out = layer(torch.cat(feats, dim=1))
            feats.append(out)
        return torch.cat(feats, dim=1)


class DenseCNN(nn.Module):
    def __init__(self, num_classes, growth=24, n_layers=4):
        super().__init__()
        self.stem = conv_bn_act(3, 32)
        self.db1 = DenseBlock(32, growth, n_layers)
        self.tr1 = nn.Sequential(conv_bn_act(self.db1.out_channels, 64, k=1, p=0), nn.MaxPool2d(2))
        self.db2 = DenseBlock(64, growth, n_layers)
        self.tr2 = nn.Sequential(conv_bn_act(self.db2.out_channels, 128, k=1, p=0), nn.MaxPool2d(2))
        self.db3 = DenseBlock(128, growth, n_layers)
        self.tr3 = nn.Sequential(conv_bn_act(self.db3.out_channels, 256, k=1, p=0), nn.MaxPool2d(2))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.tr1(self.db1(x))
        x = self.tr2(self.db2(x))
        x = self.tr3(self.db3(x))
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)


class SEBlock(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc1 = nn.Linear(c, max(c // r, 4))
        self.fc2 = nn.Linear(max(c // r, 4), c)

    def forward(self, x):
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s)).view(b, c, 1, 1)
        return x * s


class DWSepConv(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pointwise = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = F.relu(self.bn1(self.depthwise(x)), inplace=True)
        x = F.relu(self.bn2(self.pointwise(x)), inplace=True)
        return x


class SepAttnCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = conv_bn_act(3, 32)
        self.block1 = nn.Sequential(DWSepConv(32, 64, 2), SEBlock(64))
        self.block2 = nn.Sequential(DWSepConv(64, 128, 2), SEBlock(128))
        self.block3 = nn.Sequential(DWSepConv(128, 256, 2), SEBlock(256))
        self.block4 = nn.Sequential(DWSepConv(256, 256, 2), SEBlock(256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x); x = self.block2(x); x = self.block3(x); x = self.block4(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)


class InceptionLite(nn.Module):
    def __init__(self, cin, cout_branch):
        super().__init__()
        self.b1 = conv_bn_act(cin, cout_branch, k=1, p=0)
        self.b3 = nn.Sequential(conv_bn_act(cin, cout_branch, k=1, p=0), conv_bn_act(cout_branch, cout_branch, k=3, p=1))
        self.b5 = nn.Sequential(conv_bn_act(cin, cout_branch, k=1, p=0), conv_bn_act(cout_branch, cout_branch, k=5, p=2))
        self.bp = nn.Sequential(nn.MaxPool2d(3, 1, 1), conv_bn_act(cin, cout_branch, k=1, p=0))
        self.out_channels = cout_branch * 4

    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.bp(x)], dim=1)


class CBAM(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, max(c // r, 4)), nn.ReLU(inplace=True), nn.Linear(max(c // r, 4), c))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        b, c, h, w = x.shape
        avg = self.mlp(x.mean(dim=(2, 3)))
        mx = self.mlp(x.amax(dim=(2, 3)))
        chan_att = torch.sigmoid(avg + mx).view(b, c, 1, 1)
        x = x * chan_att
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        spa_att = torch.sigmoid(self.spatial(torch.cat([avg_map, max_map], dim=1)))
        return x * spa_att


class MultiScaleCBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = conv_bn_act(3, 32)
        self.inc1 = InceptionLite(32, 24)
        self.cbam1 = CBAM(96)
        self.pool1 = nn.MaxPool2d(2)
        self.inc2 = InceptionLite(96, 48)
        self.cbam2 = CBAM(192)
        self.pool2 = nn.MaxPool2d(2)
        self.reduce = conv_bn_act(192, 256, k=1, p=0)
        self.pool3 = nn.MaxPool2d(2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.cbam1(self.inc1(x)))
        x = self.pool2(self.cbam2(self.inc2(x)))
        x = self.pool3(self.reduce(x))
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)


ARCHS = OrderedDict([
    ("BasicCNN", BasicCNN),
    ("ResCNN", ResCNN),
    ("DenseCNN", DenseCNN),
    ("SepAttnCNN", SepAttnCNN),
    ("MultiScaleCBAM", MultiScaleCBAM),
])


def count_params(model):
    return sum(p.numel() for p in unwrap(model).parameters())


# Generic supervised training loop
def train_supervised(run_id, model, train_ds, val_ds, num_classes, epochs, lr, seed):
    set_seed(seed)
    model = to_parallel(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    best_val_acc = -1.0
    epochs_no_improve = 0
    history = []
    state = load_checkpoint(run_id, model, optimizer)
    if state is not None:
        start_epoch = state["epoch"] + 1
        best_val_acc = state["extra"].get("best_val_acc", -1.0)
        history = state["extra"].get("history", [])
        print(f"[train:{run_id}] resumed from epoch {start_epoch}")

    tr_loader = loaders(train_ds, shuffle=True)
    va_loader = loaders(val_ds, shuffle=False)

    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * xb.size(0)
            run_correct += (out.argmax(1) == yb).sum().item()
            run_n += xb.size(0)
        scheduler.step()
        train_loss = run_loss / max(run_n, 1)
        train_acc = run_correct / max(run_n, 1)

        model.eval()
        vloss, vcorrect, vn = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                loss = criterion(out, yb)
                vloss += loss.item() * xb.size(0)
                vcorrect += (out.argmax(1) == yb).sum().item()
                vn += xb.size(0)
        val_loss = vloss / max(vn, 1)
        val_acc = vcorrect / max(vn, 1)

        row = dict(run_id=run_id, epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   val_loss=val_loss, val_acc=val_acc, elapsed_sec=time.time() - t0)
        history.append(row)
        append_epoch_log(row)
        print(f"[train:{run_id}] epoch {epoch+1}/{epochs} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        improved = val_acc > best_val_acc
        best_val_acc = max(best_val_acc, val_acc)
        epochs_no_improve = 0 if improved else epochs_no_improve + 1
        save_checkpoint(run_id, model, optimizer, epoch,
                         extra={"best_val_acc": best_val_acc, "history": history})
        if epochs_no_improve >= CONFIG["es_patience"]:
            print(f"[train:{run_id}] early stopping at epoch {epoch+1}")
            break

    total_time = time.time() - t0
    return model, history, best_val_acc, total_time


def append_epoch_log(row):
    header = not os.path.exists(EPOCHLOG_CSV)
    pd.DataFrame([row]).to_csv(EPOCHLOG_CSV, mode="a", header=header, index=False)


# Unlearning methods
def _clone_model(model):
    m = copy.deepcopy(unwrap(model)).to(DEVICE)
    return m


def unlearn_gradient_ascent(model, forget_ds, retain_ds, epochs, lr):
    model = to_parallel(_clone_model(model))
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    f_loader = loaders(forget_ds, shuffle=True)
    for ep in range(epochs):
        model.train()
        for xb, yb in f_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = -crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    return model


def unlearn_finetune_retain(model, forget_ds, retain_ds, epochs, lr):
    model = to_parallel(_clone_model(model))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    r_loader = loaders(retain_ds, shuffle=True)
    for ep in range(epochs):
        model.train()
        for xb, yb in r_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    return model


def unlearn_scrub(model, forget_ds, retain_ds, epochs, lr, kd_temp=4.0, alpha=0.5):
    teacher = _clone_model(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = to_parallel(_clone_model(model))
    opt = torch.optim.AdamW(student.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    f_loader = loaders(forget_ds, shuffle=True)
    r_loader = loaders(retain_ds, shuffle=True)

    def kd_loss(s_logits, t_logits):
        s = F.log_softmax(s_logits / kd_temp, dim=1)
        t = F.softmax(t_logits / kd_temp, dim=1)
        return F.kl_div(s, t, reduction="batchmean") * (kd_temp ** 2)

    for ep in range(epochs):
        student.train()
        r_iter = iter(r_loader)
        for xf, yf in f_loader:
            xf = xf.to(DEVICE)
            with torch.no_grad():
                t_out_f = teacher(xf)
            s_out_f = student(xf)
            loss_forget = -kd_loss(s_out_f, t_out_f)

            try:
                xr, yr = next(r_iter)
            except StopIteration:
                r_iter = iter(r_loader)
                xr, yr = next(r_iter)
            xr, yr = xr.to(DEVICE), yr.to(DEVICE)
            with torch.no_grad():
                t_out_r = teacher(xr)
            s_out_r = student(xr)
            loss_retain = kd_loss(s_out_r, t_out_r) + ce(s_out_r, yr)

            loss = alpha * loss_forget + (1 - alpha) * loss_retain
            opt.zero_grad()
            loss.backward()
            opt.step()
    return student


def unlearn_salun(model, forget_ds, retain_ds, epochs, lr, sparsity=0.5):
    base = _clone_model(model)
    base_wrapped = to_parallel(base)
    crit = nn.CrossEntropyLoss()

    base_wrapped.zero_grad()
    f_loader_small = loaders(forget_ds, shuffle=True)
    n_batches_for_saliency = min(10, max(1, len(f_loader_small)))
    it = iter(f_loader_small)
    for _ in range(n_batches_for_saliency):
        try:
            xb, yb = next(it)
        except StopIteration:
            break
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        loss = crit(base_wrapped(xb), yb)
        loss.backward()
    saliency = {n: p.grad.detach().abs().clone() if p.grad is not None else torch.zeros_like(p)
                for n, p in unwrap(base_wrapped).named_parameters()}
    all_vals = torch.cat([v.flatten() for v in saliency.values()])
    k = int(len(all_vals) * sparsity)
    threshold = torch.topk(all_vals, k, largest=True).values.min() if k > 0 else float("inf")
    mask = {n: (v >= threshold).float() for n, v in saliency.items()}

    opt = torch.optim.SGD(base_wrapped.parameters(), lr=lr, momentum=0.9)
    f_loader = loaders(forget_ds, shuffle=True)
    r_loader = loaders(retain_ds, shuffle=True)
    n_classes = NUM_CLASSES_MULTI

    for ep in range(epochs):
        base_wrapped.train()
        for xb, yb in f_loader:
            xb = xb.to(DEVICE)
            rand_labels = torch.randint(0, n_classes, (xb.size(0),), device=DEVICE)
            opt.zero_grad()
            loss = crit(base_wrapped(xb), rand_labels)
            loss.backward()
            with torch.no_grad():
                for n, p in unwrap(base_wrapped).named_parameters():
                    if p.grad is not None:
                        p.grad.mul_(mask[n])
            opt.step()
        for xb, yb in r_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(base_wrapped(xb), yb)
            loss.backward()
            with torch.no_grad():
                for n, p in unwrap(base_wrapped).named_parameters():
                    if p.grad is not None:
                        p.grad.mul_(mask[n])
            opt.step()
    return base_wrapped


def unlearn_unsir(model, forget_ds, retain_ds, epochs, lr, noise_epochs=5, img_shape=(3, IMG_SIZE, IMG_SIZE)):
    m = to_parallel(_clone_model(model))
    crit = nn.CrossEntropyLoss()

    m.eval()
    noise = torch.randn(1, *img_shape, device=DEVICE, requires_grad=True)
    noise_opt = torch.optim.Adam([noise], lr=0.1)
    f_loader = loaders(forget_ds, shuffle=True)
    dummy_label = torch.tensor([TARGET_IDX], device=DEVICE)
    for _ in range(noise_epochs):
        noise_opt.zero_grad()
        out = m(noise.clamp(-3, 3))
        loss = crit(out, dummy_label)
        loss.backward()
        noise_opt.step()
    learned_noise = noise.detach().clamp(-3, 3)
    m.train()

    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    for xb, yb in f_loader:
        xb = xb.to(DEVICE)
        batch_noise = learned_noise.repeat(xb.size(0), 1, 1, 1)
        mixed = 0.6 * xb + 0.4 * batch_noise
        rand_labels = torch.randint(0, NUM_CLASSES_MULTI, (xb.size(0),), device=DEVICE)
        opt.zero_grad()
        loss = crit(m(mixed), rand_labels)
        loss.backward()
        opt.step()
        break

    r_loader = loaders(retain_ds, shuffle=True)
    for ep in range(epochs):
        m.train()
        for xb, yb in r_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(m(xb), yb)
            loss.backward()
            opt.step()
    return m


UNLEARN_METHODS = OrderedDict([
    ("GradientAscent", unlearn_gradient_ascent),
    ("RetainFinetune", unlearn_finetune_retain),
    ("SCRUB", unlearn_scrub),
    ("SalUn", unlearn_salun),
    ("UNSIR_ImpairRepair", unlearn_unsir),
])


# Metrics
@torch.no_grad()
def get_logits_labels(model, ds, binary=False):
    model.eval()
    loader = loaders(ds, shuffle=False)
    all_logits, all_labels = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        out = model(xb)
        all_logits.append(out.cpu())
        all_labels.append(yb)
    return torch.cat(all_logits), torch.cat(all_labels)


def ece_score(probs, labels, n_bins=15):
    confidences, preds = probs.max(1)
    correct = (preds == labels).float()
    bins = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() > 0:
            acc_bin = correct[mask].mean().item()
            conf_bin = confidences[mask].mean().item()
            ece += (mask.float().mean().item()) * abs(acc_bin - conf_bin)
    return ece


def evaluate_multiclass(model, ds):
    logits, labels = get_logits_labels(model, ds)
    probs = F.softmax(logits, dim=1)
    preds = probs.argmax(1)
    y, p = labels.numpy(), preds.numpy()
    metrics = {
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "f1_macro": f1_score(y, p, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, p, average="weighted", zero_division=0),
        "precision_macro": precision_score(y, p, average="macro", zero_division=0),
        "recall_macro": recall_score(y, p, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, p),
        "cohen_kappa": cohen_kappa_score(y, p),
        "hamming_loss": hamming_loss(y, p),
        "jaccard_macro": jaccard_score(y, p, average="macro", zero_division=0),
        "ece": ece_score(probs, labels),
        "log_loss": log_loss(y, probs.numpy(), labels=list(range(probs.shape[1]))),
    }
    try:
        metrics["top5_accuracy"] = top_k_accuracy_score(
            y, probs.numpy(), k=5, labels=list(range(probs.shape[1]))
        )
    except Exception:
        metrics["top5_accuracy"] = float("nan")
    target_mask = (y == TARGET_IDX)
    if target_mask.sum() > 0:
        metrics["target_class_recall"] = float((p[target_mask] == TARGET_IDX).mean())
    else:
        metrics["target_class_recall"] = float("nan")
    return metrics, probs.numpy(), y, p


def evaluate_binary(model, ds):
    logits, labels = get_logits_labels(model, ds, binary=True)
    probs = F.softmax(logits, dim=1)
    if probs.shape[1] > 2:
        p_target = probs[:, TARGET_IDX]
        p_rest = 1 - p_target
        bin_probs = torch.stack([p_rest, p_target], dim=1)
    else:
        bin_probs = probs
    preds = bin_probs.argmax(1)
    y, p = labels.numpy(), preds.numpy()
    pr = bin_probs[:, 1].numpy()
    out = {
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "f1": f1_score(y, p, zero_division=0),
        "precision": precision_score(y, p, zero_division=0),
        "recall": recall_score(y, p, zero_division=0),
        "mcc": matthews_corrcoef(y, p) if len(set(y)) > 1 else float("nan"),
        "cohen_kappa": cohen_kappa_score(y, p),
    }
    try:
        out["roc_auc"] = roc_auc_score(y, pr) if len(set(y)) > 1 else float("nan")
    except Exception:
        out["roc_auc"] = float("nan")
    return out, pr, y


def forgetting_metrics(model, forget_ds):
    metrics, probs, y, p = evaluate_multiclass(model, forget_ds)
    return {"forget_set_accuracy": metrics["accuracy"], "forget_set_f1_macro": metrics["f1_macro"]}


def parameter_change_norm(model_before, model_after):
    b = dict(unwrap(model_before).named_parameters())
    a = dict(unwrap(model_after).named_parameters())
    total = 0.0
    for n in b:
        total += (a[n].detach() - b[n].detach()).pow(2).sum().item()
    return math.sqrt(total)


def membership_inference_attack(model, member_ds, nonmember_ds):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="none")

    def per_sample_loss(ds):
        loader = loaders(ds, shuffle=False)
        losses = []
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                losses.append(crit(out, yb).cpu())
        return torch.cat(losses).numpy()

    member_loss = per_sample_loss(member_ds)
    nonmember_loss = per_sample_loss(nonmember_ds)
    scores = np.concatenate([-member_loss, -nonmember_loss])
    labels = np.concatenate([np.ones_like(member_loss), np.zeros_like(nonmember_loss)])
    try:
        auc = roc_auc_score(labels, scores)
    except Exception:
        auc = float("nan")
    return {"mia_auc": auc}


def paired_stat_test(values_a, values_b):
    if len(values_a) < 2 or len(values_a) != len(values_b):
        return {"t_stat": float("nan"), "t_pvalue": float("nan"),
                "wilcoxon_stat": float("nan"), "wilcoxon_pvalue": float("nan")}
    t_stat, t_p = stats.ttest_rel(values_a, values_b)
    try:
        w_stat, w_p = stats.wilcoxon(values_a, values_b)
    except Exception:
        w_stat, w_p = float("nan"), float("nan")
    return {"t_stat": t_stat, "t_pvalue": t_p, "wilcoxon_stat": w_stat, "wilcoxon_pvalue": w_p}


# Results logging
def append_metrics_row(row):
    header = not os.path.exists(METRICS_CSV)
    pd.DataFrame([row]).to_csv(METRICS_CSV, mode="a", header=header, index=False)
    print("[metrics] " + json.dumps(row, default=str))


# Plotting
def show_and_save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(fig)
    return path


def plot_dataset_grid(ds, name_lookup, title, fname, n=16):
    idxs = random.sample(range(len(ds)), min(n, len(ds)))
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    for ax, idx in zip(axes.flat, idxs):
        img, label = ds[idx]
        if isinstance(img, torch.Tensor):
            img = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(name_lookup(label), fontsize=8)
        ax.axis("off")
    for ax in axes.flat[len(idxs):]:
        ax.axis("off")
    fig.suptitle(title)
    return show_and_save(fig, fname)


def plot_class_distribution(class_counts, fname="class_distribution.png"):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(class_counts)), class_counts, color="steelblue")
    ax.bar([TARGET_IDX], [class_counts[TARGET_IDX]], color="crimson", label="target class")
    ax.set_xlabel("class index"); ax.set_ylabel("train images"); ax.legend()
    ax.set_title("Oxford-102 Flowers -- class distribution (train split)")
    return show_and_save(fig, fname)


def plot_training_curves(history, title, fname):
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["epoch"], df["train_loss"], label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].plot(df["epoch"], df["train_acc"], label="train")
    axes[1].plot(df["epoch"], df["val_acc"], label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.suptitle(title)
    return show_and_save(fig, fname)


def plot_grouped_bar(categories, series_dict, ylabel, title, fname):
    fig, ax = plt.subplots(figsize=(9, 5))
    n_series = len(series_dict)
    width = 0.8 / max(n_series, 1)
    x = np.arange(len(categories))
    for i, (label, vals) in enumerate(series_dict.items()):
        ax.bar(x + i * width, vals, width=width, label=label)
    ax.set_xticks(x + width * (n_series - 1) / 2)
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend()
    return show_and_save(fig, fname)


def plot_confusion(y_true, y_pred, labels_subset, label_names, title, fname):
    cm = confusion_matrix(y_true, y_pred, labels=labels_subset)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels_subset))); ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels_subset))); ax.set_yticklabels(label_names, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return show_and_save(fig, fname)


def plot_calibration(probs, labels, title, fname, n_bins=10):
    confidences, preds = probs.max(1)
    correct = (preds == labels).float()
    bins = np.linspace(0, 1, n_bins + 1)
    accs, confs = [], []
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() > 0:
            accs.append(correct[mask].mean().item())
            confs.append(confidences[mask].mean().item())
        else:
            accs.append(np.nan); confs.append((bins[i] + bins[i + 1]) / 2)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.plot(confs, accs, marker="o", label="model")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(title); ax.legend()
    return show_and_save(fig, fname)


def plot_roc(y_true, scores, title, fname):
    fig, ax = plt.subplots(figsize=(5, 5))
    try:
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    except Exception:
        pass
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(title); ax.legend()
    return show_and_save(fig, fname)


SAVED_PLOTS = []


def track_plot(path):
    SAVED_PLOTS.append(path)


# Experiment orchestration
def run_id_for(kind, arch, extra=""):
    return f"{kind}__{arch}__{extra}".strip("_")


def phase_A_multiclass(data):
    results = {}
    for arch_name, ctor in ARCHS.items():
        seed_accs, best_state_for_arch = [], None
        for s in range(CONFIG["n_seeds_main"]):
            seed = CONFIG["seed_base"] + s
            rid = run_id_for("multiclass", arch_name, f"seed{seed}")
            if is_done(rid):
                print(f"[skip] {rid} already completed")
                info = REGISTRY[rid]
                seed_accs.append(info["val_acc"])
                continue
            cleanup_cuda()
            model = ctor(NUM_CLASSES_MULTI)
            model, hist, best_val_acc, train_time = train_supervised(
                rid, model, data["multi_train"], data["multi_val"],
                NUM_CLASSES_MULTI, CONFIG["epochs_multiclass"], CONFIG["lr"], seed
            )
            test_metrics, probs, y, p = evaluate_multiclass(model, data["multi_test"])
            row = dict(phase="A_multiclass", arch=arch_name, seed=seed, run_id=rid,
                       n_params=count_params(model), train_time_sec=train_time,
                       val_acc=best_val_acc, **{f"test_{k}": v for k, v in test_metrics.items()})
            append_metrics_row(row)
            mark_done(rid, {"val_acc": best_val_acc, "train_time": train_time})
            seed_accs.append(best_val_acc)
            if s == 0:
                track_plot(plot_training_curves(hist, f"{arch_name} -- multiclass pretraining", f"curves_multiclass_{arch_name}.png"))
                labels_subset = [TARGET_IDX] + [i for i in range(NUM_CLASSES_MULTI) if i != TARGET_IDX][:9]
                names_subset = [FLOWER_NAMES[i] for i in labels_subset]
                track_plot(plot_confusion(y, p, labels_subset, names_subset,
                                           f"{arch_name}: confusion (target + 9 others)",
                                           f"confusion_multiclass_{arch_name}.png"))
        results[arch_name] = dict(mean_val_acc=float(np.mean(seed_accs)), seed_accs=seed_accs)
    best_arch = max(results, key=lambda k: results[k]["mean_val_acc"])
    print(f"[phaseA] best architecture by mean val_acc: {best_arch} -> {results[best_arch]}")
    return results, best_arch


def phase_B_scratch_binary(data):
    results = {}
    for arch_name, ctor in ARCHS.items():
        seed_accs = []
        for s in range(CONFIG["n_seeds_main"]):
            seed = CONFIG["seed_base"] + 100 + s
            rid = run_id_for("scratch_binary", arch_name, f"seed{seed}")
            if is_done(rid):
                seed_accs.append(REGISTRY[rid]["val_acc"])
                continue
            model = ctor(2)
            model, hist, best_val_acc, train_time = train_supervised(
                rid, model, data["binary_train"], data["binary_val"],
                2, CONFIG["epochs_binary_scratch"], CONFIG["lr"], seed
            )
            test_metrics, pr, y = evaluate_binary(model, data["binary_test"])
            indep_metrics = {}
            if data["indep_set"] is not None:
                indep_metrics, _, _ = evaluate_binary(model, data["indep_set"])
            row = dict(phase="B_scratch_binary", arch=arch_name, seed=seed, run_id=rid,
                       n_params=count_params(model), train_time_sec=train_time,
                       val_acc=best_val_acc, **{f"test_{k}": v for k, v in test_metrics.items()},
                       **{f"indep_{k}": v for k, v in indep_metrics.items()})
            append_metrics_row(row)
            mark_done(rid, {"val_acc": best_val_acc, "train_time": train_time})
            seed_accs.append(best_val_acc)
            if s == 0:
                track_plot(plot_training_curves(hist, f"{arch_name} -- from-scratch target-only (binary)", f"curves_scratch_{arch_name}.png"))
        results[arch_name] = dict(mean_val_acc=float(np.mean(seed_accs)), seed_accs=seed_accs)
    return results


def phase_C_unlearning(data, best_arch):
    results = {}
    for method_name, fn in UNLEARN_METHODS.items():
        seed_metrics = []
        for s in range(CONFIG["n_seeds_main"]):
            seed = CONFIG["seed_base"] + 200 + s
            rid = run_id_for("unlearn", best_arch, f"{method_name}_seed{seed}")
            set_seed(seed)
            src_rid = run_id_for("multiclass", best_arch, f"seed{CONFIG['seed_base'] + s}")
            src_model = ARCHS[best_arch](NUM_CLASSES_MULTI)
            src_model = to_parallel(src_model)
            state = load_checkpoint(src_rid, src_model)
            if state is None:
                print(f"[warn] source checkpoint {src_rid} missing, skipping {rid}")
                continue
            model_before = copy.deepcopy(unwrap(src_model)).to(DEVICE)

            t0 = time.time()
            unlearned = fn(src_model, data["forget_set"], data["retain_set"],
                            CONFIG["epochs_unlearn"], CONFIG["lr"])
            unlearn_time = time.time() - t0
            save_checkpoint(rid, unlearned, None, 0, extra={})

            bin_metrics, pr, y = evaluate_binary(unlearned, data["binary_test"])
            indep_metrics = {}
            if data["indep_set"] is not None:
                indep_metrics, _, _ = evaluate_binary(unlearned, data["indep_set"])
            forget_metrics = forgetting_metrics(unlearned, data["forget_set"])
            pnorm = parameter_change_norm(model_before, unlearned)
            mia_member_n = min(500, len(data["forget_set"]))
            mia = membership_inference_attack(
                unlearned,
                Subset(data["forget_set"], list(range(mia_member_n))),
                data["multi_test"],
            )
            row = dict(phase="C_unlearning", arch=best_arch, method=method_name, seed=seed, run_id=rid,
                       unlearn_time_sec=unlearn_time, param_change_l2=pnorm,
                       **{f"target_{k}": v for k, v in bin_metrics.items()},
                       **{f"indep_{k}": v for k, v in indep_metrics.items()},
                       **forget_metrics, **mia)
            append_metrics_row(row)
            mark_done(rid, {"target_acc": bin_metrics["accuracy"]})
            seed_metrics.append(row)
            if s == 0:
                track_plot(plot_roc(y, pr, f"{method_name} on {best_arch}: target-vs-rest ROC", f"roc_{method_name}.png"))
        results[method_name] = seed_metrics
    return results


def phase_D_arch_sensitivity(data, best_method, best_arch):
    rows = []
    for arch_name, ctor in ARCHS.items():
        if arch_name == best_arch:
            continue
        seed = CONFIG["seed_base"]
        src_rid = run_id_for("multiclass", arch_name, f"seed{seed}")
        src_model = to_parallel(ctor(NUM_CLASSES_MULTI))
        state = load_checkpoint(src_rid, src_model)
        if state is None:
            continue
        rid = run_id_for("unlearn_ablation", arch_name, best_method)
        t0 = time.time()
        unlearned = UNLEARN_METHODS[best_method](src_model, data["forget_set"], data["retain_set"],
                                                   CONFIG["epochs_unlearn"], CONFIG["lr"])
        unlearn_time = time.time() - t0
        bin_metrics, _, _ = evaluate_binary(unlearned, data["binary_test"])
        row = dict(phase="D_arch_sensitivity", arch=arch_name, method=best_method,
                   unlearn_time_sec=unlearn_time, **{f"target_{k}": v for k, v in bin_metrics.items()})
        append_metrics_row(row)
        rows.append(row)
    return rows


# Final comparison
def final_hypothesis_check(metrics_df):
    scratch = metrics_df[metrics_df["phase"] == "B_scratch_binary"].copy()
    unlearn = metrics_df[metrics_df["phase"] == "C_unlearning"].copy()

    if scratch.empty or unlearn.empty:
        print("[final] insufficient data for hypothesis check.")
        return

    if "method" not in unlearn.columns:
        print("[final] WARNING: 'method' column missing from metrics.csv.")
        print("[final] Recovering unlearning method from run_id...")

        def recover_method_from_run_id(run_id):
            if pd.isna(run_id):
                return "Unknown"

            run_id = str(run_id)

            for method_name in UNLEARN_METHODS.keys():
                if method_name in run_id:
                    return method_name

            return "Unknown"

        if "run_id" in unlearn.columns:
            unlearn["method"] = unlearn["run_id"].apply(
                recover_method_from_run_id
            )
        else:
            print("[final] ERROR: neither 'method' nor 'run_id' exists.")
            print("[final] Skipping hypothesis check.")
            return

    if "target_accuracy" not in unlearn.columns:
        possible_target_cols = [
            "target_acc",
            "test_accuracy",
            "accuracy",
        ]

        found_col = next(
            (c for c in possible_target_cols if c in unlearn.columns),
            None
        )

        if found_col is None:
            print("[final] ERROR: could not find target accuracy column.")
            print("[final] Available columns:")
            print(list(unlearn.columns))
            return

        print(
            f"[final] WARNING: 'target_accuracy' missing; "
            f"using '{found_col}' instead."
        )
        unlearn["target_accuracy"] = pd.to_numeric(
            unlearn[found_col], errors="coerce"
        )

    if "test_accuracy" not in scratch.columns:
        print("[final] ERROR: 'test_accuracy' missing from scratch results.")
        print("[final] Available columns:")
        print(list(scratch.columns))
        return

    if "val_acc" not in scratch.columns:
        print("[final] ERROR: 'val_acc' missing from scratch results.")
        return

    scratch["val_acc"] = pd.to_numeric(
        scratch["val_acc"], errors="coerce"
    )
    scratch["test_accuracy"] = pd.to_numeric(
        scratch["test_accuracy"], errors="coerce"
    )
    unlearn["target_accuracy"] = pd.to_numeric(
        unlearn["target_accuracy"], errors="coerce"
    )

    scratch_best_arch = (
        scratch.groupby("arch")["val_acc"]
        .mean()
        .idxmax()
    )

    scratch_vals = (
        scratch[scratch["arch"] == scratch_best_arch]["test_accuracy"]
        .dropna()
        .tolist()
    )

    if len(scratch_vals) == 0:
        print("[final] ERROR: no valid scratch test-accuracy values.")
        return

    summary_rows = []

    for method, grp in unlearn.groupby("method"):
        unlearn_vals = (
            grp["target_accuracy"]
            .dropna()
            .tolist()
        )

        if len(unlearn_vals) == 0:
            continue

        if len(unlearn_vals) == len(scratch_vals):
            test = paired_stat_test(
                unlearn_vals,
                scratch_vals[:len(unlearn_vals)]
            )
        else:
            test = {
                "t_stat": float("nan"),
                "t_pvalue": float("nan"),
                "wilcoxon_stat": float("nan"),
                "wilcoxon_pvalue": float("nan"),
            }

        summary_rows.append(
            dict(
                method=method,
                mean_scratch_target_acc=float(np.mean(scratch_vals)),
                mean_unlearned_target_acc=float(np.mean(unlearn_vals)),
                gap=float(
                    np.mean(unlearn_vals) - np.mean(scratch_vals)
                ),
                n_unlearned=len(unlearn_vals),
                n_scratch=len(scratch_vals),
                **test,
            )
        )

    if not summary_rows:
        print("[final] No valid unlearning results available.")
        return

    summary_df = pd.DataFrame(summary_rows)

    summary_path = os.path.join(
        OUTPUT_DIR,
        "hypothesis_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("=" * 80)
    print(
        "[final] HYPOTHESIS SUMMARY "
        "(unlearned vs. from-scratch target model)"
    )
    print(summary_df.to_string(index=False))
    print("=" * 80)

    at_par_or_better = (
        summary_df["gap"] >= -0.02
    ).any()

    if at_par_or_better:
        print(
            "[final] >>> At least one unlearning method is AT PAR "
            "(within 2pp) or BETTER than the from-scratch target model. "
            "Objective MET."
        )
    else:
        print(
            "[final] >>> No unlearning method reached the from-scratch "
            "target model's performance in this run. Objective NOT met "
            "-- do not draft a paper from this result yet; investigate "
            "architecture, epoch budget, hyperparameters, or method choice first."
        )

    return summary_df

# Main
def main():
    print(f"[main] started at {datetime.now().isoformat()}")
    print(json.dumps(CONFIG, indent=2))

    data = build_all_data()

    track_plot(plot_dataset_grid(data["multi_train"], lambda l: FLOWER_NAMES[l],
                                  "Oxford-102 Flowers -- random training samples",
                                  "dataset_grid_multiclass.png"))
    if len(data["retain_set"]) > 0:
        track_plot(plot_dataset_grid(data["retain_set"], lambda l: "bird of paradise",
                                      "Target class samples (Oxford-102 source)",
                                      "dataset_grid_target_oxford.png", n=min(16, len(data["retain_set"]))))
    if data["indep_set"] is not None and len(data["indep_set"]) > 0:
        track_plot(plot_dataset_grid(data["indep_set"], lambda l: "bird of paradise (independent)",
                                      "Target class samples (independent Kaggle source)",
                                      "dataset_grid_target_independent.png", n=min(16, len(data["indep_set"]))))
    track_plot(plot_class_distribution(data["class_counts"]))

    resA, best_arch = phase_A_multiclass(data)
    resB = phase_B_scratch_binary(data)
    resC = phase_C_unlearning(data, best_arch)

    method_means = {m: float(np.mean([r["target_accuracy"] for r in rows])) if rows else -1
                    for m, rows in resC.items()}
    best_method = max(method_means, key=method_means.get)
    print(f"[phaseC] best unlearning method: {best_method} -> {method_means}")
    resD = phase_D_arch_sensitivity(data, best_method, best_arch)

    arch_names = list(ARCHS.keys())
    track_plot(plot_grouped_bar(
        arch_names,
        {"multiclass val_acc": [resA[a]["mean_val_acc"] for a in arch_names],
         "scratch-binary val_acc": [resB[a]["mean_val_acc"] for a in arch_names]},
        "accuracy", "Architecture comparison: multiclass vs. from-scratch target task",
        "architecture_comparison.png"))

    method_names = list(UNLEARN_METHODS.keys())
    track_plot(plot_grouped_bar(
        method_names,
        {"target accuracy": [method_means[m] for m in method_names]},
        "target-vs-rest accuracy", f"Unlearning method comparison (architecture: {best_arch})",
        "unlearning_method_comparison.png"))

    metrics_df = pd.read_csv(METRICS_CSV) if os.path.exists(METRICS_CSV) else pd.DataFrame()
    if not metrics_df.empty:
        final_hypothesis_check(metrics_df)

    print("=" * 80)
    print("[final] METRICS TABLE (also saved to metrics.csv)")
    if not metrics_df.empty:
        print(metrics_df.to_string(index=False))
    print("=" * 80)
    print(f"[final] {len(SAVED_PLOTS)} plots saved to {OUTPUT_DIR}:")
    for p in SAVED_PLOTS:
        print("   -", p)

    matplotlib.use("Agg")
    for p in SAVED_PLOTS:
        try:
            img = plt.imread(p)
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(os.path.basename(p), fontsize=9)
            plt.show()
            plt.close(fig)
        except Exception as e:
            print(f"[final] could not re-display {p}: {e}")

    out_size_mb = sum(os.path.getsize(os.path.join(dp, f))
                       for dp, _, fs in os.walk(OUTPUT_DIR) for f in fs) / (1024 ** 2)
    print(f"[final] total OUTPUT_DIR size: {out_size_mb:.2f} MB (checkpoints live in {CKPT_DIR}, "
          f"which is NOT part of the persisted Kaggle output)")
    print(f"[main] finished at {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
