import os
import glob
import zipfile
import argparse
import gc
from collections import defaultdict

import gdown
import torch
from tqdm.auto import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead
from torchmetrics.detection.mean_ap import MeanAveragePrecision

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

WORK_DIR = os.environ.get("WORK_DIR", "/workspace")
DATA_ROOT = os.path.join(WORK_DIR, "data")
VAL_ZIP = os.path.join(DATA_ROOT, "visdrone_vid_val.zip")
VAL_ZIP_ID = os.environ.get("VISDRONE_VAL_ZIP_ID", "")
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 4))

VISDRONE_CLASSES = {
    0: "ignored", 1: "pedestrian", 2: "people", 3: "bicycle", 4: "car",
    5: "van", 6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus",
    10: "motor", 11: "others",
}

TASK_CLASSES = {
    0: [4],
    1: [5],
    2: [6],
    3: [9],
    4: [1],
    5: [2]
}

LABEL_REMAP = {
    4: 1,
    5: 2,
    6: 3,
    9: 4,
    1: 5,
    2: 6
}

NUM_CLASSES_WITH_BG = 7


def find_val_root():
    for dirpath, dirnames, _ in os.walk(DATA_ROOT):
        if "sequences" in dirnames and "annotations" in dirnames:
            lower = dirpath.lower()
            if "val" in lower or "test" in lower:
                return dirpath
    for dirpath, dirnames, _ in os.walk(os.path.join(DATA_ROOT, "val_set")):
        if "sequences" in dirnames:
            return dirpath
    return None


def ensure_val_dataset():
    os.makedirs(DATA_ROOT, exist_ok=True)
    root = find_val_root()
    if root:
        return root

    out_dir = os.path.join(DATA_ROOT, "val_set")
    if not os.path.exists(VAL_ZIP) or not zipfile.is_zipfile(VAL_ZIP):
        if os.path.exists(VAL_ZIP):
            os.remove(VAL_ZIP)
        if not VAL_ZIP_ID:
            raise RuntimeError(
                f"Validation archive not found at {VAL_ZIP}. "
                "Set VISDRONE_VAL_ZIP_ID or place visdrone_vid_val.zip manually."
            )
        print(f"[i] Downloading visdrone_vid_val.zip via gdown...")
        url = f"https://drive.google.com/uc?id={VAL_ZIP_ID}"
        gdown.download(url, VAL_ZIP, quiet=False)
        if not os.path.exists(VAL_ZIP) or not zipfile.is_zipfile(VAL_ZIP):
            raise RuntimeError(f"Failed to download validation archive to {VAL_ZIP}")

    print(f"[i] Extracting {VAL_ZIP} to {out_dir}...")
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(VAL_ZIP, "r") as z:
        z.extractall(out_dir)

    root = find_val_root()
    if not root:
        raise RuntimeError("Archive extracted, but sequences/ and annotations/ folders were not found!")
    return root


def parse_visdrone_annotation(ann_path):
    frames = defaultdict(list)
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame_idx, _, x, y, w, h, score, category = parts[:8]
            category = int(category)
            if int(score) == 0 or category == 0:
                continue
            x, y, w, h = float(x), float(y), float(w), float(h)
            if w < 1.0 or h < 1.0:
                continue
            frames[int(frame_idx)].append((x, y, w, h, category))
    return frames


class VisDroneVIDIsolatedVal(Dataset):
    def __init__(self, root_dir, task_classes, stride=2, transform=None):
        self.task_classes = set(task_classes)
        self.transform = transform
        self.samples = []

        seq_dir = os.path.join(root_dir, "sequences")
        ann_dir = os.path.join(root_dir, "annotations")
        for ann_file in sorted(glob.glob(os.path.join(ann_dir, "*.txt"))):
            seq_name = os.path.splitext(os.path.basename(ann_file))[0]
            frames = parse_visdrone_annotation(ann_file)

            seq_samples = []
            for frame_idx, boxes in sorted(frames.items()):
                relevant = [b for b in boxes if b[4] in self.task_classes]
                if not relevant:
                    continue
                img_path = os.path.join(seq_dir, seq_name, f"{frame_idx:07d}.jpg")
                if os.path.exists(img_path):
                    seq_samples.append((img_path, relevant))

            self.samples.extend(seq_samples[::stride])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, boxes = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        bboxes = [[x, y, x + w, y + h] for x, y, w, h, _ in boxes]
        labels = [LABEL_REMAP[cat] for *_, cat in boxes]
        target = {
            "boxes": torch.tensor(bboxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if self.transform:
            img = self.transform(img)
        return img, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_detector():
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        min_size=1024,
        max_size=1600,
        rpn_fg_iou_thresh=0.5,
        rpn_bg_iou_thresh=0.2,
        rpn_post_nms_top_n_test=2000
    )
    anchor_sizes = ((8, 16), (16, 32), (32, 64), (64, 128), (128, 256))
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    custom_anchor_gen = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)
    model.rpn.anchor_generator = custom_anchor_gen
    in_channels = model.backbone.out_channels
    model.rpn.head = RPNHead(in_channels, custom_anchor_gen.num_anchors_per_location()[0])
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES_WITH_BG)
    return model.to(DEVICE)


@torch.no_grad()
def evaluate_detector(model, dataloader, device):
    model.eval()
    metric = MeanAveragePrecision()

    for images, targets in tqdm(dataloader, desc="[Val] mAP"):
        images = [img.to(device) for img in images]
        preds = model(images)

        filtered_preds = []
        for p in preds:
            keep = p["scores"] > 0.05
            filtered_preds.append({
                "boxes": p["boxes"][keep].cpu(),
                "scores": p["scores"][keep].cpu(),
                "labels": p["labels"][keep].cpu(),
            })
        targets_cpu = [{"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()} for t in targets]
        metric.update(filtered_preds, targets_cpu)
        del images, preds, targets

    result = metric.compute()
    metric.reset()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.train()
    return result["map"].item(), result["map_50"].item()


def main():
    parser = argparse.ArgumentParser(description="Evaluate model checkpoint on official VisDrone2019-VID val")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--stride", type=int, default=2, help="Frame sampling stride for validation")
    args = parser.parse_args()

    val_root = ensure_val_dataset()
    print(f"[i] Validation root: {val_root}")

    print("[i] Building per-class validation data loaders...")
    transform = transforms.ToTensor()
    val_loaders = []
    for task_id, classes in TASK_CLASSES.items():
        ds = VisDroneVIDIsolatedVal(val_root, classes, stride=args.stride, transform=transform)
        loader = DataLoader(
            ds, batch_size=1, shuffle=False,
            collate_fn=collate_fn, num_workers=NUM_WORKERS,
            pin_memory=(DEVICE == "cuda")
        )
        val_loaders.append(loader)
        cname = [VISDRONE_CLASSES[c] for c in classes]
        print(f"  Task {task_id} {cname}: {len(ds)} frames")

    print(f"\n[i] Loading model checkpoint: {args.ckpt}")
    model = build_detector()
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    print("  [OK] Weights loaded successfully!")

    print("\n" + "=" * 60)
    print("      EVALUATION ON OFFICIAL VISDRONE2019-VID VAL")
    print("=" * 60)

    for task_id in range(len(TASK_CLASSES)):
        cname = VISDRONE_CLASSES[TASK_CLASSES[task_id][0]]
        loader = val_loaders[task_id]
        if len(loader) == 0:
            print(f"  Task {task_id} ({cname}): 0 frames in val, skip")
            continue
        mAP, mAP50 = evaluate_detector(model, loader, DEVICE)
        print(f"  Task {task_id} ({cname:<10}): mAP={mAP:.3f}, mAP@50={mAP50:.3f}")

    print("=" * 60)


if __name__ == "__main__":
    main()
