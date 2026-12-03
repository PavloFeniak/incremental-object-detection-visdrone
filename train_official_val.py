import os
import glob
import copy
import random
import zipfile
import gc
import json
import argparse
from collections import defaultdict

import gdown
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead
from torchvision.ops import box_iou
from torchmetrics.detection.mean_ap import MeanAveragePrecision

torch.multiprocessing.set_sharing_strategy('file_system')
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[i] Device: {DEVICE}")

parser = argparse.ArgumentParser(description="VisDrone Continual Learning & Joint Training")
parser.add_argument("--exp_name", type=str, default="proposed_6tasks_optimal", help="Subfolder name for experiment results")
parser.add_argument("--ewc_lambda", type=float, default=800.0, help="EWC regularization coefficient")
parser.add_argument("--kd_alpha", type=float, default=0.5, help="Knowledge Distillation loss weight")
parser.add_argument("--kd_temp", type=float, default=2.0, help="Distillation temperature")
parser.add_argument("--pseudo_thresh", type=float, default=0.80, help="Pseudo-label confidence threshold")
parser.add_argument("--buffer_size", type=int, default=200, help="Number of frames per task in replay buffer")
parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs per task")
parser.add_argument("--task0_ckpt", type=str, default="", help="Path to pretrained Task 0 checkpoint")
parser.add_argument("--only_task1", action="store_true", help="Run only Task 1 (for fast hyperparameter tuning)")
parser.add_argument("--joint", action="store_true", help="Joint training: train on all classes simultaneously without incremental steps")
parser.add_argument("--joint_epochs", type=int, default=0, help="0 = auto-compute epochs to match total batches of incremental run")
args = parser.parse_args()

WORK_DIR = os.environ.get("WORK_DIR", "/workspace")
DATA_ROOT = os.path.join(WORK_DIR, "data")
TRAIN_ZIP_PATH = os.path.join(DATA_ROOT, "visdrone_vid_train.zip")
VAL_ZIP_PATH = os.path.join(DATA_ROOT, "visdrone_vid_val.zip")
CKPT_DIR = os.path.join(WORK_DIR, f"run_{args.exp_name}")

VISDRONE_VID_TRAIN_ID = "paste_dataset_id_stored_at_your_drive"
VAL_ZIP_ID = "paste_dataset_id_stored_at_your_drive"

LR_BACKBONE = 1e-4
LR_HEAD = 1e-4
EWC_LAMBDA = args.ewc_lambda
KD_ALPHA = args.kd_alpha
KD_TEMP = args.kd_temp
PSEUDO_THRESH = args.pseudo_thresh
EPOCHS = args.epochs
BATCH_SIZE = 4
REPLAY_BATCH_SIZE = 2
BUFFER_PER_TASK = args.buffer_size
FISHER_MAX_BATCHES = 100
TRAIN_STRIDE = 3
VAL_STRIDE = 2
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

ALL_TARGET_CLASSES = set(LABEL_REMAP.keys())

OLD_CLASSES_COUNT = {
    1: 2,
    2: 3,
    3: 4,
    4: 5,
    5: 6
}

NUM_CLASSES_WITH_BG = 7

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(DATA_ROOT, exist_ok=True)


def find_dataset_root(parent_dir):
    for d in [parent_dir] + glob.glob(os.path.join(parent_dir, "*")):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "sequences")):
            return d
    return None


def download_and_extract(file_id, zip_path, extract_dir, desc="dataset"):
    root = find_dataset_root(extract_dir)
    if root:
        print(f"[i] {desc} found: {root}")
        return root

    if not os.path.exists(zip_path) or not zipfile.is_zipfile(zip_path):
        print(f"[i] Downloading {desc} via gdown...")
        if os.path.exists(zip_path):
            os.remove(zip_path)
        url = f"https://drive.google.com/uc?id={file_id}"
        out = gdown.download(url, zip_path, quiet=False)
        if out is None or not os.path.exists(zip_path) or not zipfile.is_zipfile(zip_path):
            raise RuntimeError(f"Failed to download {desc} to {zip_path}")

    print(f"[i] Extracting {desc}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    root = find_dataset_root(extract_dir)
    if not root:
        raise RuntimeError(f"'sequences' folder not found in {extract_dir}")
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


class VisDroneVIDSplitDataset(Dataset):
    def __init__(self, root_dir, target_classes, stride=1, transform=None):
        self.target_classes = set(target_classes)
        self.transform = transform
        self.samples = []

        seq_dir = os.path.join(root_dir, "sequences")
        ann_dir = os.path.join(root_dir, "annotations")
        for ann_file in sorted(glob.glob(os.path.join(ann_dir, "*.txt"))):
            seq_name = os.path.splitext(os.path.basename(ann_file))[0]
            frames = parse_visdrone_annotation(ann_file)

            seq_samples = []
            for frame_idx, boxes in sorted(frames.items()):
                relevant = [b for b in boxes if b[4] in self.target_classes]
                if not relevant:
                    continue
                img_path = os.path.join(seq_dir, seq_name, f"{frame_idx:07d}.jpg")
                if os.path.exists(img_path):
                    seq_samples.append((img_path, relevant))

            if seq_samples:
                self.samples.extend(seq_samples[::stride])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, boxes = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        bboxes = [[x, y, x + w, y + h] for x, y, w, h, _ in boxes]
        labels = [LABEL_REMAP[cat] for *_, cat in boxes if cat in LABEL_REMAP]
        target = {
            "boxes": torch.tensor(bboxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if self.transform:
            img = self.transform(img)
        return img, target


def detection_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def create_task_loaders(train_root, val_root):
    transform = transforms.ToTensor()
    train_loaders = []
    val_loaders = []

    for task_id, classes in TASK_CLASSES.items():
        tr_ds = VisDroneVIDSplitDataset(train_root, classes, stride=TRAIN_STRIDE, transform=transform)
        tr_loader = DataLoader(
            tr_ds, batch_size=BATCH_SIZE, shuffle=True,
            collate_fn=detection_collate_fn, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda")
        )
        train_loaders.append(tr_loader)

        v_ds = VisDroneVIDSplitDataset(val_root, classes, stride=VAL_STRIDE, transform=transform)
        v_loader = DataLoader(
            v_ds, batch_size=1, shuffle=False,
            collate_fn=detection_collate_fn, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda")
        )
        val_loaders.append(v_loader)

        class_names = [VISDRONE_CLASSES[c] for c in classes]
        print(f"  Task {task_id} ({class_names}): Train={len(tr_ds)} frames | Val={len(v_ds)} frames")

    return train_loaders, val_loaders


def create_joint_train_loader(train_root):
    transform = transforms.ToTensor()
    joint_ds = VisDroneVIDSplitDataset(train_root, ALL_TARGET_CLASSES, stride=TRAIN_STRIDE, transform=transform)
    loader = DataLoader(
        joint_ds, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=detection_collate_fn, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda")
    )
    return joint_ds, loader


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


def build_optimizer(model, task_id, is_joint=False):
    if is_joint:
        lr_bb = 2e-5
        lr_head = 5e-5
    else:
        lr_bb = LR_BACKBONE if task_id == 0 else 1e-5
        lr_head = LR_HEAD

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    return torch.optim.Adam([
        {"params": backbone_params, "lr": lr_bb},
        {"params": head_params, "lr": lr_head},
    ])


def _to_float_img(img):
    return img.float() / 255.0 if img.dtype == torch.uint8 else img


class DetectionReplayBuffer:
    def __init__(self, capacity_per_task=200):
        self.buffer = []
        self.capacity_per_task = capacity_per_task

    def update(self, dataset):
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        selected = indices[:self.capacity_per_task]
        for idx in selected:
            img, tgt = dataset[idx]
            img_u8 = (img * 255.0).round().to(torch.uint8).cpu()
            self.buffer.append((img_u8, {k: v.cpu() for k, v in tgt.items()}))

    def sample(self, n):
        n = min(n, len(self.buffer))
        return random.sample(self.buffer, n)

    def __len__(self):
        return len(self.buffer)


class ContinualEWCDetection:
    def __init__(self, device):
        self.device = device
        self._means = {}
        self._precision_matrices = {}

    def update_fisher(self, model, dataloader, max_batches=FISHER_MAX_BATCHES):
        model.train()
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        new_precision = {n: torch.zeros_like(p.data) for n, p in params.items()}

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        n_used = 0
        total_b = len(dataloader) if max_batches is None else min(max_batches, len(dataloader))
        for i, (images, targets) in enumerate(tqdm(dataloader, total=total_b, desc="[Fisher]")):
            if max_batches is not None and i >= max_batches:
                break
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            model.zero_grad(set_to_none=True)
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            loss.backward()

            for n, p in params.items():
                if p.grad is not None:
                    new_precision[n] += p.grad.data ** 2
            n_used += 1
            del images, targets, loss_dict, loss

        model.zero_grad(set_to_none=True)
        n_used = max(n_used, 1)

        for n, p in params.items():
            new_precision[n] /= n_used
            self._means[n] = p.data.clone()
            if n not in self._precision_matrices:
                self._precision_matrices[n] = new_precision[n]
            else:
                self._precision_matrices[n] += new_precision[n]

        print(f"  [i] Fisher matrix computed over {n_used} batches")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def penalty(self, model):
        loss = torch.tensor(0.0, device=self.device)
        for n, p in model.named_parameters():
            if p.requires_grad and n in self._precision_matrices:
                loss = loss + (self._precision_matrices[n] * (p - self._means[n]) ** 2).sum()
        return loss


@torch.no_grad()
def inject_pseudo_labels(old_model, images, targets, task_id, score_thresh=PSEUDO_THRESH):
    if old_model is None or task_id == 0:
        return targets

    n_old = OLD_CLASSES_COUNT.get(task_id, NUM_CLASSES_WITH_BG)
    preds = old_model(images)
    updated_targets = []

    for tgt, pred in zip(targets, preds):
        keep = (pred["scores"] >= score_thresh) & (pred["labels"] < n_old)
        p_boxes = pred["boxes"][keep]
        p_labels = pred["labels"][keep]

        if len(p_boxes) > 0 and len(tgt["boxes"]) > 0:
            ious = box_iou(p_boxes, tgt["boxes"])
            max_iou, _ = ious.max(dim=1)
            non_overlap = max_iou < 0.4
            p_boxes = p_boxes[non_overlap]
            p_labels = p_labels[non_overlap]

        if len(p_boxes) > 0:
            new_boxes = torch.cat([tgt["boxes"], p_boxes], dim=0)
            new_labels = torch.cat([tgt["labels"], p_labels], dim=0)
            updated_targets.append({"boxes": new_boxes, "labels": new_labels})
        else:
            updated_targets.append(tgt)

    return updated_targets


def detection_distillation_loss(model, old_model, images, task_id, temperature=KD_TEMP):
    img_list, _ = model.transform(images, None)
    image_sizes = img_list.image_sizes

    new_features = model.backbone(img_list.tensors)
    with torch.no_grad():
        old_features = old_model.backbone(img_list.tensors)

    rpn_was_training = model.rpn.training
    model.rpn.eval()
    with torch.no_grad():
        proposals, _ = model.rpn(img_list, new_features, None)
    if rpn_was_training:
        model.rpn.train()

    new_box_feats = model.roi_heads.box_roi_pool(new_features, proposals, image_sizes)
    new_box_feats = model.roi_heads.box_head(new_box_feats)
    new_logits, new_box_reg = model.roi_heads.box_predictor(new_box_feats)

    with torch.no_grad():
        old_box_feats = old_model.roi_heads.box_roi_pool(old_features, proposals, image_sizes)
        old_box_feats = old_model.roi_heads.box_head(old_box_feats)
        old_logits, old_box_reg = old_model.roi_heads.box_predictor(old_box_feats)

    n_old = OLD_CLASSES_COUNT.get(task_id, NUM_CLASSES_WITH_BG)
    log_p_new = F.log_softmax(new_logits[:, :n_old] / temperature, dim=1)
    p_old = F.softmax(old_logits[:, :n_old] / temperature, dim=1)
    class_dist_loss = F.kl_div(log_p_new, p_old, reduction="batchmean") * (temperature ** 2)

    bbox_dist_loss = F.mse_loss(new_box_reg[:, :n_old * 4], old_box_reg[:, :n_old * 4])
    feat_dist_loss = sum(F.mse_loss(new_features[k], old_features[k]) for k in new_features) / len(new_features)

    return class_dist_loss + bbox_dist_loss + feat_dist_loss


def train_task_detection(model, old_model, dataloader, optimizer, ewc_manager, replay_buffer,
                         device, epochs, task_id, history_logger):
    model.train()
    use_distill = old_model is not None and KD_ALPHA > 0.0
    use_pseudo = old_model is not None and PSEUDO_THRESH < 1.0

    for epoch in range(epochs):
        running_loss, n_batches = 0.0, 0
        desc_label = f"Joint Epoch {epoch+1}/{epochs}" if task_id == "joint" else f"Epoch {epoch+1}/{epochs} [Task {task_id}]"
        pbar = tqdm(dataloader, desc=desc_label)

        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            if use_pseudo:
                targets = inject_pseudo_labels(old_model, images, targets, task_id)

            if len(replay_buffer) > 0 and BUFFER_PER_TASK > 0:
                replay_samples = replay_buffer.sample(REPLAY_BATCH_SIZE)
                r_imgs = [_to_float_img(s[0]).to(device) for s in replay_samples]
                r_tgts = [{k: v.to(device) for k, v in s[1].items()} for s in replay_samples]
                images = images + r_imgs
                targets = targets + r_tgts

            optimizer.zero_grad(set_to_none=True)
            loss_dict = model(images, targets)
            det_loss = sum(loss_dict.values())

            ewc_penalty = torch.tensor(0.0, device=device)
            if len(ewc_manager._precision_matrices) > 0 and EWC_LAMBDA > 0.0:
                ewc_penalty = EWC_LAMBDA * ewc_manager.penalty(model)

            dist_loss = torch.tensor(0.0, device=device)
            if use_distill:
                dist_loss = KD_ALPHA * detection_distillation_loss(model, old_model, images, task_id)

            total_loss = det_loss + ewc_penalty + dist_loss
            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            n_batches += 1
            history_logger.append({
                "task": task_id, "epoch": epoch,
                "det": det_loss.item(),
                "ewc": ewc_penalty.detach().item(),
                "dist": dist_loss.detach().item(),
                "total": total_loss.item(),
            })
            pbar.set_postfix({"loss": f"{total_loss.item():.3f}", "avg": f"{running_loss/n_batches:.3f}"})

        print(f"    [!] Finished {desc_label} | avg loss: {running_loss/max(n_batches,1):.4f}")


@torch.no_grad()
def evaluate_detector(model, dataloader, device, target_task_label=None):
    model.eval()
    metric = MeanAveragePrecision()

    for images, targets in tqdm(dataloader, desc="[Val] mAP"):
        images = [img.to(device) for img in images]
        preds = model(images)

        filtered_preds = []
        for p in preds:
            keep = p["scores"] > 0.05
            if target_task_label is not None:
                keep = keep & (p["labels"] == target_task_label)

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


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_frozen_copy(model):
    old = copy.deepcopy(model)
    old.eval()
    for p in old.parameters():
        p.requires_grad = False
    return old


def run_joint(train_root, tasks, val_tasks):
    joint_ds, loader = create_joint_train_loader(train_root)

    epochs = args.joint_epochs
    if epochs <= 0:
        epochs = max(1, round(EPOCHS * sum(len(t) for t in tasks) / len(loader)))

    print(f"\n[Joint] Unique frames: {len(joint_ds)}, Batches per epoch: {len(loader)}, Epochs: {epochs}")

    model = build_detector()
    optimizer = build_optimizer(model, 0, is_joint=True)
    history = []

    train_task_detection(
        model, None, loader, optimizer,
        ContinualEWCDetection(DEVICE), DetectionReplayBuffer(0),
        DEVICE, epochs, "joint", history
    )

    results = {"joint": {}}
    print("\n[Val] Evaluating Joint model on official Val set:")
    for test_id in range(len(val_tasks)):
        expected_label = test_id + 1
        mAP, mAP50 = evaluate_detector(model, val_tasks[test_id], DEVICE, target_task_label=expected_label)
        results["joint"][str(test_id)] = {"mAP": mAP, "mAP50": mAP50}
        print(f"    Task {test_id} ({VISDRONE_CLASSES[TASK_CLASSES[test_id][0]]}): mAP={mAP:.3f}, mAP@50={mAP50:.3f}")

    with open(os.path.join(CKPT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    atomic_save({
        "model": model.state_dict(),
        "results": results,
        "history": history
    }, os.path.join(CKPT_DIR, "final_model.pth"))

    print(f"\n[OK] Joint Training finished! Results saved to {CKPT_DIR}")


def main():
    random.seed(42)
    torch.manual_seed(42)

    train_root = download_and_extract(
        VISDRONE_VID_TRAIN_ID, TRAIN_ZIP_PATH,
        os.path.join(DATA_ROOT, "visdrone_train"), desc="Train dataset"
    )
    val_root = download_and_extract(
        VAL_ZIP_ID, VAL_ZIP_PATH,
        os.path.join(DATA_ROOT, "visdrone_val"), desc="Official Val dataset"
    )

    print(f"\n--- Experiment: {args.exp_name} ---")
    print(f"[i] Config: EWC={EWC_LAMBDA}, KD={KD_ALPHA}, Temp={KD_TEMP}, Pseudo={PSEUDO_THRESH}, Buffer={BUFFER_PER_TASK}")

    tasks, val_tasks = create_task_loaders(train_root, val_root)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.joint:
        run_joint(train_root, tasks, val_tasks)
        return

    model = build_detector()
    ewc_manager = ContinualEWCDetection(DEVICE)
    replay_buffer = DetectionReplayBuffer(capacity_per_task=BUFFER_PER_TASK)
    history = []
    old_model = None
    results = {}

    ckpt_task0_path = args.task0_ckpt if args.task0_ckpt else os.path.join(WORK_DIR, "checkpoint_task0_car_hr.pth")

    start_task = 0
    if os.path.exists(ckpt_task0_path):
        print(f"\n[i] Found Task 0 checkpoint: {ckpt_task0_path}. Loading via CPU...")
        ckpt = torch.load(ckpt_task0_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        ewc_manager._means = {k: v.to(DEVICE) for k, v in ckpt["ewc_means"].items()}
        ewc_manager._precision_matrices = {k: v.to(DEVICE) for k, v in ckpt["ewc_matrices"].items()}

        if BUFFER_PER_TASK == 0:
            replay_buffer.buffer = []
            print("  [i] Buffer size = 0 -> buffer cleared.")
        else:
            replay_buffer.buffer = ckpt.get("replay_buffer", [])

        results = ckpt.get("results", {})
        old_model = make_frozen_copy(model)

        del ckpt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        start_task = 1
        free_vram = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0.0
        print(f"  [OK] Base Task 0 loaded. Free VRAM: {free_vram:.2f} GB")

    tasks_to_run = [1] if args.only_task1 else range(start_task, len(tasks))

    for task_id in tasks_to_run:
        print(f"\n==================== TASK {task_id} ====================")
        optimizer = build_optimizer(model, task_id, is_joint=False)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        train_task_detection(
            model, old_model, tasks[task_id], optimizer, ewc_manager,
            replay_buffer, DEVICE, EPOCHS, task_id, history
        )

        if torch.cuda.is_available():
            print(f"  [i] Peak GPU Train: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

        if old_model is not None:
            del old_model
            old_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if EWC_LAMBDA > 0.0:
            ewc_manager.update_fisher(model, tasks[task_id], max_batches=FISHER_MAX_BATCHES)

        if BUFFER_PER_TASK > 0:
            replay_buffer.update(tasks[task_id].dataset)

        old_model = make_frozen_copy(model)

        print(f"  [Val] Evaluating after Task {task_id} (Official Val):")
        results[str(task_id)] = {}
        for test_id in range(task_id + 1):
            expected_label = test_id + 1
            mAP, mAP50 = evaluate_detector(model, val_tasks[test_id], DEVICE, target_task_label=expected_label)
            results[str(task_id)][str(test_id)] = {"mAP": mAP, "mAP50": mAP50}
            print(f"    Task {test_id}: mAP={mAP:.3f}, mAP@50={mAP50:.3f}")

        if task_id == 0:
            atomic_save({
                "model": model.state_dict(),
                "ewc_means": {k: v.cpu() for k, v in ewc_manager._means.items()},
                "ewc_matrices": {k: v.cpu() for k, v in ewc_manager._precision_matrices.items()},
                "replay_buffer": replay_buffer.buffer,
                "results": results,
            }, ckpt_task0_path)
            print(f"  [OK] Base checkpoint saved to {ckpt_task0_path}!")

        with open(os.path.join(CKPT_DIR, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(CKPT_DIR, "history.json"), "w") as f:
            json.dump(history, f)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    slim_path = os.path.join(CKPT_DIR, "final_model.pth")
    atomic_save({
        "model": model.state_dict(),
        "results": results,
        "history": history,
    }, slim_path)
    print(f"\n[OK] Finished! Results saved to {CKPT_DIR}")


if __name__ == "__main__":
    main()
