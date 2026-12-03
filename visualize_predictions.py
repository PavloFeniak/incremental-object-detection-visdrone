import os
import glob
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REVERSE_LABEL_MAP = {
    1: ("car", (0, 255, 0)),
    2: ("van", (255, 165, 0)),
    3: ("truck", (255, 0, 0)),
    4: ("bus", (0, 0, 255)),
    5: ("pedestrian", (128, 0, 128)),
    6: ("people", (255, 192, 203))
}


def parse_visdrone_boxes(ann_path, target_frame_idx):
    boxes_gt = []
    if not os.path.exists(ann_path):
        return boxes_gt
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame_idx, _, x, y, w, h, score, category = parts[:8]
            if int(frame_idx) != target_frame_idx:
                continue
            category = int(category)
            if int(score) == 0 or category == 0:
                continue
            remap = {4: 1, 5: 2, 6: 3, 9: 4, 1: 5, 2: 6}
            if category in remap:
                x, y, w, h = float(x), float(y), float(w), float(h)
                boxes_gt.append((x, y, x + w, y + h, remap[category]))
    return boxes_gt


def parse_visdrone_annotation(ann_path):
    frames = defaultdict(set)
    if not os.path.exists(ann_path):
        return frames
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame_idx, _, _, _, _, _, score, category = parts[:8]
            category = int(category)
            if int(score) == 0 or category == 0:
                continue
            if category in [4, 5, 6]:
                frames[int(frame_idx)].add(category)
    return frames


def build_detector():
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        min_size=1024, max_size=1600,
        rpn_fg_iou_thresh=0.5, rpn_bg_iou_thresh=0.2,
        rpn_post_nms_top_n_test=2000
    )
    anchor_sizes = ((8, 16), (16, 32), (32, 64), (64, 128), (128, 256))
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    custom_anchor_gen = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)
    model.rpn.anchor_generator = custom_anchor_gen
    in_channels = model.backbone.out_channels
    model.rpn.head = RPNHead(in_channels, custom_anchor_gen.num_anchors_per_location()[0])
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 7)
    return model.to(DEVICE)


def find_and_visualize_mixed_frames(ckpt_path, max_outputs=2):
    print(f"[i] Loading model from {ckpt_path}...")
    model = build_detector()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    val_root = None
    for base in ["/workspace", "/content"]:
        for root, dirs, _ in os.walk(base):
            if "sequences" in dirs and "annotations" in dirs:
                val_root = root
                break
        if val_root:
            break

    if not val_root:
        print("[!] Validation directory not found.")
        return

    seq_dir = os.path.join(val_root, "sequences")
    ann_dir = os.path.join(val_root, "annotations")

    target_items = []

    for ann_file in sorted(glob.glob(os.path.join(ann_dir, "*.txt"))):
        seq_name = os.path.splitext(os.path.basename(ann_file))[0]
        frame_cats = parse_visdrone_annotation(ann_file)

        for f_idx, cats in frame_cats.items():
            if {4, 5}.issubset(cats) or {4, 6}.issubset(cats) or {4, 5, 6}.issubset(cats):
                img_path = os.path.join(seq_dir, seq_name, f"{f_idx:07d}.jpg")
                if os.path.exists(img_path):
                    target_items.append((img_path, ann_file, f_idx))

    if not target_items:
        for ann_file in sorted(glob.glob(os.path.join(ann_dir, "*.txt"))):
            seq_name = os.path.splitext(os.path.basename(ann_file))[0]
            ann_path = ann_file
            for img_p in glob.glob(os.path.join(seq_dir, seq_name, "*.jpg"))[:2]:
                f_idx = int(os.path.splitext(os.path.basename(img_p))[0])
                target_items.append((img_p, ann_path, f_idx))

    os.makedirs("/content/demo_mixed_results", exist_ok=True)
    transform = transforms.Compose([transforms.ToTensor()])

    for idx, (img_path, ann_path, f_idx) in enumerate(target_items[:max_outputs]):
        img_gt = Image.open(img_path).convert("RGB")
        draw_gt = ImageDraw.Draw(img_gt)
        gt_boxes = parse_visdrone_boxes(ann_path, f_idx)
        for x1, y1, x2, y2, label_id in gt_boxes:
            cname, color = REVERSE_LABEL_MAP.get(label_id, ("obj", (255, 255, 0)))
            draw_gt.rectangle([x1, y1, x2, y2], outline=(255, 215, 0), width=3)
            draw_gt.text((x1, max(0, y1 - 10)), f"GT: {cname}", fill=(255, 215, 0))

        img_pred = Image.open(img_path).convert("RGB")
        img_tensor = transform(img_pred).to(DEVICE)
        with torch.no_grad():
            preds = model([img_tensor])[0]

        draw_pred = ImageDraw.Draw(img_pred)
        boxes = preds["boxes"].cpu()
        scores = preds["scores"].cpu()
        labels = preds["labels"].cpu()

        for box, score, label in zip(boxes, scores, labels):
            if score > 0.35 and label.item() in REVERSE_LABEL_MAP:
                x1, y1, x2, y2 = box.tolist()
                cname, color = REVERSE_LABEL_MAP[label.item()]
                draw_pred.rectangle([x1, y1, x2, y2], outline=color, width=3)
                draw_pred.text((x1, max(0, y1 - 10)), f"{cname} {score:.2f}", fill=color)

        w, h = img_gt.size
        combined_img = Image.new("RGB", (w, h * 2 + 30), (255, 255, 255))

        combined_img.paste(img_gt, (0, 0))
        combined_img.paste(img_pred, (0, h + 30))

        d_combined = ImageDraw.Draw(combined_img)
        d_combined.text((10, 5), f"GROUND TRUTH (Original Annotation) - Frame {os.path.basename(img_path)}", fill=(0, 0, 0))
        d_combined.text((10, h + 10), "MODEL PREDICTION (Final Checkpoint)", fill=(0, 0, 0))

        out_path = f"/content/demo_mixed_results/comparison_{idx}.jpg"
        combined_img.save(out_path)
        print(f"[OK] Created comparison for {os.path.basename(img_path)} -> {out_path}")


if __name__ == "__main__":
    import sys
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/content/final_model.pth"
    find_and_visualize_mixed_frames(ckpt)
