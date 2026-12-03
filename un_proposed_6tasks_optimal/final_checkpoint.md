# Class-Incremental Object Detection on VisDrone2019-VID

Implementation of a class-incremental object detection pipeline based on **Faster R-CNN (ResNet-50-FPN)** combining **Elastic Weight Consolidation (EWC)**, **Multi-Level Knowledge Distillation**, **High-Confidence Pseudo-Labeling**, and **Experience Replay** across 6 sequential tasks on the `VisDrone2019-VID` benchmark.

## Pretrained Checkpoint

Due to GitHub's standard 100 MB file size limit for repository commits, the trained model checkpoint (`final_model.pth`, ~125 MB) is hosted in the **Releases** section rather than in the main git tree.

* **Download link:** Go to the [Releases (v1.0)](../../releases/tag/v1.0) page and download `final_model.pth` from the **Assets** section.
* **Contents:** Model weights (`state_dict`) after sequential training on all 6 target classes (`car`, `van`, `truck`, `bus`, `pedestrian`, `people`), along with per-task validation metrics and training history.
