<div align="center">
<img src="./assets/LOGO.png" alt="CollabOD LOGO" width="420"/>

<h3>CollabOD: Stage-Wise Collaborative Feature Learning with Bilateral Response Calibration for UAV Small-Object Detection</h3>

<p>
  <b>Xuecheng Bai</b><sup>1,*</sup>,
  <b>Yuxiang Wang</b><sup>2,*,&dagger;</sup>,
  <b>Chuanzhi Xu</b><sup>2</sup>,
  <b>Jun Guo</b><sup>1</sup>,
  <b>Kang Han</b><sup>1,3</sup>
</p>

<p>
  <sup>*</sup> Equal contribution.&nbsp;&nbsp;
  <sup>&dagger;</sup> Corresponding authors.
</p>

<p>
  <sup>1</sup> <b>Aviation Traffic Control Technology (Shenzhen) Co., Ltd., Shenzhen, China<br>
  <sup>2</sup> The University of Sydney, Sydney, NSW, Australia<br>
  <sup>3</sup> Research Institute of Traffic Control Technology Co., Ltd., Beijing, China</b>
</p>
</div>

<div align='center'>
  <img src="https://img.shields.io/github/stars/Bai-Xuecheng/CollabOD?style=flat&logo=github" alt="GitHub stars"/>
  <img src="https://img.shields.io/badge/python-3.10-blue?style=flat&logo=python&logoColor=white" alt="Python version"/>
</div>

<p align="center">
<img width="80%"alt="image" src="./assets/Framework.png">
</p>

## Introduction

Small objects in UAV imagery occupy only a few pixels, and repeated transformations in a single-stream backbone can weaken their local cues. CollabOD uses structure-oriented and detail-oriented paths at successive backbone stages. A Bilateral Reweighting Module (BRM) estimates path-specific spatial and channel weights before the paths are merged, and the merged representation is passed to the next stage. A Unified Detail-Aware Head (UDA Head) then predicts from the resulting multi-scale features. On the VisDrone2019-DET validation set, CollabOD reaches 52.4% AP50, 6.0 points above the YOLO11-M-P2 baseline, while using 28.3% fewer FLOPs. The detector is also evaluated on UAVDT and AI-TOD with component and feature-fusion ablations.

**Key Points:**

- We build ***CollabOD*** with structure-oriented and detail-oriented paths that share the aggregated representation between successive backbone stages.

- We use a ***Dual-Path Feature Encoding Stem (DPF-Stem)*** and ***DABlock*** to retain local evidence while the backbone performs hierarchical abstraction.

- We introduce ***BRM*** to generate path-specific spatial gates and learnable channel-wise scaling before feature aggregation.

- We evaluate the detector on VisDrone2019-DET, UAVDT, and AI-TOD. On VisDrone2019-DET, it gains 6.0, 5.5, and 2.6 points in AP50, AP75, and AP50:95 over YOLO11-M-P2 with 28.3% fewer FLOPs.

## 📖 File Description

- `train.py`: Training script for CollabOD, supporting both single-GPU and multi-GPU training.
- `val.py`: Validation script for evaluating trained models and exporting paper-ready metrics.
- `detect.py`: Inference script for running object detection on images or other input sources.
- `check_yaml`: Used to verify the correctness of the CollabOD model YAML file by initializing a detection model from the given configuration.
- `ultralytics/cfg/models/CollabOD.yaml`: M-scale model configuration used by the paper.
- `ultralytics/nn/CollabOD/`: DPF-Stem, DABlock, BRM, and UDA Head implementations.

## 🚀 Enviroment

```bash
git clone https://github.com/Bai-Xuecheng/CollabOD.git
cd CollabOD
conda create -n CollabOD python==3.10 -y
conda activate CollabOD
pip install -r requirements.txt
```

## ⚒️ Training

We provide a training script for **CollabOD** that supports flexible configuration through command-line arguments, including **model definition**, **dataset configuration**, **image size**, **number of epochs**, **batch size**, **optimizer**, and **device settings**.

Before training, please make sure that a valid **GPU training environment** is available and that the `dataset.yaml` file is configured correctly.

- Single-GPU Training
```bash
python train.py \
    --model_yaml ./ultralytics/cfg/models/CollabOD.yaml \
    --data_yaml Path/to/the/dataset.yaml \
    --imgsz 640 \
    --epochs 500 \
    --batch 8 \
    --device 0
```

The YAML selects the M-scale model by default. To initialize compatible parameters from a pretrained checkpoint, add `--weights Path/to/yolo11m.pt`.
- Multi-GPU Training
```bash
python train.py \
    --model_yaml ./ultralytics/cfg/models/CollabOD.yaml \
    --data_yaml Path/to/the/dataset.yaml \
    --imgsz 640 \
    --epochs 500 \
    --batch 8 \
    --device 0,1,2,3
```

## 📊 Validation 
We provide a validation script to evaluate trained **CollabOD** models and export paper-ready results. The script supports flexible configuration via command-line arguments, such as **model weights**, **dataset YAML**, **validation split**, **image size**, **batch size**, and **device settings**. The following command can be used: 

```bash
python val.py \
  --model Path/to/the/model.pt \
  --data Path/to/the/dataset.yaml \
  --split val \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --project runs/val \
  --name exp
```

After evaluation, it summarizes both model complexity and detection performance, including **GFLOPs**, **parameters**, **model size**, **speed statistics**, **FPS**, and **per-class / overall detection metrics**. The formatted results are displayed in the terminal and saved as `paper_data.txt` for further analysis and reporting.

## 👀 Detection

We provide a detection script for **CollabOD** to perform inference on images or other supported input sources. The script supports flexible configuration via command-line arguments, including **model weights**, **input source**, **image size**, **confidence threshold**, **IoU threshold**, **output directory**, and **device settings**.

```bash
python detect.py \
    --model_path Path/to/the/model.pt \
    --source Path/to/the/images \
    --imgsz 640 \
    --conf 0.25 \
    --iou 0.45
```

## 🕹️ Results
<div align="center">
<img src="./assets/VisDrone_Qualitative.png">
<img src="./assets/VisDrone.png" width="50%">
</div>

## Acknowledgement
This work is built on [ultralytics](https://github.com/ultralytics/ultralytics).

## Contact
For correspondence about the manuscript, contact ***Yuxiang Wang*** at ywan0192@sydney.edu.au.

## Citation
If you find our work useful for your research, please consider giving a star and citing the paper:

```bibtex
@article{bai2026collabod,
      title={CollabOD: Stage-Wise Collaborative Feature Learning with Bilateral Response Calibration for UAV Small-Object Detection},
      author={Xuecheng Bai and Yuxiang Wang and Chuanzhi Xu and Jun Guo and Kang Han},
      year={2026}
}
```
