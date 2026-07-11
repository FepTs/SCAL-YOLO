# SCAL-YOLO

Official implementation of **SCAL-YOLO**, a compact detector for multi-scale object detection in optical remote sensing images. The code is based on Ultralytics YOLO11.

## Results on DIOR

| Metric | Result |
|---|---:|
| Precision | 0.863 |
| Recall | 0.684 |
| mAP50 | 0.769 |
| mAP50:95 | 0.549 |
| APs / APm / APl | 0.147 / 0.423 / 0.749 |
| Parameters | 2.8 M |
| GFLOPs | 7.0 |
| Inference speed | 357.1 FPS |

The speed was measured on an NVIDIA GeForce RTX 5070 Ti with 640 x 640 input, batch size 1, and warm-up completed. Data loading and visualization were excluded.

## Environment

- Python 3.12.2
- PyTorch 2.8.0.dev20250421+cu128
- Ultralytics 8.3.20
- CUDA 12.8

Install the required Python dependencies before running the local modified Ultralytics package:

```bash
pip install ultralytics==8.3.20
```

Run the scripts from the repository root so that Python imports the modified local `ultralytics/` package.

## Dataset

Experiments use the DIOR dataset:

- Paper: [Object Detection in Optical Remote Sensing Images: A Survey and a New Benchmark](https://doi.org/10.1016/j.isprsjprs.2019.11.023)
- Original project page: [DIOR](http://www.escience.cn/people/gongcheng/DIOR.html)
- Current mirror: [OpenDataLab DIOR](https://opendatalab.com/OpenDataLab/DIOR)

DIOR contains 23,463 images, 192,472 instances, and 20 categories. Point the `train`, `val`, and `test` entries in `data.yaml` to the corresponding prepared split directories:

```yaml
train: /path/to/DIOR/train
val: /path/to/DIOR/val
test: /path/to/DIOR/test
nc: 20
names: [airplane, airport, baseballfield, basketballcourt, bridge, chimney, dam,
        Expressway-Service-area, Expressway-toll-station, golffield, groundtrackfield,
        harbor, overpass, ship, stadium, storagetank, tenniscourt, trainstation,
        vehicle, windmill]
```

Each split directory should contain matching `images/` and `labels/` folders.

## Training and Inference

1. Set the DIOR `data.yaml` path in `train.py`.
2. Train the model:

```bash
python train.py
```

3. Set the trained weight and image paths in `detect.py`.
4. Run inference:

```bash
python detect.py
```

The full SCAL-YOLO configuration is `ultralytics/cfg/models/11/yolo11n_MLC.yaml`. The included `yolo11n.pt` file provides initialization weights; trained SCAL-YOLO weights and DIOR images are not included.


## Repository Contents

- `ultralytics/`: SCAL-YOLO model, modules, and loss implementation
- `myTools/`: evaluation and visualization scripts
- `train.py`: training entry point
- `detect.py`: inference entry point
