# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("ultralytics/cfg/models/11/yolo11n_MLC.yaml")
    model.load('yolo11n.pt')
    model.train(
        data=r"E:\Project\yolo\dataset\DIOR\data.yaml", # r"E:\Project\yolo\dataset\aircraft_dataset\data.yaml"
        name='DIOR_full',

        epochs=100,
        batch=16,
        workers=2,

        project='runs/train',
        device='cuda:0',
        optimizer='SGD',
        cos_lr=True,
        imgsz=640,
        lr0=0.01,
        momentum=0.9,

        close_mosaic=0,
        cache=False,
    )
