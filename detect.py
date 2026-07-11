# -*- coding: utf-8 -*-

from ultralytics import YOLO

if __name__ == '__main__':

    # Load a model
    model = YOLO(model=r"E:\Project\yolo\yolov11\results\DIOR_MLC_ACW\weights\best.pt")
    model.predict(source=r"E:\Project\yolo\yolov11\results\img\1",
                  save=True,
                  show=False,
                  conf=0.3,
            )
