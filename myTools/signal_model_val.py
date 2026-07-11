from ultralytics import YOLO


def main():
    model = YOLO(r"../runs/train/ablation_DIOR/DIOR_MLC_ACW_final/weights/best.pt")

    metrics = model.val(
        data=r"E:\Project\yolo\dataset\DIOR\data.yaml", split="test", imgsz=640, batch=16, conf=0.001, iou=0.7, device=0
    )

    print(f"P: {metrics.box.mp}")
    print(f"R: {metrics.box.mr}")
    print(f"Test mAP50: {metrics.box.map50:.4f}")
    print(f"Test mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
