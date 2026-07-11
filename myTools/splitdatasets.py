import os
import random
import shutil
from pathlib import Path


def split_dataset(image_dir, label_dir, output_dir, train_ratio=0.7, seed=42):
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    label_extensions = [".txt", ".xml", ".json"]

    train_images_dir = output_dir / "train" / "images"
    train_labels_dir = output_dir / "train" / "labels"
    val_images_dir = output_dir / "val" / "images"
    val_labels_dir = output_dir / "val" / "labels"

    for d in [train_images_dir, train_labels_dir, val_images_dir, val_labels_dir]:
        d.mkdir(parents=True, exist_ok=True)

    all_images = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in image_extensions]

    if not all_images:
        raise ValueError(f"在图像目录中没有找到支持的图像文件：{image_dir}")

    random.seed(seed)
    random.shuffle(all_images)

    train_count = int(len(all_images) * train_ratio)
    train_images = all_images[:train_count]
    val_images = all_images[train_count:]

    def find_label_file(stem_name: str):
        for ext in label_extensions:
            candidate = label_dir / f"{stem_name}{ext}"
            if candidate.exists():
                return candidate
        return None

    def copy_split(image_list, images_out_dir, labels_out_dir, split_name):
        missing_labels = []

        for img_path in image_list:
            shutil.copy2(img_path, images_out_dir / img_path.name)

            label_path = find_label_file(img_path.stem)
            if label_path is not None:
                shutil.copy2(label_path, labels_out_dir / label_path.name)
            else:
                missing_labels.append(img_path.name)

        if missing_labels:
            print(f"\n[{split_name}] 以下图像未找到对应标签：")
            for name in missing_labels:
                print("  ", name)

    copy_split(train_images, train_images_dir, train_labels_dir, "train")
    copy_split(val_images, val_images_dir, val_labels_dir, "val")

    print("\n数据集划分完成！")
    print(f"总图像数: {len(all_images)}")
    print(f"训练集: {len(train_images)}")
    print(f"验证集: {len(val_images)}")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    image_dir = r"E:\Project\yolo\dataset\DIOR\JPEGImages-test"
    label_dir = r"E:\Project\yolo\dataset\DIOR\Annotations\Horizontal Bounding Boxes"
    output_dir = r"E:\Project\yolo\dataset\DIOR\new"

    split_dataset(image_dir=image_dir, label_dir=label_dir, output_dir=output_dir, train_ratio=0.7, seed=42)
