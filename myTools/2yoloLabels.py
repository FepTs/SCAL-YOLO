import os
import cv2

image_dir = r"E:\Project\yolo\dataset\aircraft\images"
label_dir = r"E:\Project\yolo\dataset\aircraft\labels"

class_map = {"aircraft": 0}

for file in os.listdir(label_dir):
    if not file.endswith(".txt"):
        continue

    txt_path = os.path.join(label_dir, file)

    img_name = file.replace(".txt", ".jpg")
    img_path = os.path.join(image_dir, img_name)

    if not os.path.exists(img_path):
        print(f"⚠️ 找不到图片: {img_path}")
        continue

    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ 图片读取失败: {img_path}")
        continue

    h, w = img.shape[:2]

    yolo_lines = []

    with open(txt_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 6:
            continue

        _, cls_name, x1, y1, x2, y2 = parts

        if cls_name not in class_map:
            continue

        x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))

        x_center = (x1 + x2) / 2.0 / w
        y_center = (y1 + y2) / 2.0 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        class_id = class_map[cls_name]

        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

    with open(txt_path, "w") as f:
        f.write("\n".join(yolo_lines))

    print(f"✅ 转换完成: {file}")

print("🎉 全部处理完成！")
