import os
import xml.etree.ElementTree as ET

XML_FOLDER = r"E:\Project\yolo\dataset\DIOR\Annotations\Horizontal Bounding Boxes"

CLASS_DICT = {
    "airplane": 0,
    "airport": 1,
    "baseballfield": 2,
    "basketballcourt": 3,
    "bridge": 4,
    "chimney": 5,
    "dam": 6,
    "Expressway-Service-area": 7,
    "Expressway-toll-station": 8,
    "golffield": 9,
    "groundtrackfield": 10,
    "harbor": 11,
    "overpass": 12,
    "ship": 13,
    "stadium": 14,
    "storagetank": 15,
    "tenniscourt": 16,
    "trainstation": 17,
    "vehicle": 18,
    "windmill": 19,
}


def xml2yolo(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    width = int(root.find("size/width").text)
    height = int(root.find("size/height").text)

    txt_path = os.path.splitext(xml_path)[0] + ".txt"

    with open(txt_path, "w", encoding="utf-8") as f:
        for obj in root.findall("object"):
            cls_name = obj.find("name").text
            if cls_name not in CLASS_DICT:
                continue
            cls_id = CLASS_DICT[cls_name]

            xmin = float(obj.find("bndbox/xmin").text)
            ymin = float(obj.find("bndbox/ymin").text)
            xmax = float(obj.find("bndbox/xmax").text)
            ymax = float(obj.find("bndbox/ymax").text)

            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(width, xmax)
            ymax = min(height, ymax)

            x_center = (xmin + xmax) / 2.0 / width
            y_center = (ymin + ymax) / 2.0 / height
            w = (xmax - xmin) / width
            h = (ymax - ymin) / height

            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")


def batch_convert():
    xml_files = [f for f in os.listdir(XML_FOLDER) if f.endswith(".xml")]
    if not xml_files:
        return

    print(f"找到 {len(xml_files)} 个DIOR标注文件，开始转换...")
    for i, xml_file in enumerate(xml_files, 1):
        xml_path = os.path.join(XML_FOLDER, xml_file)
        xml2yolo(xml_path)
        print(f"[{i}/{len(xml_files)}] 已转换: {xml_file}")


if __name__ == "__main__":
    batch_convert()
