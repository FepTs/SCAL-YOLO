from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    base_dir = Path(r"E:\Project\yolo\yolov11\ultralytics-8.3.20\runs\train")

    results_summary = {}

    target_dirs = sorted([d for d in base_dir.glob("DIOR_*") if d.is_dir()])

    if not target_dirs:
        print("未找到任何以 'DIOR' 开头的文件夹，请检查路径！")
        return

    for run_dir in target_dirs:
        model_name = run_dir.name
        weight_path = run_dir / "weights" / "best.pt"

        if not weight_path.exists():
            print(f"[跳过] {model_name}: 找不到权重文件 {weight_path}")
            continue

        print(f"\n{'=' * 60}")
        print(f"🚀 正在测试模型: {model_name}")
        print(f"{'=' * 60}")

        try:
            model = YOLO(str(weight_path))

            metrics = model.val(
                data=r"E:\Project\yolo\dataset\DIOR\data.yaml",
                split="test",
                imgsz=640,
                batch=8,
                conf=0.005,
                iou=0.7,
                device=0,
            )

            mp = metrics.box.mp
            mr = metrics.box.mr
            map50 = metrics.box.map50
            map50_95 = metrics.box.map

            results_summary[model_name] = {"mp": mp, "mr": mr, "mAP50": map50, "mAP50-95": map50_95}

            print(
                f"✅ {model_name} 测试完成 | mp: {mp:.4f} | mr: {mr:.4f} | mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f}"
            )

        except Exception as e:
            print(f"❌ 测试 {model_name} 时发生错误: {e}")
            results_summary[model_name] = {"mp": "Error", "mr": "Error", "mAP50": "Error", "mAP50-95": "Error"}

    print("\n\n" + "🌟" * 35)
    print(f"{'模型名称 (Model)':<28} | {'mp':<8} | {'mr':<8} | {'mAP@0.5':<10} | {'mAP@0.5:0.95':<12}")
    print("-" * 80)

    for name, res in results_summary.items():
        if isinstance(res["mp"], float):
            print(
                f"{name:<28} | {res['mp']:<8.4f} | {res['mr']:<8.4f} | {res['mAP50']:<10.4f} | {res['mAP50-95']:<12.4f}"
            )
        else:
            print(f"{name:<28} | {'-':<8} | {'-':<8} | {'-':<10} | {'-':<12}")

    print("🌟" * 35 + "\n")


if __name__ == "__main__":
    main()
