from ultralytics import YOLO
import torch
from ultralytics.nn.modules.block_new import switch_model_to_deploy
from copy import deepcopy


def verify_equivalence(original_nn, fused_nn):

    device = torch.device("cuda:0")
    original_nn = original_nn.to(device)
    fused_nn = fused_nn.to(device)
    original_nn.eval()
    fused_nn.eval()

    x = torch.randn(1, 3, 960, 960, device=device)

    with torch.no_grad():
        y_orig = original_nn(x)
        y_fused = fused_nn(x)

    max_diff = 0.0
    mean_diff = 0.0
    count = 0

    for o, f in zip(y_orig, y_fused):
        if isinstance(o, torch.Tensor):
            diff = (o - f).abs()
            current_max = diff.max().item()
            current_mean = diff.mean().item()

            max_diff = max(max_diff, current_max)
            mean_diff += current_mean
            count += 1

    if count > 0:
        mean_diff /= count

    print(f"最大误差 (Max Diff): {max_diff:.8f}")
    print(f"平均误差 (Mean Diff): {mean_diff:.8f}")

    if max_diff < 1e-4:
        print("✅ 验证通过：重参数化数学等价！")
    else:
        print("⚠️  警告：误差较大，请检查重参数化逻辑！")

    print("=" * 30 + "\n")
    return max_diff


def main():
    model_path = "runs/train/exp_smallobj_tuned/weights/best.pt"
    model = YOLO(model_path)

    original_nn = model.model
    fused_nn = deepcopy(original_nn)

    print("开始进行 DBB 重参数化融合...")
    switch_model_to_deploy(fused_nn)
    print("DBB 融合完成！")

    print("开始执行官方 Conv + BN 融合...")
    fused_nn.fuse()
    print("Conv+BN 融合完成！")

    verify_equivalence(original_nn, fused_nn)

    model.model = fused_nn
    fused_pt_path = "runs/train/exp_smallobj_tuned/weights/best_fused.pt"
    model.save(fused_pt_path)
    print(f"✅ 融合后的模型已保存至：{fused_pt_path}")


if __name__ == "__main__":
    main()
