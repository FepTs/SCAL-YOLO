import torch
import torch.nn as nn
from copy import deepcopy
from ultralytics import YOLO
from ultralytics.nn.modules.block_new import switch_model_to_deploy

DEVICE = torch.device("cuda:0")

PRIMITIVE_TYPES = (
    nn.Conv2d,
    nn.BatchNorm2d,
    nn.ReLU,
    nn.SiLU,
    nn.LeakyReLU,
    nn.GELU,
    nn.Identity,
    nn.AvgPool2d,
    nn.MaxPool2d,
    nn.AdaptiveAvgPool2d,
    nn.Upsample,
    nn.Dropout,
    nn.ZeroPad2d,
)


def flatten_tensors(obj):
    tensors = []
    if isinstance(obj, torch.Tensor):
        tensors.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            tensors.extend(flatten_tensors(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            tensors.extend(flatten_tensors(v))
    return tensors


def compare_final_outputs(model1, model2, x):
    with torch.no_grad():
        y1 = flatten_tensors(model1(x))
        y2 = flatten_tensors(model2(x))

    if len(y1) != len(y2):
        print(f"⚠️ 输出张量数量不一致: {len(y1)} vs {len(y2)}")

    max_diff = 0.0
    mean_diff = 0.0
    cnt = 0

    for a, b in zip(y1, y2):
        if a.shape != b.shape:
            print(f"⚠️ shape不一致: {tuple(a.shape)} vs {tuple(b.shape)}")
            continue
        diff = (a - b).abs()
        max_diff = max(max_diff, diff.max().item())
        mean_diff += diff.mean().item()
        cnt += 1

    if cnt > 0:
        mean_diff /= cnt

    print("\n" + "=" * 40)
    print("📊 整网输出误差")
    print("=" * 40)
    print(f"Max Diff : {max_diff:.8f}")
    print(f"Mean Diff: {mean_diff:.8f}")
    print("=" * 40 + "\n")
    return max_diff


def register_block_hooks(model, store_dict):
    handles = []

    def make_hook(name):
        def hook(module, inp, out):
            store_dict[name] = flatten_tensors(out)

        return hook

    for name, m in model.named_modules():
        if name == "":
            continue

        if isinstance(m, PRIMITIVE_TYPES):
            continue

        if name.endswith(".conv") or name.endswith(".bn") or name.endswith(".act"):
            continue

        if isinstance(m, (nn.ModuleList, nn.ParameterList)):
            continue

        handles.append(m.register_forward_hook(make_hook(name)))

    return handles


def compare_blockwise(model1, model2, x, threshold=1e-3):
    feats1 = {}
    feats2 = {}

    handles1 = register_block_hooks(model1, feats1)
    handles2 = register_block_hooks(model2, feats2)

    with torch.no_grad():
        _ = model1(x)
        _ = model2(x)

    for h in handles1 + handles2:
        h.remove()

    print("🔍 开始逐层定位误差（按完整模块输出，而不是 .conv 子层）...\n")
    first_bad = None

    common_keys = [k for k in feats1.keys() if k in feats2]
    for k in common_keys:
        a_list = feats1[k]
        b_list = feats2[k]

        if len(a_list) != len(b_list):
            print(f"{k:60s}  tensor数量不一致: {len(a_list)} vs {len(b_list)}")
            if first_bad is None:
                first_bad = k
            continue

        layer_max = 0.0
        layer_mean = 0.0
        valid_cnt = 0

        for a, b in zip(a_list, b_list):
            if a.shape != b.shape:
                print(f"{k:60s}  shape不一致: {tuple(a.shape)} vs {tuple(b.shape)}")
                if first_bad is None:
                    first_bad = k
                valid_cnt = -1
                break

            diff = (a - b).abs()
            layer_max = max(layer_max, diff.max().item())
            layer_mean += diff.mean().item()
            valid_cnt += 1

        if valid_cnt > 0:
            layer_mean /= valid_cnt
            print(f"{k:60s}  max={layer_max:.6f}  mean={layer_mean:.6f}")

            if layer_max > threshold and first_bad is None:
                first_bad = k

    print("\n" + "=" * 50)
    if first_bad is None:
        print("✅ 未发现超过阈值的完整模块误差")
    else:
        print(f"❌ 第一处异常完整模块: {first_bad}")
    print("=" * 50 + "\n")
    return first_bad


def main():
    model_path = r"E:\Project\yolo\yolov11\c3k2DbbDevelop\runs\train\exp_smallobj_tuned2\weights\best.pt"

    print("加载模型...")
    model = YOLO(model_path)

    original_nn = model.model.to(DEVICE).eval()
    fused_nn = deepcopy(original_nn).to(DEVICE).eval()

    x = torch.randn(1, 3, 960, 960, device=DEVICE)

    print("🚀 执行 DBB 重参数化...")
    switch_model_to_deploy(fused_nn)
    fused_nn = fused_nn.to(DEVICE).eval()

    print("🚀 执行 Conv+BN 融合...")
    fused_nn.fuse()

    compare_final_outputs(original_nn, fused_nn, x)

    compare_blockwise(original_nn, fused_nn, x, threshold=1e-3)


if __name__ == "__main__":
    main()
