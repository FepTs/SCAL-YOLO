import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv

__all__ = ["C3k2_DBB"]


class RepDBBConv(nn.Module):
    """
    AS-DBB: Auxiliary-Scaled Diverse Branch Block.
    Optimized for Small Object Detection with Zero-Cost Reparameterized LayerScale.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, act=True):
        super().__init__()
        assert k == 3, "AS-DBB strictly supports k=3."
        self.c1 = c1
        self.c2 = c2
        self.k = k
        self.s = s
        self.p = 1 if p is None else p
        self.deploy = False

        self.act = nn.SiLU() if act else nn.Identity()

        # ==========================================
        # 1. 主分支 (Main Branch) - 承载预训练权重
        # ==========================================
        self.rbr_dense = Conv(c1, c2, k, s, p=self.p, act=False)

        # ==========================================
        # 2. 辅助分支 (Auxiliary Branches) - 探索小目标高频特征
        # ==========================================
        self.rbr_1x1 = Conv(c1, c2, 1, s, p=0, act=False)
        self.rbr_1x3 = Conv(c1, c2, (1, 3), (s, s), p=(0, 1), act=False)
        self.rbr_3x1 = Conv(c1, c2, (3, 1), (s, s), p=(1, 0), act=False)
        self.rbr_identity = nn.BatchNorm2d(c1) if (c1 == c2 and s == 1) else None

        # ==========================================
        # 3. 核心创新：可学习的通道缩放因子 (LayerScale)
        # 初始化为 0.01，压制初期梯度方差，防止损失震荡
        # ==========================================
        self.alpha = nn.Parameter(torch.ones(1, c2, 1, 1) * 0.01)

        self.rbr_reparam = None

    @staticmethod
    def _fuse_conv_bn_tensor(conv: nn.Conv2d, bn: nn.BatchNorm2d):
        if conv.bias is None:
            bias = torch.zeros(conv.weight.size(0), device=conv.weight.device, dtype=conv.weight.dtype)
        else:
            bias = conv.bias

        w = conv.weight
        std = torch.sqrt(bn.running_var + bn.eps)
        gamma = bn.weight
        beta = bn.bias
        mean = bn.running_mean

        w_fused = w * (gamma / std).reshape(-1, 1, 1, 1)
        b_fused = beta + (bias - mean) * gamma / std
        return w_fused, b_fused

    @staticmethod
    def _fuse_bn_only_as_kernel_bias(channels: int, bn: nn.BatchNorm2d, k: int, device, dtype):
        kernel = torch.zeros((channels, channels, k, k), device=device, dtype=dtype)
        center = k // 2
        for i in range(channels):
            kernel[i, i, center, center] = 1.0

        bias = torch.zeros(channels, device=device, dtype=dtype)

        std = torch.sqrt(bn.running_var + bn.eps)
        gamma = bn.weight
        beta = bn.bias
        mean = bn.running_mean

        kernel = kernel * (gamma / std).reshape(-1, 1, 1, 1)
        bias = beta + (bias - mean) * gamma / std
        return kernel, bias

    @staticmethod
    def _pad_1x1_to_kxk(kernel_1x1: torch.Tensor, k: int):
        out_channels, in_channels, _, _ = kernel_1x1.shape
        kernel_k = torch.zeros((out_channels, in_channels, k, k),
                               device=kernel_1x1.device,
                               dtype=kernel_1x1.dtype)
        center = k // 2
        kernel_k[:, :, center:center + 1, center:center + 1] = kernel_1x1
        return kernel_k

    @staticmethod
    def _pad_1x3_to_3x3(kernel_1x3: torch.Tensor):
        out_channels, in_channels, _, _ = kernel_1x3.shape
        kernel_3x3 = torch.zeros((out_channels, in_channels, 3, 3),
                                 device=kernel_1x3.device,
                                 dtype=kernel_1x3.dtype)
        kernel_3x3[:, :, 1:2, :] = kernel_1x3
        return kernel_3x3

    @staticmethod
    def _pad_3x1_to_3x3(kernel_3x1: torch.Tensor):
        out_channels, in_channels, _, _ = kernel_3x1.shape
        kernel_3x3 = torch.zeros((out_channels, in_channels, 3, 3),
                                 device=kernel_3x1.device,
                                 dtype=kernel_3x1.dtype)
        kernel_3x3[:, :, :, 1:2] = kernel_3x1
        return kernel_3x3

    def get_equivalent_kernel_bias(self):
        """
        计算 AS-DBB 的等效卷积核。
        数学公式: W_fused = W_main + alpha * (W_1x1 + W_1x3 + W_3x1 + W_id)
        """
        device = self.rbr_dense.conv.weight.device
        dtype = self.rbr_dense.conv.weight.dtype

        # 1. 提取主分支权重
        k_main, b_main = self._fuse_conv_bn_tensor(self.rbr_dense.conv, self.rbr_dense.bn)

        # 2. 提取并对齐所有辅助分支权重
        k1, b1 = self._fuse_conv_bn_tensor(self.rbr_1x1.conv, self.rbr_1x1.bn)
        k1 = self._pad_1x1_to_kxk(k1, self.k)

        k1x3, b1x3 = self._fuse_conv_bn_tensor(self.rbr_1x3.conv, self.rbr_1x3.bn)
        k1x3 = self._pad_1x3_to_3x3(k1x3)

        k3x1, b3x1 = self._fuse_conv_bn_tensor(self.rbr_3x1.conv, self.rbr_3x1.bn)
        k3x1 = self._pad_3x1_to_3x3(k3x1)

        if self.rbr_identity is not None:
            kid, bid = self._fuse_bn_only_as_kernel_bias(self.c1, self.rbr_identity, self.k, device, dtype)
        else:
            kid = torch.zeros_like(k_main)
            bid = torch.zeros_like(b_main)

        # 3. 辅助分支求和
        k_aux = k1 + k1x3 + k3x1 + kid
        b_aux = b1 + b1x3 + b3x1 + bid

        # 4. 完美融合缩放因子 alpha (核心数学推导实现)
        alpha_weight = self.alpha.view(-1, 1, 1, 1)  # [c2, 1, 1, 1]
        alpha_bias = self.alpha.view(-1)  # [c2]

        kernel = k_main + k_aux * alpha_weight
        bias = b_main + b_aux * alpha_bias

        return kernel, bias

    def switch_to_deploy(self):
        if self.deploy:
            return

        kernel, bias = self.get_equivalent_kernel_bias()

        self.rbr_reparam = nn.Conv2d(
            in_channels=self.c1, out_channels=self.c2,
            kernel_size=self.k, stride=self.s,
            padding=self.p, bias=True
        )
        self.rbr_reparam.weight.data.copy_(kernel)
        self.rbr_reparam.bias.data.copy_(bias)

        # 清除内存
        for attr in ['rbr_dense', 'rbr_1x1', 'rbr_1x3', 'rbr_3x1', 'rbr_identity', 'alpha']:
            if hasattr(self, attr):
                self.__delattr__(attr)

        self.deploy = True

    def forward(self, x):
        if self.deploy:
            return self.act(self.rbr_reparam(x))

        # 训练态前向传播：主分支 + alpha * (辅助分支求和)
        out_main = self.rbr_dense(x)

        out_aux = self.rbr_1x1(x) + self.rbr_1x3(x) + self.rbr_3x1(x)
        if self.rbr_identity is not None:
            out_aux = out_aux + self.rbr_identity(x)

        # 广播相乘：利用 alpha 压制初期方差，保证收敛极其平滑
        out = out_main + self.alpha * out_aux

        return self.act(out)


class DBBBottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1, act=True)
        self.cv2 = RepDBBConv(c2, c2, k=3, s=1, p=1, act=True)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3k2_DBB(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)

        self.cv1 = Conv(c1, 2 * c_, 1, 1, act=True)
        self.cv2 = Conv((2 + n) * c_, c2, 1, 1, act=True)
        self.m = nn.ModuleList(DBBBottleneck(c_, c_, shortcut) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def switch_model_to_deploy(model: nn.Module):
    model.eval()
    for m in list(model.modules()):
        if isinstance(m, RepDBBConv):
            m.switch_to_deploy()