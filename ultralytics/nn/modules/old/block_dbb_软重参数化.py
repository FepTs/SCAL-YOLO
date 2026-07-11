import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv

__all__ = ["C3k2_DBB"]


class RepDBBConv(nn.Module):
    """
    Diverse Branch Block optimized for Small Object Detection with Soft-RepInit.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, act=True):
        super().__init__()
        assert k == 3, "Optimized DBB currently only supports k=3."
        self.c1 = c1
        self.c2 = c2
        self.k = k
        self.s = s
        self.p = 1 if p is None else p
        self.deploy = False

        self.act = nn.SiLU() if act else nn.Identity()

        # 1) 主干分支: 3x3 (承载 YOLO 原本的预训练知识)
        self.rbr_dense = Conv(c1, c2, k, s, p=self.p, act=False)

        # 2) 跨通道点特征分支: 1x1
        self.rbr_1x1 = Conv(c1, c2, 1, s, p=0, act=False)

        # 3) 边缘增强分支: 1x3 和 3x1 (小目标机翼、机身的高频特征捕捉)
        self.rbr_1x3 = Conv(c1, c2, (1, 3), (s, s), p=(0, 1), act=False)
        self.rbr_3x1 = Conv(c1, c2, (3, 1), (s, s), p=(1, 0), act=False)

        # 4) 恒等映射分支 (Identity)
        self.rbr_identity = nn.BatchNorm2d(c1) if (c1 == c2 and s == 1) else None

        self.rbr_reparam = None

        # ==========================================
        # 核心创新：Soft-RepInit (软重参数化初始化)
        # 初始化为 0.05 而非 0，打破梯度饥饿，与主分支同步收敛
        # ==========================================
        self._soft_init_bn(self.rbr_1x1.bn, val=0.05)
        self._soft_init_bn(self.rbr_1x3.bn, val=0.05)
        self._soft_init_bn(self.rbr_3x1.bn, val=0.05)

    def _soft_init_bn(self, bn, val=0.05):
        """赋予 BN 的缩放系数 gamma 一个极小的正初始值"""
        if hasattr(bn, 'weight') and bn.weight is not None:
            nn.init.constant_(bn.weight, val)

    @staticmethod
    def _fuse_conv_bn_tensor(conv: nn.Conv2d, bn: nn.BatchNorm2d):
        """融合 Conv2d + BatchNorm2d"""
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
        """将纯 BN 转化为等效卷积"""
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
        device = self.rbr_dense.conv.weight.device
        dtype = self.rbr_dense.conv.weight.dtype

        k3, b3 = self._fuse_conv_bn_tensor(self.rbr_dense.conv, self.rbr_dense.bn)

        k1, b1 = self._fuse_conv_bn_tensor(self.rbr_1x1.conv, self.rbr_1x1.bn)
        k1 = self._pad_1x1_to_kxk(k1, self.k)

        k1x3, b1x3 = self._fuse_conv_bn_tensor(self.rbr_1x3.conv, self.rbr_1x3.bn)
        k1x3 = self._pad_1x3_to_3x3(k1x3)

        k3x1, b3x1 = self._fuse_conv_bn_tensor(self.rbr_3x1.conv, self.rbr_3x1.bn)
        k3x1 = self._pad_3x1_to_3x3(k3x1)

        if self.rbr_identity is not None:
            kid, bid = self._fuse_bn_only_as_kernel_bias(self.c1, self.rbr_identity, self.k, device, dtype)
        else:
            kid = torch.zeros_like(k3)
            bid = torch.zeros_like(b3)

        kernel = k3 + k1 + k1x3 + k3x1 + kid
        bias = b3 + b1 + b1x3 + b3x1 + bid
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

        for attr in ['rbr_dense', 'rbr_1x1', 'rbr_1x3', 'rbr_3x1', 'rbr_identity']:
            if hasattr(self, attr):
                self.__delattr__(attr)

        self.deploy = True

    def forward(self, x):
        if self.deploy:
            return self.act(self.rbr_reparam(x))

        out = self.rbr_dense(x)
        out = out + self.rbr_1x1(x)
        out = out + self.rbr_1x3(x)
        out = out + self.rbr_3x1(x)

        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)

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