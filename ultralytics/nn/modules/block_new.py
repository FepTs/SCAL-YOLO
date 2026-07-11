import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv, autopad
from ultralytics.nn.modules.head import Detect

__all__ = [
    "C3k2_ASSA", "C3k2_EMA", "DySample",
    "LSKA", "MSCSPSPPF", "CFA", "LPConv",
    "C3k2_SimAM", "LWAF", "Detect_CGA",
    "HFDG", "LWAF3", "MSDConv", "LFE"
    ]

class LWAF(nn.Module):
    """
    轻量级加权融合，让网络自动学习上下采样特征图的权重。
    """
    def __init__(self, n=2, dimension=1):
        super().__init__()
        self.d = dimension
        self.w = nn.Parameter(torch.ones(n, dtype=torch.float32), requires_grad=True)
        self.epsilon = 1e-4

    def forward(self, x):
        assert len(x) >= 2, f"LWAF expects at least 2 inputs, got {len(x)}"
        target_size = x[0].shape[-2:]
        x = [
            xi if xi.shape[-2:] == target_size
            else F.interpolate(xi, size=target_size, mode='nearest')
            for xi in x
        ]

        w = F.softplus(self.w[:len(x)])
        weight = w / (torch.sum(w, dim=0) + self.epsilon)

        return torch.cat([x[i] * weight[i] for i in range(len(x))], self.d)


class ContextGuidedBlock(nn.Module):
    def __init__(self, c, residual_init=0.1):
        super().__init__()
        self.dw_local = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU()
        )
        self.dw_context = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=2, dilation=2, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU()
        )
        self.pw_conv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c)
        )
        self.res_scale = nn.Parameter(torch.tensor(residual_init, dtype=torch.float32))

    def forward(self, x):
        feat = self.dw_local(x) + self.dw_context(x)
        feat = self.pw_conv(feat)
        return x + feat * self.res_scale


class Detect_CGA(Detect):
    """
    上下文引导检测头：在标准 Detect 之前，对每个尺度的特征施加
    ContextGuidedBlock（局部+上下文双分支 + 残差缩放），增强对
    遥感场景中目标与环境关系的建模能力。
    reg_max 保持与 Detect 默认一致（16），以兼容预训练权重。
    """
    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)
        self.cga = nn.ModuleList(ContextGuidedBlock(c) for c in ch)

    def forward(self, x):
        for i in range(self.nl):
            x[i] = self.cga[i](x[i])
        return super().forward(x)


class MSCSPSPPF(nn.Module):
    """
    面向小目标检测的 SPPF 改进版，引入 CSP 式分流，减少信息损失。
    思路：
    1) 先用 1x1 卷积扩展通道
    2) 一半通道走轻量金字塔池化分支
    3) 另一半通道保留捷径信息
    4) 最后 concat 再融合
    """
    def __init__(self, c1, c2, k=5, e=0.75):
        super().__init__()
        c_ = max(1, int(c2 * e))
        # 先映射到 2*c_，然后一分为二
        self.cv1 = Conv(c1, 2 * c_, 1, 1)
        # 池化分支：四层特征拼接后压缩
        self.cv2 = Conv(4 * c_, c_, 1, 1)
        # 最终融合：池化分支 + 旁路分支
        self.cv3 = Conv(2 * c_, c2, 1, 1)

        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        # 分成两支：x1 走池化增强，x2 走捷径保信息
        x1, x2 = self.cv1(x).chunk(2, 1)
        y1 = x1
        y2 = self.m(y1)
        y3 = self.m(y2)
        y4 = self.m(y3)
        # 池化分支融合
        y = self.cv2(torch.cat((y1, y2, y3, y4), 1))
        # CSP式最终融合
        return self.cv3(torch.cat((y, x2), 1))

class LFE(nn.Module):
    """
    Lateral Feature Enhancer（横向特征增强器）
    定位：FPN 横向连接前，对 backbone lateral 特征做轻量重标定。
    修复了方差为0时的 NaN 梯度陷阱。
    """

    def __init__(self, c, r=8):
        super().__init__()
        mid = max(c // r, 16)
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.ca = nn.Sequential(
            nn.Conv2d(c * 2, mid, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(mid, c, 1, bias=False),
            nn.Sigmoid()
        )

        # 局部空间汇聚
        self.dw = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU()

        # 残差缩放，使用 0.1 保证初始阶段网络与 baseline 行为一致，平滑过渡
        self.res_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(self, x):
        mean = self.gap(x)
        # 【关键修复】加上 1e-5 防止 sqrt(0) 导致梯度爆炸产生 NaN
        std = (self.gap((x - mean) ** 2) + 1e-5).sqrt()

        ca = self.ca(torch.cat([mean, std], dim=1))
        y = self.act(self.bn(self.dw(x))) * ca

        return x + self.res_scale * y


class MSDConv(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        c_ = max(c1 // 2, 16)
        # 这里默认调用了 YOLO 的 Conv (包含 BN + SiLU)
        self.reduce = Conv(c1, c_, 1, 1)

        self.dw1 = nn.Conv2d(c_, c_, kernel_size=3, padding=1, groups=c_, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)

        self.dw2 = nn.Conv2d(c_, c_, kernel_size=3, padding=2, dilation=2, groups=c_, bias=False)
        self.bn2 = nn.BatchNorm2d(c_)

        self.act = nn.SiLU()
        self.fuse = Conv(c_ * 2, c2, 1, 1)

    def forward(self, x):
        x_c = self.reduce(x)
        b1 = self.act(self.bn1(self.dw1(x_c)))
        b2 = self.act(self.bn2(self.dw2(x_c)))
        feat = torch.cat([b1, b2], dim=1)  # 移除下采样，HFDG 专注原位特征增强
        return self.fuse(feat)


# 使用中心化方差 E[(x-μ)²] 代替 E[x²]-E[x]²
class HFGate(nn.Module):
    """
    高频感知门控 Pro 版
    均值编码低频全局结构，方差编码高频局部能量，
    两者拼接后让网络自适应地放大高频区域的权重。
    """
    def __init__(self, c):
        super().__init__()
        hidden = max(8, c // 4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Sequential(
            nn.Conv2d(c * 2, hidden, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, c, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        mean = self.gap(x)
        var = self.gap((x - mean) ** 2)
        return self.conv(torch.cat([mean, var], dim=1))


class HFDG(nn.Module):
    """
    高频细节引导模块
    """
    def __init__(self, c1, c2, alpha=0.1):
        super().__init__()
        self.msdc           = MSDConv(c1, c2)
        self.alpha          = alpha
        self.gate           = HFGate(c2)
        # 纯线性投影：无 BN / 激活，保持残差分支的线性语义
        self.semantic_align = nn.Conv2d(c2, c2, 1, bias=False)

    def forward(self, x):
        feat    = self.msdc(x)
        feat    = feat * self.gate(feat)
        aligned = self.semantic_align(feat)
        return feat + self.alpha * (aligned - feat)


class LWAF3(nn.Module):
    """
    三路加权拼接融合。
    配合通道对齐后三路 512ch 等宽，信息贡献比例均衡。
    """
    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension
        init_weights = torch.tensor([1.0, 1.0, 0.5], dtype=torch.float32)
        self.w = nn.Parameter(init_weights, requires_grad=True)
        self.epsilon = 1e-4

    def forward(self, x):
        assert len(x) == 3, f"LWAF3 expects 3 inputs, got {len(x)}"
        target_size = x[0].shape[-2:]
        x = [
            xi if xi.shape[-2:] == target_size
            else F.interpolate(xi, size=target_size, mode='nearest')
            for xi in x
        ]

        w = F.softplus(self.w)
        weight = w / (torch.sum(w, dim=0) + self.epsilon)

        return torch.cat(
            [x[0] * weight[0], x[1] * weight[1], x[2] * weight[2]],
            dim=self.d
        )

class SimAM(nn.Module):
    """
    SimAM: 无参数的空间与通道协同注意力机制。
    基于能量函数，天生适合凸显复杂背景中的“微小孤立异常点（小目标）”。
    没有任何可学习参数，完美继承预训练权重。
    """

    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 计算空间维度均值
        mu = x.mean(dim=[2, 3], keepdim=True)
        # 计算方差相关项
        x_minus_mu_square = (x - mu).pow(2)
        # n 为特征图上的像素点总数减 1
        n = x.size(2) * x.size(3) - 1
        var = x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n

        # 核心能量函数：计算每个像素点与其周围环境的差异度
        y = x_minus_mu_square / (4 * (var + self.e_lambda)) + 0.5

        # 将计算出的能量权重用 Sigmoid 激活后，乘回原特征图
        return x * self.sigmoid(y)


class SimAMBottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1, act=True)
        self.cv2 = Conv(c2, c2, 3, 1, p=1, act=True)
        # 在残差相加前，插入无参数的 SimAM，过滤背景，高亮小目标
        self.simam = SimAM()
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.simam(y)
        return x + y if self.add else y


class C3k2_SimAM(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, 2 * c_, 1, 1, act=True)
        self.cv2 = Conv((2 + n) * c_, c2, 1, 1, act=True)
        self.m = nn.ModuleList(SimAMBottleneck(c_, c_, shortcut) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class ConvolutionLayer(nn.Module):
    """标准卷积层，包含卷积、批归一化和激活函数"""
    default_activation = nn.SiLU() # 默认激活函数

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None,
                 groups=1, dilation=1, activation=True):
        """初始化卷积层参数"""
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride,
            autopad(kernel_size, padding, dilation),
            groups=groups, dilation=dilation, bias=False
        )
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.activation = self.default_activation if activation is True else \
            activation if isinstance(activation, nn.Module) else nn.Identity()


    def forward(self, x):
        """前向传播：卷积 -> 批归一化 -> 激活"""
        return self.activation(self.batch_norm(self.conv(x)))

    def forward_fused(self, x):
        """融合批归一化的前向传播：卷积 -> 激活"""
        return self.activation(self.conv(x))

class ChannelAttention(nn.Module):
    """通道注意力模块，通过卷积和全局池化提取通道特征"""
    def __init__(self, channels):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(
            channels, channels, kernel_size=3,
            stride=1, padding=1, groups=channels
        )
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """通道注意力计算流程"""
        x = self.depthwise_conv(x)
        x = self.global_pooling(x)
        attention_map = self.sigmoid(x)
        return attention_map


class SpatialAttention(nn.Module):
    """空间注意力模块，通过卷积提取空间特征"""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=1, stride=1)
        self.batch_norm = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """空间注意力计算流程"""
        x = self.conv(x)
        x = self.batch_norm(x)
        attention_map = self.sigmoid(x)
        return attention_map

class CFA(nn.Module):
    """
    Cross-Feature Attention (CFA-Small) - 特化于小目标的交叉特征注意力
    """

    def __init__(self, channels):
        super().__init__()
        self.main_channels = channels - channels // 4
        self.sub_channels = channels // 4

        # 主分支处理大部分通道
        self.main_branch_conv1 = ConvolutionLayer(self.main_channels, self.main_channels, kernel_size=3, stride=1,
                                                  padding=1)
        self.main_branch_conv2 = ConvolutionLayer(self.main_channels, self.main_channels, kernel_size=3, stride=1,
                                                  padding=1)
        self.main_branch_conv3 = ConvolutionLayer(self.main_channels, channels, kernel_size=1, stride=1)

        # 子分支处理剩余通道
        self.sub_branch_conv = ConvolutionLayer(self.sub_channels, channels, kernel_size=1, stride=1)

        # 注意力模块
        self.spatial_attention = SpatialAttention(channels)
        self.channel_attention = ChannelAttention(channels)

    def forward(self, x):
        """特征组合模块前向传播"""
        # 特征分割
        main_features, sub_features = torch.split(x, [self.main_channels, self.sub_channels], dim=1)

        # 主分支特征处理
        processed_main_features = self.main_branch_conv1(main_features)
        processed_main_features = self.main_branch_conv2(processed_main_features)
        processed_main_features = self.main_branch_conv3(processed_main_features)

        # 子分支特征处理
        processed_sub_features = self.sub_branch_conv(sub_features)

        # 注意力机制应用 ===> 可以更换我们之前的任意注意力模块
        spatial_attended_features = self.spatial_attention(processed_sub_features) * processed_main_features
        channel_attended_features = self.channel_attention(processed_main_features) * processed_sub_features

        # 特征融合
        combined_features = spatial_attended_features + channel_attended_features
        return combined_features


class LPConv(nn.Module):
    """
    轻量化风车卷积
    """
    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        c_ = max(c1 // 2, 16)
        self.reduce = Conv(c1, c_, 1, 1)

        # 在 s=2 时完美对齐标准对称 Padding。
        pad_val = k - 1
        p = [
            (pad_val, 0, 0, 0),   # 左
            (0, pad_val, 0, 0),   # 右
            (0, 0, pad_val, 0),   # 上
            (0, 0, 0, pad_val),   # 下
        ]
        self.pad  = nn.ModuleList([nn.ZeroPad2d(padding=p[g]) for g in range(4)])
        self.cw   = nn.Conv2d(c_, c_, (1, k), stride=s, padding=0, groups=c_, bias=False)
        self.ch   = nn.Conv2d(c_, c_, (k, 1), stride=s, padding=0, groups=c_, bias=False)
        self.fuse = Conv(c_ * 4, c2, 1, 1)

    def forward(self, x):
        x_c = self.reduce(x)
        yw0 = self.cw(self.pad[0](x_c))
        yw1 = self.cw(self.pad[1](x_c))
        yh0 = self.ch(self.pad[2](x_c))
        yh1 = self.ch(self.pad[3](x_c))

        return self.fuse(torch.cat([yw0, yw1, yh0, yh1], dim=1))


class DySample(nn.Module):
    """
    2D dynamic upsampling via grid_sample.
    输入输出：
        x: [B, C, H, W]
        y: [B, C, H*scale, W*scale]
    """
    def __init__(self, in_channels, scale=2, style='lp', groups=4, dyscope=False):
        super().__init__()
        assert style in ['lp', 'pl']
        self.scale = scale
        self.style = style
        self.groups = groups
        self.dyscope = dyscope

        assert in_channels % groups == 0, "in_channels must be divisible by groups"

        # 这里保持二维采样，所以 offset 只预测 2D 偏移
        # 每个 group、每个子像素都预测一个 (dx, dy)
        out_channels = 2 * groups * scale * scale

        if style == 'pl':
            assert in_channels >= scale ** 2 and in_channels % (scale ** 2) == 0
            in_channels = in_channels // (scale ** 2)

        self.offset = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.normal_init(self.offset, std=0.001)

        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            self.constant_init(self.scope, val=0.0)

    def normal_init(self, module, mean=0.0, std=1.0, bias=0.0):
        nn.init.normal_(module.weight, mean, std)
        if module.bias is not None:
            nn.init.constant_(module.bias, bias)

    def constant_init(self, module, val, bias=0.0):
        nn.init.constant_(module.weight, val)
        if module.bias is not None:
            nn.init.constant_(module.bias, bias)

    def _base_grid(self, h, w, device, dtype, scale):
        # 生成输出分辨率对应的“基础采样网格”
        # align_corners=False 的归一化坐标
        ys = torch.arange(h * scale, device=device, dtype=dtype) / scale - 0.5
        xs = torch.arange(w * scale, device=device, dtype=dtype) / scale - 0.5

        ys = (2.0 * (ys + 0.5) / h) - 1.0
        xs = (2.0 * (xs + 0.5) / w) - 1.0

        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        base_grid = torch.stack((grid_x, grid_y), dim=-1)  # [H*s, W*s, 2]
        return base_grid

    def forward(self, x):
        b, c, h, w = x.shape
        g = self.groups
        s = self.scale

        if self.style == 'pl':
            x = F.pixel_unshuffle(x, s)
            b, c, h, w = x.shape

        # [B, 2*G*s^2, H, W]
        offset = self.offset(x)
        offset = torch.tanh(offset)  # 限制偏移幅度，训练更稳

        if self.dyscope:
            offset = offset * torch.sigmoid(self.scope(x))

        # 上采样偏移到目标分辨率： [B, 2G, H*s, W*s]
        offset = F.pixel_shuffle(offset, s)

        # 变成每个 group 的 2D 偏移: [B*G, H*s, W*s, 2]
        offset = offset.view(b, g, 2, h * s, w * s).permute(0, 1, 3, 4, 2).contiguous()
        offset = offset.view(b * g, h * s, w * s, 2)

        # 原始输入按 group 切分到 batch 维： [B*G, C/G, H, W]
        xg = x.view(b * g, c // g, h, w)

        # 基础网格 + 学习到的偏移
        base_grid = self._base_grid(h, w, x.device, x.dtype, s)
        base_grid = base_grid.unsqueeze(0).expand(b * g, -1, -1, -1).contiguous()

        # 偏移归一化到 [-1, 1] 坐标系附近
        # 这里乘一个相对较小的系数，防止初期发散
        grid = base_grid + offset * (2.0 / max(h, w)) * 0.5

        out = F.grid_sample(
            xg, grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )

        # 合并 group 维度
        out = out.view(b, c, h * s, w * s)
        return out


class LSKA(nn.Module):
    """
    Large Separable Kernel Attention
    输入输出通道一致，适合插在 YOLO backbone / neck 中。
    """
    def __init__(self, dim, k_size=7):
        super().__init__()
        assert k_size % 2 == 1 and k_size >= 3, "k_size must be odd and >= 3"

        p = (k_size - 1) // 2

        # 两级串联的深度可分离大核注意力
        self.conv0h = nn.Conv2d(
            dim, dim, kernel_size=(1, k_size), stride=1,
            padding=(0, p), groups=dim, bias=True
        )
        self.conv0v = nn.Conv2d(
            dim, dim, kernel_size=(k_size, 1), stride=1,
            padding=(p, 0), groups=dim, bias=True
        )
        self.conv1h = nn.Conv2d(
            dim, dim, kernel_size=(1, k_size), stride=1,
            padding=(0, p), groups=dim, bias=True
        )
        self.conv1v = nn.Conv2d(
            dim, dim, kernel_size=(k_size, 1), stride=1,
            padding=(p, 0), groups=dim, bias=True
        )

        self.proj = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.gate = nn.Tanh()

        self._init_weights()

    def _init_weights(self):
        for m in [self.conv0h, self.conv0v, self.conv1h, self.conv1v, self.proj]:
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        attn = self.conv0h(x)
        attn = self.conv0v(attn)
        attn = self.conv1h(attn)
        attn = self.conv1v(attn)
        attn = self.proj(attn)
        attn = self.gate(attn)          # 限制到 [-1, 1]
        return x * (1.0 + attn)         # 保持残差路径，训练更稳


class EMA(nn.Module):
    """
    Efficient Multi-Scale Attention Mechanism
    特化于小目标：通过X和Y方向的一维池化，精准保留小目标在复杂背景中的空间坐标响应。
    """
    def __init__(self, channels, factor=8):
        super(EMA, self).__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)  # b*g, c//g, h, w
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)

class EMABottleneck(nn.Module):
    """结合 EMA 注意力的瓶颈层"""
    def __init__(self, c1, c2, shortcut=True):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1, act=True)
        self.cv2 = Conv(c2, c2, 3, 1, p=1, act=True)
        self.ema = EMA(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.ema(self.cv2(self.cv1(x)))
        return x + y if self.add else y

class C3k2_EMA(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, 2 * c_, 1, 1, act=True)
        self.cv2 = Conv((2 + n) * c_, c2, 1, 1, act=True)
        self.m = nn.ModuleList(EMABottleneck(c_, c_, shortcut) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

"""**************************************************"""


class SparseFocusAttention(nn.Module):
    """升级版空间注意力：使用 7x7 大核卷积，更好地捕捉小目标周围的局部对比度"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        mean_out = torch.mean(x, dim=1, keepdim=True)
        attn = torch.cat([max_out, mean_out], dim=1)
        return x * self.sigmoid(self.conv(attn))


class AdaptiveScaleDWConv(nn.Module):
    """
    轻量版自适应尺度感知卷积 针对小目标优化的自适应尺度卷积
    移除 d=2 空洞卷积的网格效应，改用 3x3 和 5x5(通过两个3x3叠加) 捕获不同尺度，
    保护小目标的像素级完整性。
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        # 局部分支：感受野 3x3
        self.branch_local = Conv(channels, channels, k=3, s=1, p=1, g=channels)
        # 上下文分支：用两个 3x3 模拟 5x5，避免 dilation 带来的网格像素丢失
        self.branch_context = nn.Sequential(
            Conv(channels, channels, k=3, s=1, p=1, g=channels),
            Conv(channels, channels, k=3, s=1, p=1, g=channels)
        )

        # 修复点：移除 BatchNorm，使用带降维的 1x1 卷积（类似原版，但更稳定）
        d_channels = max(channels // reduction, 16)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, d_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_channels, channels * 2, 1, bias=False)
        )
        self.pw_conv = Conv(channels, channels, k=1, s=1)

    def forward(self, x):
        feat_local = self.branch_local(x)
        feat_context = self.branch_context(x)

        U = feat_local + feat_context
        attn = self.attention(U).sigmoid()

        B, C, _, _ = feat_local.shape
        attn = attn.view(B, 2, C, 1, 1)

        # 动态融合
        V = feat_local * attn[:, 0, :, :, :] + feat_context * attn[:, 1, :, :, :]
        return self.pw_conv(V)


class ASSABottleneckLite(nn.Module):
    def __init__(self, c1, c2, shortcut=True):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1, act=True)
        self.cv2 = AdaptiveScaleDWConv(c2)
        self.attn = SparseFocusAttention(kernel_size=3)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv1(x)
        y = self.cv2(y)
        y = self.attn(y)
        return x + y if self.add else y


class C3k2_ASSA(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, 2 * c_, 1, 1, act=True)
        self.cv2 = Conv((2 + n) * c_, c2, 1, 1, act=True)
        self.m = nn.ModuleList(ASSABottleneckLite(c_, c_, shortcut) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

