
import torch
import torch.nn as nn
import torch.nn.functional as F


# ───────────── Original SNUNet blocks ─────────────
class conv_block_nested(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.activation = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.conv1(x)
        identity = x
        x = self.activation(self.bn1(x))
        x = self.bn2(self.conv2(x))
        return self.activation(x + identity)


class up(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)

    def forward(self, x):
        return self.up(x)


class ECAMChannel(nn.Module):
    """Channel attention used by SNUNet's ensemble module (ECAM)."""
    def __init__(self, in_channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channels // ratio, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        a = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        m = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(a + m)


# ───────────── ASPP + Dual attention (added) ─────────────
class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch, branch_ch=64, rates=(2, 4, 6)):
        super().__init__()

        def br(k, d):
            return nn.Sequential(
                nn.Conv2d(in_ch, branch_ch, k, padding=0 if k == 1 else d, dilation=d, bias=False),
                nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True))

        self.b1 = br(1, 1)
        self.dilated = nn.ModuleList([br(3, r) for r in rates])
        self.gap = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, branch_ch, 1), nn.ReLU(inplace=True))
        self.project = nn.Sequential(
            nn.Conv2d(branch_ch * (2 + len(rates)), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        h, w = x.shape[-2:]
        outs = [self.b1(x)] + [b(x) for b in self.dilated]
        outs.append(F.interpolate(self.gap(x), size=(h, w), mode="bilinear", align_corners=False))
        return self.project(torch.cat(outs, dim=1))


class ChannelAttention(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        hidden = max(ch // reduction, 4)
        self.mlp = nn.Sequential(nn.Linear(ch, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, ch))

    def forward(self, x):
        w = torch.sigmoid(self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3))))
        return x * w[:, :, None, None]


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)

    def forward(self, x):
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(s))


class DualAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.channel, self.spatial = ChannelAttention(ch), SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))


# ───────────── SNUNet-CD + ASPP + Dual attention ─────────────
class SNUNetASPPDual(nn.Module):
    def __init__(self, in_ch=3, out_ch=2, use_aspp=True, use_dual=True):
        super().__init__()
        n1 = 32
        f = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]
        self.use_aspp, self.use_dual = use_aspp, use_dual

        self.pool = nn.MaxPool2d(2, 2)

        # shared encoder
        self.conv0_0 = conv_block_nested(in_ch, f[0], f[0])
        self.conv1_0 = conv_block_nested(f[0], f[1], f[1])
        self.conv2_0 = conv_block_nested(f[1], f[2], f[2])
        self.conv3_0 = conv_block_nested(f[2], f[3], f[3])
        self.conv4_0 = conv_block_nested(f[3], f[4], f[4])

        # bottleneck: fuse both dates, then ASPP and dual attention (added)
        self.fuse4 = nn.Sequential(nn.Conv2d(3 * f[4], f[4], 1, bias=False),
                                   nn.BatchNorm2d(f[4]), nn.ReLU(inplace=True))
        self.aspp = ASPP(f[4], f[4], branch_ch=64) if use_aspp else nn.Identity()
        self.bott_attn = DualAttention(f[4]) if use_dual else nn.Identity()

        self.Up1_0, self.Up2_0, self.Up3_0, self.Up4_0 = up(f[1]), up(f[2]), up(f[3]), up(f[4])
        self.Up1_1, self.Up2_1, self.Up3_1 = up(f[1]), up(f[2]), up(f[3])
        self.Up1_2, self.Up2_2 = up(f[1]), up(f[2])
        self.Up1_3 = up(f[1])

        # nested decoder
        self.conv0_1 = conv_block_nested(f[0] * 2 + f[1], f[0], f[0])
        self.conv1_1 = conv_block_nested(f[1] * 2 + f[2], f[1], f[1])
        self.conv2_1 = conv_block_nested(f[2] * 2 + f[3], f[2], f[2])
        self.conv3_1 = conv_block_nested(f[3] * 2 + f[4], f[3], f[3])

        self.conv0_2 = conv_block_nested(f[0] * 3 + f[1], f[0], f[0])
        self.conv1_2 = conv_block_nested(f[1] * 3 + f[2], f[1], f[1])
        self.conv2_2 = conv_block_nested(f[2] * 3 + f[3], f[2], f[2])

        self.conv0_3 = conv_block_nested(f[0] * 4 + f[1], f[0], f[0])
        self.conv1_3 = conv_block_nested(f[1] * 4 + f[2], f[1], f[1])

        self.conv0_4 = conv_block_nested(f[0] * 5 + f[1], f[0], f[0])

        # dual attention on the four nested outputs (added)
        self.da = nn.ModuleList([DualAttention(f[0]) if use_dual else nn.Identity() for _ in range(4)])

        # ensemble channel attention (original ECAM)
        self.ca = ECAMChannel(f[0] * 4, ratio=16)
        self.ca1 = ECAMChannel(f[0], ratio=4)
        self.conv_final = nn.Conv2d(f[0] * 4, out_ch, 1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def encode(self, x):
        x0 = self.conv0_0(x)
        x1 = self.conv1_0(self.pool(x0))
        x2 = self.conv2_0(self.pool(x1))
        x3 = self.conv3_0(self.pool(x2))
        x4 = self.conv4_0(self.pool(x3))
        return x0, x1, x2, x3, x4

    def forward(self, xA, xB):
        x0_0A, x1_0A, x2_0A, x3_0A, x4_0A = self.encode(xA)      # shared weights
        x0_0B, x1_0B, x2_0B, x3_0B, x4_0B = self.encode(xB)

        # bottleneck: both dates -> ASPP -> dual attention
        b = self.fuse4(torch.cat([torch.abs(x4_0A - x4_0B), x4_0A, x4_0B], 1))
        b = self.bott_attn(self.aspp(b))

        x0_1 = self.conv0_1(torch.cat([x0_0A, x0_0B, self.Up1_0(x1_0B)], 1))
        x1_1 = self.conv1_1(torch.cat([x1_0A, x1_0B, self.Up2_0(x2_0B)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0A, x0_0B, x0_1, self.Up1_1(x1_1)], 1))

        x2_1 = self.conv2_1(torch.cat([x2_0A, x2_0B, self.Up3_0(x3_0B)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0A, x1_0B, x1_1, self.Up2_1(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0A, x0_0B, x0_1, x0_2, self.Up1_2(x1_2)], 1))

        x3_1 = self.conv3_1(torch.cat([x3_0A, x3_0B, self.Up4_0(b)], 1))     # bottleneck feeds here
        x2_2 = self.conv2_2(torch.cat([x2_0A, x2_0B, x2_1, self.Up3_1(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0A, x1_0B, x1_1, x1_2, self.Up2_2(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0A, x0_0B, x0_1, x0_2, x0_3, self.Up1_3(x1_3)], 1))

        x0_1, x0_2, x0_3, x0_4 = [m(t) for m, t in zip(self.da, (x0_1, x0_2, x0_3, x0_4))]

        out = torch.cat([x0_1, x0_2, x0_3, x0_4], 1)
        intra = torch.sum(torch.stack((x0_1, x0_2, x0_3, x0_4)), dim=0)
        ca1 = self.ca1(intra)
        out = self.ca(out) * (out + ca1.repeat(1, 4, 1, 1))
        return self.conv_final(out)                                          # (B, 2, H, W) logits


def build_model(model_cfg):
    return SNUNetASPPDual(
        in_ch=model_cfg.get("in_ch", 3),
        out_ch=model_cfg["num_classes"],
        use_aspp=model_cfg.get("use_aspp", True),
        use_dual=model_cfg.get("use_dual", True),
    )


if __name__ == "__main__":
    a, b = torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256)
    for name, cfg in {"SNUNet + ASPP + dual attention": {},
                      "w/o ASPP": {"use_aspp": False},
                      "w/o dual attention": {"use_dual": False},
                      "w/o both (SNUNet-like)": {"use_aspp": False, "use_dual": False}}.items():
        m = build_model({"num_classes": 2, **cfg})
        print(f"{name:32s} output {tuple(m(a, b).shape)} | {sum(p.numel() for p in m.parameters()):,} params")