
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

def MobileNetV2(num_classes=27):
    model = mobilenet_v2(weights=None)
    # 修改输入通道：将 RGB 改为灰度
    model.features[0][0] = nn.Conv2d(
        in_channels=1,
        out_channels=32,
        kernel_size=3,
        stride=2,
        padding=1,
        bias=False
    )
    # 修改分类层
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    # ✅ 为兼容特征提取脚本，添加这一行
    model.feature_extraction = model.features
    return model

if __name__ == "__main__":
    net = MobileNetV2(num_classes=27)
    x = torch.randn(4, 1, 28, 28)
    y = net(x)
    print("输出维度:", y.shape)
