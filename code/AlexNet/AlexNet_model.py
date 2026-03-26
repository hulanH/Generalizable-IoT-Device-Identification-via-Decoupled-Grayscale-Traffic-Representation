
import torch
import torch.nn as nn
from torchvision.models import alexnet

def AlexNet(num_classes=27, input_size=28):
    model = alexnet(weights=None)

    # 1修改输入层：RGB → 灰度
    model.features[0] = nn.Conv2d(
        in_channels=1,
        out_channels=64,
        kernel_size=3,   # 原来是11
        stride=1,        # 原来是4，太大
        padding=1
    )

    # 2️动态计算 flatten size（一定要包含 avgpool）
    with torch.no_grad():
        dummy = torch.zeros(1, 1, input_size, input_size)
        feat = model.features(dummy)
        feat = model.avgpool(feat)  # 关键补充这一行
        flattened_size = feat.view(1, -1).size(1)
        print(f"Flattened size = {flattened_size}")

    # 3️重构全连接层
    model.classifier = nn.Sequential(
        nn.Dropout(),
        nn.Linear(flattened_size, 4096),
        nn.ReLU(inplace=True),
        nn.Dropout(),
        nn.Linear(4096, 4096),
        nn.ReLU(inplace=True),
        nn.Linear(4096, num_classes)
    )

    # 4️特征提取接口
    model.feature_extraction = nn.Sequential(
        model.features,
        model.avgpool
    )

    return model


if __name__ == "__main__":
    net = AlexNet(num_classes=27, input_size=28)
    x = torch.randn(4, 1, 28, 28)
    y = net(x)
    print("输出维度:", y.shape)
    feat = net.feature_extraction(x)
    print("特征输出形状:", feat.shape)
    print("Flatten后维度:", feat.view(feat.size(0), -1).shape)
