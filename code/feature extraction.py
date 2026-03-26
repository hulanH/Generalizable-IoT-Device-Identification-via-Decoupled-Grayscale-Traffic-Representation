from SENet256.SENet128 import senet34_128
from SENet256.SENet512 import senet34_512
from SENet256.SENet256_model import senet34
# from attention_qvsame128.attention_qvsame128_model import senet34
# from AlexNet.AlexNet256 import AlexNet
# from MobileNet.MobileNet256 import MobileNetV2
# from VggNet256.VggNet256_model import VGG
# from SE512.SENet512_model import senet34
import numpy as np
import torch
from torchvision import transforms, datasets
from MobileNet.mobileNet import MobileNetV2
from AlexNet.AlexNet_model import AlexNet
from VGG.vgg import vgg

DATA = "UNSW2019"
MODEL = "SENet512"

NUM_CLASSES = 27   #记得改,UNSW2018=27  CIC=40 IMC=55 UNSW2019=27

transform = transforms.Compose([transforms.Grayscale(num_output_channels=1), transforms.ToTensor(), transforms.Normalize((0.5), (0.5))])

val_dataset = datasets.ImageFolder(root=rf"E:\flow_layer\dataProcess_IMC2019\val_img_IMC2019", transform=transform)

val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
dev_list = val_dataset.classes
print(dev_list)

net = senet34(num_classes=NUM_CLASSES)
#net = senet34_512(num_classes=NUM_CLASSES)
# net = MobileNetV2(num_classes=NUM_CLASSES)
# net = AlexNet(num_classes=NUM_CLASSES)
# net = vgg(num_classes=NUM_CLASSES)

#et.load_state_dict(torch.load(rf"SENet256/{MODEL}/{MODEL}_parameters_{DATA}.pth"))

#拓展验证
state_dict =torch.load(rf"SENet256/{MODEL}/{MODEL}_parameters_{DATA}.pth")
state_dict.pop('classification.weight', None)
state_dict.pop('classification.bias', None)
# # #参数是CIC用这个
# # state_dict.pop('classifier.1.weight', None)
# # state_dict.pop('classifier.1.bias', None)
# ###VGG用下面的
# # state_dict.pop('classifier.6.weight', None)
# # state_dict.pop('classifier.6.bias', None)
# #
net.load_state_dict(state_dict, strict=False)


net.eval()
data_all = []
label_all = []
for data in val_loader:
    images, labels = data

    images = net.feature_extraction(images)
    images = images.detach().numpy()
    images = images.reshape(images.shape[0], images.shape[1])

    ####AlexNet、VGG用下面这个
    # with torch.no_grad():
    #     feats = net.feature_extraction(images)  # 输出通常是 [batch, C, H, W]
    #     feats = feats.view(feats.size(0), -1)  # 展平为 [batch, feature_dim]
    #     images = feats.cpu().numpy()  # 转为 numpy

    labels = labels.numpy()
    data_all.append(images)
    label_all.append(labels)

data_all = np.concatenate(data_all, axis=0)
label_all = np.concatenate(label_all, axis=0)

np.save(rf"./featureExtra/{MODEL}/data_{MODEL}_{DATA}-IMC2019.npy", data_all)
np.save(rf"./featureExtra/{MODEL}/label_{MODEL}_{DATA}-IMC2019.npy", label_all)

