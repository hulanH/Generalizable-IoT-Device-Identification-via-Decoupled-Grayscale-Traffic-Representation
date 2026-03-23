import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
# from SENet256_model import senet34
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.metrics import recall_score
from utils import plot_accuracy, plot_f1_score
import os
from SENet128 import senet34_128
from SENet512 import senet34_512

DATA = "IMC2019"
NUM_CLASSES = 55
MODEL = "SENet512"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("using {} device.".format(device))

transform = transforms.Compose([ transforms.Grayscale(num_output_channels = 1),
                                     transforms.ToTensor(),
                                     transforms.Normalize((0.5), (0.5))])

train_dataset = datasets.ImageFolder(rf"E:\flow_layer\dataProcess_{DATA}\train_img_{DATA}", transform=transform)
train_num = len(train_dataset)

batch_size = 32
train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=0)

validate_dataset = datasets.ImageFolder(rf"E:\flow_layer\dataProcess_{DATA}\val_img_{DATA}", transform=transform)
val_num = len(validate_dataset)
validate_loader = torch.utils.data.DataLoader(validate_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=0)

print("using {} images for training, {} images for validation.".format(train_num, val_num))

#==============================记得改num_classes
# net = senet34(num_classes=27)#SENet256
#net = senet34_128(num_classes=NUM_CLASSES)#SENet128
net = senet34_512(num_classes=NUM_CLASSES)

net.to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.001)

epochs = 50
save_path = f'./{MODEL}/{MODEL}_parameters_{DATA}.pth'
best_f1 = 0.0
train_accurate_list = []
val_accurate_list = []
f1_list = []
recall_list = []

for epoch in range(epochs):
    # train
    net.train()
    running_loss = 0.0
    train_acc = 0.0
    for step, data in enumerate(train_loader, start=0):
        images, labels = data
        optimizer.zero_grad()
        outputs = net(images.to(device))
        predict_y = torch.max(outputs, dim=1)[1]
        train_acc += torch.eq(predict_y, labels.to(device)).sum().item()
        loss = loss_function(outputs,labels.to(device))
        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
        # print train process
        rate = (step + 1) / len(train_loader)
        a = "*" * int(rate * 50)
        b = "." * int((1 - rate) * 50)
        print("\rtrain loss:{:^3.0f}%[{}->{}]{:.3f}".format(int(rate * 100), a, b, loss), end="")
    print()
    train_accurate = train_acc / train_num
    train_accurate_list.append(train_accurate)
    # validate
    net.eval()
    acc = 0.0  # accumulate accurate number / epoch
    val = torch.tensor([])
    pre = torch.tensor([])
    with torch.no_grad():
        for val_data in validate_loader:
            val_images, val_labels = val_data
            outputs = net(val_images.to(device))
            predict_y = torch.max(outputs, dim=1)[1]
            pre = torch.cat([pre.to(device), predict_y.to(device)])
            val = torch.cat([val.to(device), val_labels.to(device)])
            acc += torch.eq(predict_y, val_labels.to(device)).sum().item()
    val_accurate = acc / val_num
    val_accurate_list.append(val_accurate)
    f1 = f1_score(val.cpu(), pre.cpu(), average='macro')
    recall = recall_score(val.cpu(), pre.cpu(), average='macro')

    f1_list.append(f1)
    recall_list.append(recall)
    if f1 > best_f1:
        best_f1 = f1
        best_pre = pre
        best_val = val
        torch.save(net.state_dict(), save_path)

        save_dir = f'./{MODEL}/pre_val_label_{DATA}'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        torch.save(best_pre, f'./{MODEL}/pre_val_label_{DATA}/best_pre_{MODEL}_{DATA}.pt')
        torch.save(best_val, f'./{MODEL}/pre_val_label_{DATA}/best_val_{MODEL}_{DATA}.pt')
    print('[epoch %d] train_loss: %.3f train_accuracy: %.3f val_accuracy: %.3f  recall: %.3f  f1: %.3f' %
              (epoch + 1, running_loss / step, train_accurate, val_accurate, recall, f1))
    with open(f"./{MODEL}/{MODEL}_result_npy_{DATA}.txt", 'a') as file:
        file.write("[epoch " + str(epoch + 1) + "]" + "  " + "train_accuracy:" + str(train_accurate) + "  " + "val_accuracy:" + str(val_accurate) + "  " + "recall:" + str(recall) + "  " + "f1:" + str(f1) + '\n')
print('Finished Training')
# 迭代次数列表作为横坐标
iterations = range(1, len(train_accurate_list) + 1)
plot_accuracy(iterations, train_accurate_list, val_accurate_list, save_path=f'./{MODEL}/{MODEL}_accuracy_plot_npy_{DATA}.png')
plot_f1_score(iterations, f1_list, save_path=f'./{MODEL}/{MODEL}_f1_score_plot_npy_{DATA}.png')





