from pathlib import Path
from PIL import Image
import numpy as np


data_all = []
label_all = []
for idx, d in enumerate(Path(r"E:\flow_layer\dataProcess_UNSW2019\val_img_UNSW2019").iterdir()):
    for img in d.iterdir():
        img = str(img)
        img = Image.open(img)
        img = np.array(img).flatten()
        img = img.reshape(1, img.shape[0])
        label = np.array([idx])
        data_all.append(img)
        label_all.append(label)

data_all = np.concatenate(data_all, axis=0)
label_all = np.concatenate(label_all, axis=0)

np.save(r"E:\flow_layer\flattenData\data_UNSW2019.npy", data_all)
np.save(r"E:\flow_layer\flattenData\label_UNSW2019.npy", label_all)





























