import numpy
from PIL import Image
import binascii
import numpy as np
import os
import pandas as pd

PNG_SIZE = 27

file_path = r"E:\UNSW2018_device.xlsx"
df = pd.read_excel(file_path)

# 先去掉空值，并将 MAC Address 转为小写
df = df[['Device', 'MAC']].dropna()
mac_dict = {mac.lower(): name for mac, name in zip(df['MAC'], df['Device'])}



def hex_str_to_dec_array(hex_str):
    dec_array = [int(part, 16) for part in hex_str.split(':')]
    return dec_array

def replace_subarray_with_zeros(arr1, arr2):
    arr2_len = len(arr2)
    i = 0
    while i <= len(arr1) - arr2_len:
        if np.array_equal(arr1[i:i + arr2_len], arr2):
            arr1[i:i + arr2_len] = np.zeros(arr2_len)
            i += arr2_len
        else:
            i += 1
    return arr1

def getMatrixfrom_pcap(filename, width):
    dev_name = filename.split("\\")[1]
    dev_mac = next(key for key, value in mac_dict.items() if value == dev_name)
    dev_mac = hex_str_to_dec_array(dev_mac)


    with open(filename, 'rb') as f:
        content = f.read()
    hexst = binascii.hexlify(content)
    fh = numpy.array([int(hexst[i:i+2], 16) for i in range(0, len(hexst), 2)])
    fh = replace_subarray_with_zeros(fh, dev_mac)
    rn = len(fh)//width
    fh = numpy.reshape(fh[:rn*width], (-1, width))
    fh = numpy.uint8(fh)
    return fh

source_path = "trim_pcap_UNSW2018"
target_path = "img_UNSW2018"



for category_name in os.listdir(source_path):
    category_dir = os.path.join(target_path, category_name)
    os.makedirs(category_dir, exist_ok=True)

    for filename in os.listdir(os.path.join(source_path, category_name)):
        source_file = os.path.join(source_path, category_name, filename)
        target_image = Image.fromarray(getMatrixfrom_pcap(source_file, PNG_SIZE))
        target_filename = os.path.splitext(filename)[0] + '.png'
        target_file_path = os.path.join(category_dir, target_filename)
        target_image.save(target_file_path)
    print(category_name)


