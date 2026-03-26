from scapy.layers.inet import IP
from scapy.all import rdpcap, PcapWriter
from scapy.layers.l2 import Ether
from pathlib import Path
import os

FLOW_COUNT_MAX = 5000
input_file = r"E:\flow_layer\dataProcess_UNSW2019\flow_pcap_files_UNSW2019"
output_file = "mask_pcap_UNSW2019"

def mask_ip(packet):
    # 判断传入的 packet 是否包含 IP 头部
    if IP in packet:
        # 将该 IP 数据包中的源 IP 地址设置为 "0.0.0.0"
        packet[IP].src = "0.0.0.0"
        # 将该 IP 数据包中的目标 IP 地址设置为 "0.0.0.0"
        packet[IP].dst = "0.0.0.0"
    return packet

def remove_ether_header(packet):
    # 判断数据包中是否包含以太网协议头
    if Ether in packet:
        # 去除以太网协议头部，返回协议头部之后的数据包
        return packet[Ether].payload
    return packet

# 掩盖MAC地址与IP地址
for d in Path(input_file).iterdir():
    for flow_count, f in enumerate(d.glob("*")):
        if flow_count + 1 > FLOW_COUNT_MAX:
            break
        flow = []
        for pck in rdpcap(str(f)):

            pck = remove_ether_header(pck)
            pck = mask_ip(pck)
            flow.append(pck)
        output = str(f).replace(input_file, output_file)
        output_dir = os.path.dirname(output)
        os.makedirs(output_dir, exist_ok=True)

        with PcapWriter(output, append=os.path.exists(output)) as writer:
            for p in flow:
                writer.write(p)


    print(d.name)



# with PcapWriter(output, append=os.path.exists(output), linktype=101) as writer:
#     for p in flow:
#         writer.write(bytes(p))


