import os
from scapy.all import rdpcap, PcapWriter, TCP, UDP, IP
import pandas as pd


file_path = r"E:\UNSW2019_device.xlsx"
df = pd.read_excel(file_path)

# 提取两列并生成字典
# 先去掉空值，并将 MAC地址 转为小写
df = df[['Device', 'MAC']].dropna()
mac_dict = {mac.lower(): name for mac, name in zip(df['MAC'], df['Device'])}

mac_set = set(mac_dict.keys())

def get_pcap_files(directory):
    pcap_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.pcap'):
                relative_path = os.path.relpath(os.path.join(root, file), directory)
                pcap_files.append(os.path.join(directory, relative_path))
    return pcap_files



def get_flow_key(packet):
    if TCP in packet:
        proto = "TCP"
        sport = packet[TCP].sport
        dport = packet[TCP].dport
    elif UDP in packet:
        proto = "UDP"
        sport = packet[UDP].sport
        dport = packet[UDP].dport
    else:
        return None, None

    ip_src = packet[IP].src
    ip_dst = packet[IP].dst
    mac_src = packet.src

    return f"{proto}-{ip_src}_{sport}-{ip_dst}_{dport}", mac_src



def process_pcap_file(pcap_file):
    flow_packets = {}
    packets = rdpcap(pcap_file)

    for packet in packets:
        if IP in packet:
            flow_key, mac = get_flow_key(packet)
            if flow_key:
                if mac in mac_set:
                    label = mac_dict[mac]
                    if flow_key not in flow_packets:
                        flow_packets[flow_key] = (label, [])
                    flow_packets[flow_key][1].append(packet)

    for flow_key, (label, packets) in flow_packets.items():
        output_dir = "new_flow_pcap_files_UNSW2019\\" + label
        os.makedirs(output_dir, exist_ok=True)
        flow_file = os.path.join(output_dir, f"{flow_key}.pcap")
        with PcapWriter(flow_file, append=os.path.exists(flow_file)) as writer:
            for packet in packets:
                writer.write(packet)



def process_pcap_files(input_files):
    input_files_len = len(input_files)
    for idx, pcap_file in enumerate(input_files):
        process_pcap_file(pcap_file)
        print(input_files_len - idx)



if __name__ == "__main__":

    input = get_pcap_files(r"E:\flow_layer\dataProcess_UNSW2019\UNSW2019")
    process_pcap_files(input)


