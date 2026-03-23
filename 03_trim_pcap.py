from pathlib import Path
import os

TRIM_FILE_LEN = 27*27
for d in Path(r"E:\flow_layer\dataProcess_UNSW2019\mask_pcap_UNSW2019").iterdir():
    for f in d.glob("*"):
        with open(f, "rb") as file:
            content = file.read()
        if len(content) > TRIM_FILE_LEN:
            content = content[:TRIM_FILE_LEN]
        elif len(content) < TRIM_FILE_LEN:
            content += bytes([0] * (TRIM_FILE_LEN - len(content)))

        output_dir = os.path.join("trim_pcap_UNSW2019", d.name)
        os.makedirs(output_dir, exist_ok=True)

        with open("trim_pcap_UNSW2019/" + d.name + "/" + f.name, 'wb') as file:
            file.write(content)
    print(d.name)



