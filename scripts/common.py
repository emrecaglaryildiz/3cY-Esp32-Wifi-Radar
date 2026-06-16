"""
ESP32 CSI ortak parser.
Logdan gözlemlenen format:
CSI_DATA,<id>,<mac>,<rssi>,<rate>,<sig_mode>,<mcs>,<cwb>,<smoothing>,
<not_sounding>,<aggregation>,<stbc>,<fec_coding>,<sgi>,<noise_floor>,
<ampdu_cnt>,<channel>,<secondary_channel>,<local_timestamp>,<ant>,
<sig_len>,<rx_format>,<len>,<first_word>,"[d1,d2,...,dN]"
"""
import re
import numpy as np
import serial

CSI_TAG = "CSI_DATA"
# data dizisindeki "[...]" içindeki int8 virgülle ayrılmış sayıları yakala
CSI_DATA_RE = re.compile(r'"\[([-\d,]+)\]"')

def parse_csi_line(line: str):
    """Bir 'CSI_DATA,...' satırını parse edip numpy array döndürür.
    Hatalıysa None."""
    line = line.strip()
    if not line.startswith(CSI_TAG):
        return None
    try:
        m = CSI_DATA_RE.search(line)
        if not m:
            return None
        csi_values = np.array(
            [int(x) for x in m.group(1).split(",") if x.strip() != ""],
            dtype=np.float32,
        )
        if csi_values.size == 0:
            return None
        return csi_values
    except Exception:
        return None

def open_serial(port: str, baud: int = 921600, timeout: float = 1.0):
    ser = serial.Serial(port, baudrate=baud, timeout=timeout)
    ser.reset_input_buffer()
    return ser