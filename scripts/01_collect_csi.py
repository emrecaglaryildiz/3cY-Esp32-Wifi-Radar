"""
Etiketli CSI veri toplama.
Kullanım:
  python scripts/01_collect_csi.py --port COM3 --label empty --duration 30
  python scripts/01_collect_csi.py --port COM3 --label one_person --duration 30
  python scripts/01_collect_csi.py --port COM3 --label two_persons --duration 30
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, time
from pathlib import Path
import numpy as np
from scripts.common import parse_csi_line, open_serial

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--label", required=True,
                    choices=["empty", "one_person", "two_persons"])
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    ser = open_serial(args.port, args.baud)
    print(f"\n=== '{args.label}' etiketiyle {args.duration}s kayıt ===")
    print("5 saniye sonra başla (ortamı hazırla, odadan çık/gir)...")
    time.sleep(5)
    print("[+] KAYIT BAŞLADI\n")

    csi_chunks = []
    t_end = time.time() + args.duration
    n_packets = 0
    while time.time() < t_end:
        raw = ser.readline().decode("utf-8", errors="ignore")
        if not raw or "CSI_DATA" not in raw:
            continue
        csi = parse_csi_line(raw)
        if csi is None:
            continue
        csi_chunks.append(csi)
        n_packets += 1
        if n_packets % 100 == 0:
            print(f"  ...{n_packets} paket, sample={csi.size}")
    ser.close()

    if not csi_chunks:
        print("[!] Hiç paket alınamadı.")
        return
    min_len = min(len(c) for c in csi_chunks)
    csi_arr = np.stack([c[:min_len] for c in csi_chunks]).astype(np.float32)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"run_{ts}.npz"
    np.savez_compressed(out_file, csi=csi_arr, label=args.label)
    print(f"\n[+] Kayıt bitti: {out_file}")
    print(f"    shape={csi_arr.shape}  (paket × alt_taşıyıcı)")

if __name__ == "__main__":
    main()