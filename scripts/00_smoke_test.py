"""
ESP32'den CSI akıyor mu? Hızlı doğrulama.
Kullanım: python scripts/00_smoke_test.py --port COM3
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common import parse_csi_line, open_serial
import argparse, time
from scripts.common import parse_csi_line, open_serial

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=int, default=10)
    args = ap.parse_args()

    ser = open_serial(args.port, args.baud)
    print(f"[+] {args.port} dinleniyor ({args.seconds}s)...")
    t_end = time.time() + args.seconds
    n_ok = 0
    n_bad = 0
    sample_shown = False
    while time.time() < t_end:
        raw = ser.readline().decode("utf-8", errors="ignore")
        if not raw or "CSI_DATA" not in raw:
            continue
        csi = parse_csi_line(raw)
        if csi is not None:
            n_ok += 1
            if not sample_shown:
                print(f"[OK] sample sayısı={csi.size}, ilk 8 değer={csi[:8]}")
                sample_shown = True
        else:
            n_bad += 1
    ser.close()
    print(f"\n[+] Bitti. Geçerli: {n_ok}, hatalı: {n_bad}")
    if n_ok == 0:
        print("[!] Hiç CSI alınamadı. Monitor'ü kapattığından emin ol.")

if __name__ == "__main__":
    main()