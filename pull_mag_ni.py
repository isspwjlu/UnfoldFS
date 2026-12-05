"""从服务器拉回磁性算例的数据(后台跑)。"""
import os
import sys
import time

sys.path.insert(0, r'C:\Users\42033\.claude')
from ssh_login import connect

REMOTE = "/data/wjlu/work/claude/mag_ni"
LOCAL = r"F:\tmp\mag_ni"
FILES = ["WAVECAR", "EIGENVAL", "DOSCAR", "OUTCAR", "POSCAR", "KPOINTS", "INCAR"]
SMALL = ["grid_map.npz", "PRIMCELL.vasp", "TRANSMAT.in"]


def main() -> None:
    os.makedirs(LOCAL, exist_ok=True)
    ssh = connect()
    sftp = ssh.open_sftp()
    for sub in ("prim", "sc"):
        d = os.path.join(LOCAL, sub)
        os.makedirs(d, exist_ok=True)
        for fn in FILES:
            try:
                sftp.get(f"{REMOTE}/{sub}/{fn}", os.path.join(d, fn))
                print(f"got {sub}/{fn}", flush=True)
            except Exception as exc:
                print(f"skip {sub}/{fn}: {exc}", flush=True)
        for fn in SMALL:
            try:
                sftp.get(f"{REMOTE}/sc/{fn}", os.path.join(d, fn))
                print(f"got sc/{fn}", flush=True)
            except Exception as exc:
                print(f"skip sc/{fn}: {exc}", flush=True)
    sftp.close()
    ssh.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
