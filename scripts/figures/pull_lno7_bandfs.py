"""把服务器上 La3Ni2O7 AFM 的 bandfs 结果拉回本地(供出图)。

**本机私有 helper**: 它 ``from ssh_login import connect`` —— ``ssh_login.py``
(含服务器地址/口令/私钥路径) 不在本仓库里。默认从 ``~/.claude`` 导入，
可用环境变量 ``UNFOLDFS_SSH_HELPER`` 指向含 ``ssh_login.py`` 的目录。
换机器/公开仓库使用时请自备该文件；本脚本只是留档，不参与安装与测试。

用法:
    python scripts/figures/pull_lno7_bandfs.py [--remote DIR] [--local DIR] [--dir DIR]

拉两组文件:
  * bandfs 目录（``--remote``，默认 /data/claude/lno7_afm/i4pri/bandfs）:
    ENERGY/MOMENTUM/WEIGHT.grd、ENERGY_UP/DW.grd、WEIGHT_UP/DW.grd、
    KLABELS、unfolded_band.dat、unfolded_band.png；
  * 算例目录（``--dir``，默认 = ``--remote`` 的上一级）:
    EIGENVAL、POSCAR、TRANSMAT.in，以及若存在的 KPATH.in。

路径默认值可用环境变量覆盖: ``LNO7_REMOTE`` / ``LNO7_LOCAL`` / ``LNO7_DIR``。
``--local`` 默认 ``~/unfoldfs_lno7/bandfs``（``os.path.expanduser``）。
跳过的文件打印原因；拉回来的文件若为 0 字节会给出提示。
"""
from __future__ import annotations

import argparse
import os
import posixpath
import sys

BANDFS_FILES = [
    "ENERGY.grd", "MOMENTUM.grd", "WEIGHT.grd",
    "ENERGY_UP.grd", "ENERGY_DW.grd", "WEIGHT_UP.grd", "WEIGHT_DW.grd",
    "KLABELS", "unfolded_band.dat", "unfolded_band.png",
]
CALC_FILES = ["EIGENVAL", "POSCAR", "TRANSMAT.in"]
CALC_OPTIONAL = ["KPATH.in"]


def _get_one(sftp, remote: str, local_dir: str, name: str,
             optional: bool = False) -> bool:
    """拉一个文件；失败打印原因，成功但 0 字节给提示。"""
    dest = os.path.join(local_dir, name)
    try:
        sftp.get(remote, dest)
    except OSError as exc:
        label = "optional skip" if optional else "skip"
        print("%s %s: %s" % (label, name, exc), flush=True)
        return False
    size = os.path.getsize(dest)
    if size == 0:
        print("warn %s: 0 bytes (remote file is empty?)" % name, flush=True)
    else:
        print("got  %-20s %10d bytes" % (name, size), flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", default=os.environ.get(
        "LNO7_REMOTE", "/data/claude/lno7_afm/i4pri/bandfs"),
        help="服务器上的 bandfs 输出目录")
    ap.add_argument("--local", default=os.environ.get(
        "LNO7_LOCAL", os.path.expanduser("~/unfoldfs_lno7/bandfs")),
        help="本地输出目录")
    ap.add_argument("--dir", default=os.environ.get("LNO7_DIR"),
                    help="服务器上的算例目录(含 EIGENVAL/POSCAR/TRANSMAT.in; "
                         "默认取 --remote 的上一级)")
    args = ap.parse_args()
    remote_bandfs = args.remote.rstrip("/")
    calc_dir = args.dir or posixpath.dirname(remote_bandfs)

    helper_dir = os.environ.get("UNFOLDFS_SSH_HELPER",
                                os.path.expanduser("~/.claude"))
    helper_file = os.path.join(helper_dir, "ssh_login.py")
    if not os.path.isfile(helper_file):
        print("错误: 找不到 %s —— 本脚本是本机私有 helper, 需要该目录下的 "
              "ssh_login.py(可用环境变量 UNFOLDFS_SSH_HELPER 覆盖)"
              % helper_file, file=sys.stderr)
        return 2
    if helper_dir not in sys.path:
        sys.path.insert(0, helper_dir)
    from ssh_login import connect

    os.makedirs(args.local, exist_ok=True)
    ssh = connect()
    try:
        sftp = ssh.open_sftp()
        try:
            for fn in BANDFS_FILES:
                _get_one(sftp, "%s/%s" % (remote_bandfs, fn), args.local, fn)
            for fn in CALC_FILES:
                _get_one(sftp, "%s/%s" % (calc_dir, fn), args.local, fn)
            for fn in CALC_OPTIONAL:
                _get_one(sftp, "%s/%s" % (calc_dir, fn), args.local, fn,
                         optional=True)
        finally:
            sftp.close()
    finally:
        ssh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
