#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZipVoice-Distill (104MB INT8 / 456MB FP32) + Vocos 24kHz 多线程分片高速下载器
彻底绕开 GitHub Release 单线程限速（实测从 160 KB/s 提升至 2 MB/s+）
用法：
  python download_zipvoice.py int8   # 推荐低配纯 CPU / 4核4G 云服务器（104MB + 51.6MB）
  python download_zipvoice.py fp32   # 空间充裕的本机 CPU（比 INT8 快 ~13%，456MB + 51.6MB）
"""
import argparse
import concurrent.futures
import os
import tarfile
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")

ARCHIVES = {
    "int8": (
        "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2",
    ),
    "fp32": (
        "sherpa-onnx-zipvoice-distill-fp32-zh-en-emilia.tar.bz2",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-fp32-zh-en-emilia.tar.bz2",
    ),
}
VOCODER = (
    "vocos_24khz.onnx",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx",
)


def resolve(url: str):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.geturl(), int(r.headers.get("Content-Length", "0"))
        except Exception:
            if attempt == 7:
                raise
            time.sleep(2 * (attempt + 1))


def download_parallel(url: str, dst: str, workers: int = 16):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    final_url, total = resolve(url)
    if os.path.exists(dst) and total > 0 and os.path.getsize(dst) == total:
        print(f"  [跳过] {os.path.basename(dst)} ({total/1024/1024:.1f} MB)", flush=True)
        return
    print(f"=== 多线程下载 {os.path.basename(dst)} ({total/1024/1024:.1f} MB, {workers} 线程) ===", flush=True)
    t0 = time.time()
    chunk = 4 * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total - 1)) for i in range(0, total, chunk)]
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.truncate(total)

    def fetch(rng):
        s, e = rng
        for attempt in range(10):
            try:
                req = urllib.request.Request(
                    final_url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={s}-{e}"}
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != (e - s + 1):
                    raise IOError("short read")
                return s, data
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(min(8, 1.5 * (attempt + 1)))

    done = 0
    with open(tmp, "r+b") as f, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for s, data in ex.map(fetch, ranges):
            f.seek(s)
            f.write(data)
            done += len(data)
            if done == total or done // (24 * 1024 * 1024) != (done - len(data)) // (24 * 1024 * 1024):
                spd = done / 1024 / 1024 / max(0.1, time.time() - t0)
                print(f"    {os.path.basename(dst)}: {done/1024/1024:.1f}/{total/1024/1024:.1f} MB ({spd:.2f} MB/s)", flush=True)
    os.replace(tmp, dst)
    print(f"  [完成] {os.path.basename(dst)} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="ZipVoice-Distill 多线程模型下载器")
    ap.add_argument("precision", choices=["int8", "fp32"], default="int8", nargs="?")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    arch_name, arch_url = ARCHIVES[args.precision]
    arch_path = os.path.join(MODELS_DIR, arch_name)
    download_parallel(arch_url, arch_path, workers=args.workers)

    extract_dir = os.path.join(MODELS_DIR, arch_name.replace(".tar.bz2", ""))
    if not os.path.isdir(extract_dir):
        print(f"=== 正在解压 {arch_name} ===", flush=True)
        with tarfile.open(arch_path, "r:bz2") as tf:
            tf.extractall(MODELS_DIR)

    voc_name, voc_url = VOCODER
    download_parallel(voc_url, os.path.join(MODELS_DIR, voc_name), workers=args.workers)
    print(f"\n全部模型已就绪：{MODELS_DIR}")


if __name__ == "__main__":
    main()
