#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯 CPU 3 秒零样本中文声音克隆 CLI（ZipVoice-Distill + 自动合并科技英文 IPA 补丁词典）
实测可在 4核4G 无显卡云服务器（峰值仅 611 MiB 内存）或普通无独显笔记本离线运行。
合规提醒：严禁未经本人授权仿冒他人声纹；官方 Emilia 中文权重属非商用许可。
"""
import argparse
import os
import sys
import time
import soundfile as sf
import sherpa_onnx

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")


def prepare_lexicon(mdir: str, use_en_patch: bool) -> str:
    base_lex = os.path.join(mdir, "lexicon.txt")
    patch_file = os.path.join(BASE, "lexicon-zipvoice-en.txt")
    if not use_en_patch or not os.path.exists(patch_file):
        return base_lex
    merged = os.path.join(mdir, "lexicon_with_en_patch.txt")
    base_txt = open(base_lex, encoding="utf-8").read().rstrip()
    en_lines = [
        ln.strip() for ln in open(patch_file, encoding="utf-8")
        if ln.strip() and not ln.strip().startswith("#")
    ]
    with open(merged, "w", encoding="utf-8") as f:
        f.write(base_txt + "\n")
        for ln in en_lines:
            w, ph = ln.split(" ", 1)
            f.write(f"{w} {ph}\n{w.upper()} {ph}\n{w.capitalize()} {ph}\n")
    return merged


def main():
    ap = argparse.ArgumentParser(description="纯 CPU 3 秒零样本中文声音克隆 CLI")
    ap.add_argument("--precision", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--models-dir", default=MODELS_DIR)
    ap.add_argument("--ref", required=True, help="3~4 秒干净参考音频路径 (WAV/FLAC)")
    ap.add_argument("--ref-text", required=True, help="与参考音频逐字一致的参考文本")
    ap.add_argument("--text", help="要合成的目标文本")
    ap.add_argument("--file", help="从 UTF-8 文件读取目标文本")
    ap.add_argument("--steps", type=int, default=4, help="采样步数（蒸馏版强烈建议保持默认 4）")
    ap.add_argument("--speed", type=float, default=1.0, help="语速倍率")
    ap.add_argument("--threads", type=int, default=4, help="CPU 线程数")
    ap.add_argument("--no-en-patch", action="store_true", help="禁用科技英文 IPA 补丁词典")
    ap.add_argument("-o", "--out", default="cloned.wav", help="输出 WAV 路径")
    args = ap.parse_args()

    text = open(args.file, encoding="utf-8").read().strip() if args.file else (args.text or "").strip()
    if not text:
        sys.exit("请通过 --text 或 --file 提供待克隆合成的文本。")

    folder = f"sherpa-onnx-zipvoice-distill-{args.precision}-zh-en-emilia"
    mdir = os.path.join(args.models_dir, folder)
    voc = os.path.join(args.models_dir, "vocos_24khz.onnx")
    if not os.path.isdir(mdir) or not os.path.exists(voc):
        sys.exit(f"未找到模型或声码器，请先运行: python download_zipvoice.py {args.precision}")

    enc = os.path.join(mdir, "encoder.int8.onnx" if args.precision == "int8" else "encoder.onnx")
    dec = os.path.join(mdir, "decoder.int8.onnx" if args.precision == "int8" else "decoder.onnx")
    lex = prepare_lexicon(mdir, not args.no_en_patch)

    samples, sr = sf.read(args.ref, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    ref_dur = len(samples) / float(sr)
    if ref_dur > 5.5:
        print(f"[提示] 当前参考音频长 {ref_dur:.1f}s，超过 5s 会显著拖慢纯 CPU 速度，建议裁剪至 3~4s。")

    t0 = time.perf_counter()
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            zipvoice=sherpa_onnx.OfflineTtsZipvoiceModelConfig(
                tokens=os.path.join(mdir, "tokens.txt"),
                encoder=enc,
                decoder=dec,
                vocoder=voc,
                lexicon=lex,
            ),
            provider="cpu",
            num_threads=args.threads,
        ),
        max_num_sentences=1,
    )
    assert cfg.validate(), "ZipVoice 配置校验失败"
    tts = sherpa_onnx.OfflineTts(cfg)
    load_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    audio = tts.generate(
        text,
        prompt_text=args.ref_text,
        prompt_samples=samples.tolist(),
        sample_rate=sr,
        speed=args.speed,
        num_steps=args.steps,
    )
    gen_s = time.perf_counter() - t1
    dur = len(audio.samples) / float(audio.sample_rate)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sf.write(args.out, audio.samples, audio.sample_rate, subtype="PCM_16")
    print(
        f"[OK] precision={args.precision} steps={args.steps} sr={audio.sample_rate}Hz "
        f"audio={dur:.2f}s load={load_s:.2f}s gen={gen_s:.2f}s ({dur/gen_s:.2f}x RT) -> {args.out}"
    )


if __name__ == "__main__":
    main()
