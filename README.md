# cpu-zh-clone-bench｜不用显卡 3 秒克隆中文人声（腾讯云 4核4G + Apple M4 实测）

> 公众号「**开源AI玩家**」2026-12-29 实测《不用显卡3秒克隆中文人声：腾讯云4核4G实测104MB模型，只吃611M内存却扒出2颗雷》官方配套开源仓库。
>
> 附 **GitHub 多线程高速下载器**、**纯 CPU 3 秒零样本中文克隆 CLI** 与 **70+ 词科技英文 IPA 补丁词典（`lexicon-zipvoice-en.txt`）**，在 `sherpa-onnx >= 2.0.0` 移除 GPLv3 `espeak-ng` 后依然流畅读出 `API / Cloudflare / Python / MCP`。

---

## 一、跨架构纯 CPU 真机实测成绩单（`sherpa-onnx 2.0.4` · 24 kHz）

| 测试主机与精度 | 含声码器部署体积 | 峰值内存 (RSS) | 4 线程 10s 男声 | 4 线程多音字 | 单线程参考 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **腾讯云 4核4G（AMD EPYC）· INT8** | 177.5 MB | **611.3 MiB** | 12.43 s (**0.87×**) | 6.73 s (**1.21×**) | 27.94 s (0.37× / 475 MiB) |
| **腾讯云 4核4G（AMD EPYC）· FP32** | 525.5 MB | 804.1 MiB | 11.01 s (**0.99×**) | — | — |
| **Apple M4（ARM64 无独显）· INT8** | 177.5 MB | 659.2 MiB | 2.98 s (**3.54×**) | 1.76 s (**4.41×**) | 4.24 s (2.66× / 596 MiB) |
| **Apple M4（ARM64 无独显）· FP32** | 525.5 MB | 985.8 MiB | 2.54 s (**3.99×**) | 1.55 s (**5.00×**) | 4.05 s (2.64× / 869 MiB) |

### 实测黄金参数与避坑
1. **参考录音严控 3～4 秒干净整句**：塞入 8.26 秒长参考音会让腾讯云耗时从 12.43 s 飙升至 22.01 s（慢 **1.77 倍**，Apple M4 上慢 **2.00 倍**），且并无更高相似度。
2. **蒸馏版保持默认 `--steps 4`**：硬调到 8 步耗时慢 1.82 倍且反向出现滑音错字。
3. **自动合并 `lexicon-zipvoice-en.txt`**：无需 GPLv3 `espeak-ng`，解决 2.0 引擎下中英混读全吞英文的问题。

---

## 二、3 行命令纯 CPU 跑通

```bash
# 1. 安装轻量推理依赖（无需 PyTorch / CUDA）
pip install -r requirements.txt

# 2. 多线程拉取 104MB INT8 模型与 51.6MB Vocos 24kHz 声码器
python download_zipvoice.py int8

# 3. 3 秒参考录音零样本克隆（自动挂载科技英文补丁词典）
python clone_cli.py --ref ref_3s.wav \
  --ref-text "大家好，欢迎来到开源实测频道。" \
  --text "下周一我们把后端 API 迁到 Cloudflare，用 Python 写个脚本接入 MCP。" \
  -o cloned.wav
```

---

## 三、重要合规与商用协议红黑榜（2026-12 核查）

- **ZipVoice-Distill（`k2-fsa/ZipVoice`）**：代码仓库为 Apache-2.0，但据维护者 `@zhu-han` 在 GitHub Issue `#190` 明确说明，官方基于 Emilia 数据集训练的中文权重属 **非商用许可**；仅供个人研究/学习使用，直接商用需使用自有合规语料重训。
- **F5-TTS v1 Base**：代码 MIT，HuggingFace 权重明牌 **CC-BY-NC-4.0（禁止商用）**。
- **真正代码+权重双 Apache-2.0 可商用克隆方案**：`Qwen/Qwen3-TTS-12Hz-0.6B-Base`（2.4 GB）、`FunAudioLLM/CosyVoice2-0.5B`（需 8GB+ 内存或独显）。
- **底线声明**：严禁未经本人授权仿冒他人声音。
