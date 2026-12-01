<div align="center">

# roton — Apple Silicon 上的 Rust + Metal 推理引擎

**从 GGUF 权重到本地回答，沿着 Rust 与 Metal 看懂推理。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE-MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon-black.svg)](#硬件自动分流)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](Cargo.toml)

[开始试用](#快速开始) · [实测与边界](#实测性能) · [反馈首次体验](https://github.com/chainhelen/roton/issues/new?template=first-run.yml)

</div>

`roton` 是面向 **Rust、GGUF 与 Apple GPU 内核开发者**的实验性推理引擎。它将模型权重内存映射到 Metal 缓冲区，提供 macOS arm64 单文件程序；没有外部 Rust crate 依赖，运行不需要安装 Rust、Python 或 Xcode。

- **跟踪完整路径**：从 [GGUF 加载](crates/roton-core/src)，到[模型执行](crates/roton-metal/src/gguf_runner.rs)，再到 [GPU 算子](crates/roton-metal/shaders)。
- **在自己的 Mac 上做实验**：比较 Metal 3 与可用的 Metal 4 / MPP 路径，再运行真实模型，观察量化权重 Decode 和分块 Prefill。
- **使用现有命令**：`run`、交互式 `chat` 和本地文本 HTTP/SSE `serve`。v0.6.0 增加了 GEMV 优化，以及聊天和服务中的内存 KV 前缀复用。

<a href="docs/FIRST_RUN.md#one-command-demo"><img src="docs/assets/first-answer.svg" alt="v0.6.0 在 M5 Pro 上运行 Qwen3-0.6B 的真实输出：空 thinking 块后，用一句话解释 GPU 的作用。" width="840"></a>

## 快速开始

### 一条命令，得到本地模型回答

在 **Apple Silicon Mac** 的终端中复制运行：

```sh
curl -fsSL https://raw.githubusercontent.com/chainhelen/roton/main/try.sh | sh
```

[演示脚本](try.sh)会下载 **v0.6.0 程序及 Qwen3-0.6B Q4_K_M 模型（约 397 MB）**，按固定 SHA256 校验，然后让模型用一句话解释 GPU。无需安装 Rust、Python、Xcode 或配置 PATH。运行结束后会打印可直接复制的聊天命令。

文件缓存在 `~/Library/Caches/roton/demo/v0.6.0`，再次运行会复用校验通过的文件。`last-run.txt` 在本地记录设备、命令、输出和错误，**不会自动上传**。运行脚本时可用 `ROTON_DEMO_DIR` 指定其他缓存目录；删除该目录即可移除演示。

**只想先测 GPU？** 下面只下载约 360 KB 的发布压缩包，运行内置算子测试：

```sh
curl -fsSL https://raw.githubusercontent.com/chainhelen/roton/main/try.sh | sh -s -- --gpu-only
```

[已记录的输出与验证](docs/FIRST_RUN.md#one-command-demo) · [反馈结果或阻碍](https://github.com/chainhelen/roton/issues/new?template=first-run.yml)

<details>
<summary>长期安装，或自己执行下载与推理命令</summary>

### 1. 先测 GPU，不用下载模型

在 **Apple Silicon Mac** 上安装发布程序，运行内置算子测试：

```sh
curl -fsSL https://raw.githubusercontent.com/chainhelen/roton/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
roton info
roton bench 2048 2048 2048
```

安装脚本校验发布包 SHA256。`info` 显示芯片和后端，`bench` 显示 GEMM 耗时、TFLOPS 和量化 GEMV 带宽；只有相应管线可用时才显示 MPP 结果。这些是算子指标，不是聊天生成速度，也不是其他引擎的对照成绩。

[v0.6.0 已跑通的命令输出与测试条件](docs/FIRST_RUN.md)。构建目标为 macOS 13+；CI 覆盖 macOS 15，本次真实模型验证使用 macOS 26，其他机器仍需要用户测试。

### 2. 得到第一条模型回答

下载 Qwen3-0.6B Q4_K_M（约 **397 MB**），执行一条短请求：

```sh
curl -fL --retry 2 -o Qwen3-0.6B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
roton run Qwen3-0.6B-Q4_K_M.gguf \
  "Reply with one sentence explaining what a GPU does. /no_think" \
  --chat --temp 0 --max-tokens 128 --max-ctx 512 --prefill-batch 64
```

这个小模型用于验证安装和文本生成。本次返回了一个空的 `<think>` 块，以及以 “A GPU is a powerful computing device…” 开头的完整句子。不同后端和版本可能改变输出与速度。[首次运行记录](docs/FIRST_RUN.md)包含模型哈希、完整回答和日志。

继续对话可运行 `roton chat Qwen3-0.6B-Q4_K_M.gguf --prefill-batch 64`，输入 `/clear` 清空上下文，`/exit` 退出。需要 HTTP 文本接口时，见[服务启动与 curl 示例](docs/HTTP_SERVER.md)。

</details>

**试过以后，欢迎[告诉我们你想做什么、实际发生了什么、是否还会再用](https://github.com/chainhelen/roton/issues/new?template=first-run.yml)。** 安装失败和不支持的机器同样值得反馈，不必先跑完整套性能测试。

如果它对你的 Rust/Metal 实验有用，欢迎 **Star 收藏，方便下次找到**。

<details>
<summary>手动安装、PATH 与源码构建</summary>

```sh
(
set -eu
mkdir -p /tmp/roton-install "$HOME/.local/bin"
cd /tmp/roton-install
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.6.0/roton-macos-arm64.tar.gz
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.6.0/SHA256SUMS
shasum -a 256 -c SHA256SUMS
tar -xzf roton-macos-arm64.tar.gz
install -m 755 roton "$HOME/.local/bin/roton"
)
export PATH="$HOME/.local/bin:$PATH"
roton info
```

将 PATH 那行加入 `~/.zshrc` 后，新终端也可使用。发布包尚未经过 Apple 公证；如 macOS 拦截，请在“隐私与安全性”中审核，不要关闭系统安全检查。

只有源码构建需要 Rust 和 Apple Command Line Tools：

```sh
git clone https://github.com/chainhelen/roton
cd roton
cargo build --release --locked
./target/release/roton info
```

</details>

## 实测性能

| 证据 | 版本 | 能说明什么 |
|---|---|---|
| [首次运行验证与原始输出](docs/FIRST_RUN.md) | v0.6.0 | 在一台 M5 Pro 上完成发布包安装、算子测试、Qwen3-0.6B 回答、聊天前缀复用及文本 HTTP/SSE 冒烟验证。 |
| [Qwen3-1.7B 重复 Prefill 测量](docs/QWEN3_BENCHMARKS.md) | v0.5.0 | 30 次测量，三个输入长度，MPP 相对 roton 自身 Metal 3 路径为 1.18–1.49×。 |
| [固定版本 llama.cpp 对照](docs/REFERENCE_BENCHMARKS.md) | v0.3.0 | 受测 SmolLM2 模型中，llama.cpp 的模型侧 Prefill 和 Decode 更快；不能用于判断 v0.6.0。 |

<img src="docs/assets/m5-benchmark.svg" alt="标明版本的 roton 实测：v0.6.0 算子冒烟与 v0.5.0 Qwen3 Prefill，均为自身路径比较" width="840">

图中区分了算子吞吐与模型 Prefill，并分别标注版本。**尚无已验证的 v0.6.0 相对 llama.cpp 或 MLX 的性能优势。** CLI Decode 速度按 Prefill 后的 forward 步数计算，不包含流式输出耗时。

<details>
<summary>历史模型测试表</summary>


### Qwen2.5 与 Qwen3 端到端冒烟实测（`v0.4.0`）

Apple M5 Pro（48 GiB，macOS 26），零拷贝 `mmap` → Metal，`--chat`（ChatML 特殊控制符）+ 贪心解码（`--temp 0`）：

| 模型（`Q4_K_M`） | Prompt | Prefill 路径 | Prefill 耗时 / 速度 | Decode 速度 | 说明 |
|---|---:|---|---:|---:|---|
| **Qwen2.5-0.5B-Instruct**（`qwen2`，24 层，Q/K/V 偏置） | 18 tok | 串行 GEMV | 288.82 ms（62.3 tok/s） | 194.8 steps/s | 三种路径 26-tok 输出完全一致 |
| **Qwen2.5-0.5B-Instruct**（`qwen2`） | 18 tok | Metal 3 batch 64 | 91.93 ms（195.8 tok/s） | 194.0 steps/s | Prefill 较串行快 3.14× |
| **Qwen2.5-0.5B-Instruct**（`qwen2`） | 18 tok | **Metal 4 MPP batch 64** | **69.78 ms（258.0 tok/s）** | **199.1 steps/s** | **较串行快 4.14×，较 Metal 3 快 1.32×** |
| **Qwen3-0.6B**（`qwen3`，28 层，`q_dim=2048`，QK-Norm） | 21 tok | **Metal 4 MPP batch 64** | **78.71 ms（266.8 tok/s）** | **101.1 steps/s** | 原生 `<think>` 推理输出通过 |


### Qwen3-1.7B 重复实测（历史 `v0.5.0` 发布程序）

Q4_K_M，原始文本提示，batch 64；每种配置预热一次，再取五次测量中位数：

| Prompt token 数 | Metal 3 | MPP | Metal 3 耗时 / MPP 耗时 |
|---:|---:|---:|---:|
| 5 | 252.11 ms | 214.43 ms | 1.18× |
| 117 | 464.44 ms | 323.77 ms | 1.43× |
| 453 | 1575.33 ms | 1059.28 ms | 1.49× |

共 30 次测量，同一提示下的 16-token 输出一致。这里只统计模型侧 Prefill，不含启动和模型加载，也不是与其他引擎的对比。[原始数据、复现命令与测试边界](docs/QWEN3_BENCHMARKS.md)。

### 真实模型 Prefill：顺序执行、Metal 3 与 MPP（历史 `v0.3.0` 数据）

同一份 SmolLM2-135M-Instruct **Q5_K_S**，Apple M5 Pro、48 GiB、macOS 26。每种配置先预热一次，再取 5 次测量的中位数，分块大小为 64。计时包含权重展开和最终 logits 计算，不含进程启动与模型加载。

| Prompt token 数 | 顺序 GEMV | Metal 3 batch 64 | MPP batch 64 | 顺序耗时 / MPP 耗时 |
|---:|---:|---:|---:|---:|
| 5 | 25.22 ms | 30.17 ms | 20.74 ms | 1.22× |
| 117 | 501.49 ms | 53.43 ms | 32.77 ms | 15.30× |
| 453 | 4433.88 ms | 204.37 ms | 132.25 ms | 33.53× |

这三组输入下，各路径生成的 16-token 续写一致；FP16 在其他输入上可能改变结果。最短输入中，Metal 3 分块比顺序执行更慢。此表仅比较 **roton 自身的三条路径**；固定版本 llama.cpp Metal 对照见下方独立报告，尚未进行 MLX 对照。

[原始数据、内存说明与复现命令](docs/BENCHMARKS.md)。

新增[固定版本 llama.cpp Metal 对照](docs/REFERENCE_BENCHMARKS.md)，在相同模型和提示词上同时测量 Decode 与整条命令耗时。**本轮所有配置中，llama.cpp 的模型侧 Prefill 和 Decode 都更快。** 五种配置在三个输入上的 32-token 输出文本一致，但这不代表一般性的整模型对齐。

</details>

## 当前支持范围与限制（`v0.6.0`）

- **已验证可端到端运行（`roton run`）**：
  - 稠密 `llama`、`qwen2`（Qwen2.5）和 `qwen3` GGUF 模型，覆盖 SmolLM2-135M 的四种量化，以及 Qwen2.5-0.5B、Qwen3-0.6B、Qwen3-1.7B 的 `Q4_K_M` 冒烟测试。短输出测试不等于一般性的模型精度验证。
  - 已支持的矩阵权重量化类型：`Q8_0`、`Q4_0`、`Q4_K`、`Q5_0`、`Q5_1`、`Q5_K`、`Q6_K`、`F16`、`F32`（RMSNorm 权重为 `F32`）。
  - 支持零拷贝 `mmap` → Metal `newBufferWithBytesNoCopy`、内置 GGUF BPE / SentencePiece 分词器及单 Command Buffer 逐 Token GPU 执行。
- **当前限制**：
  - **HTTP 服务仅支持文本子集**：工具定义、工具结果和图片不受支持，未支持字段可能被静默忽略；达到 token 上限时的停止原因尚未准确区分。不能据此宣称完整兼容编程 Agent。
  - `roton chat` 和 `roton serve` 已支持内存中的公共 token 前缀复用。服务串行处理请求，共用一份缓存，没有按用户划分的会话槽位，也不持久化到磁盘；终端聊天的 `/clear` 和服务重启会清空相应缓存。
  - **默认按 token 顺序 Prefill**；可选分块 FP16 路径会改变数值舍入，部分输入的生成结果可能不同。
  - **MoE（`Qwen3.6` / `LFM2.5`）、GLM-5.x** 原生运行器、工具调用及多会话 KV 缓存管理仍在路线图阶段。

## 分块 Prompt Prefill

```sh
roton run SmolLM2-135M-Instruct-Q8_0.gguf "Your prompt here" \
  --max-tokens 32 --max-ctx 1024 --prefill-batch 64 --prefill-backend auto
```

`--prefill-batch 1` 使用原来的顺序路径，2–512 指定每块 token 数。`--prefill-backend auto|metal3|mpp` 选择 FP16 矩阵乘后端。CLI 会显示实际路径、Prefill 耗时和临时缓冲区分配量。

每次投影只展开当前一张矩阵，复用同一个 FP16 转置缓冲区；激活转为 FP16，矩阵乘结果以 FP32 输出。原始权重保持 mmap 映射，Decode 与最终 LM head 沿用量化 GEMV。临时缓冲区上限为 512 MiB，超出即报错。分块间通过绝对位置 RoPE、因果 GQA 和 KV 缓存衔接，完成 Prefill 后继续逐 token 解码。

## 混合量化 GGUF

v0.2.3 已加入 Q5_0、Q5_1、Q5_K CPU 解码和 Metal GEMV。文件名不代表所有张量都采用同一种格式：SmolLM2 的 Q4_K_M 包含 Q5_0，Q5_K_M 和 Q5_K_S 在非 256 对齐维度上包含 Q5_1。旧版 v0.2.1 会拒绝这些文件，现在已通过真实推理验证。

```sh
curl -fL -o SmolLM2-135M-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
roton run SmolLM2-135M-Instruct-Q4_K_M.gguf \
  "The capital of France is" --max-tokens 32 --max-ctx 256
```

测试文件、参考数据与误差标准见[验证与复现说明](docs/VALIDATION.md)。这些验证不代表已经完成与其他引擎的整模型对齐或性能领先证明。

## 硬件自动分流

分块 Prefill 在 MPP FP16 管线编译成功时使用 MPP，否则回退 Metal 3。可用 `--prefill-backend metal3` 或 `mpp` 显式指定；不支持 MPP 时会报错。Decode 使用量化 GEMV，尚未实现按模型自动调优。

```text
roton 启动探测 (MTLDevice + NSProcessInfo)
  ├── Apple10 (M5) + macOS 26+     ──▶ Metal 4 / MPP `matmul2d`（调用 GPU 内置神经网络加速器）
  ├── Apple7–9 (M1–M4) + macOS 26+ ──▶ MPP `matmul2d` / Metal 3 `simdgroup_matrix`（依硬件能力）
  └── macOS 13–15（全系 M 芯片）    ──▶ Metal 3 `simdgroup_matrix` 通用回退路径
```

## 架构与路线图

```text
crates/
├── roton-core/      # GGUF v2/v3 零拷贝 mmap 加载、BPE/SentencePiece 分词器、量化布局与内存规划
├── roton-metal/     # 持久化 Metal 3 & Metal 4/MPP 引擎、GPU 算子与 GgufRunner
└── roton-cli/       # 单二进制 `roton` CLI（`info`、`plan`、`bench`、`inspect`、`run`、`chat`、`serve`）
```

完整系统设计请查看 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**，分阶段开发里程碑请查看 **[docs/ROADMAP.md](docs/ROADMAP.md)**。

## 参与贡献

欢迎提交不同 M1–M5 芯片的实测数据、Metal 算子优化或新模型家族支持，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 开源协议

[MIT License](LICENSE-MIT) © 2026 [chainhelen](https://github.com/chainhelen)。
