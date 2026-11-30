<div align="center">

# roton — Apple Silicon 上的 Rust + Metal 大模型推理引擎

**单个二进制文件，在 Mac 上运行 GGUF 模型。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE-MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M5)-black.svg)](#硬件自动分流)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](Cargo.toml)

<br><br>
<img src="docs/assets/m5-benchmark.svg" alt="roton Apple M5 Pro Metal 4 MPP vs Metal 3 实测" width="840">

</div>

---

`roton` 是面向 Apple Silicon Mac 的实验性本地 LLM 推理引擎，基于 **Rust 与 Metal**，将 GGUF 权重内存映射至 Metal 缓冲区。提供预编译 macOS arm64 二进制，无需 Cargo、Rust、Python、Xcode 或系统库外的运行依赖。

v0.5.0 新增 **`roton serve` 文本生成 HTTP 服务**，提供 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 形状的接口及 SSE 流式响应，并提供一行安装脚本。服务当前只实现文本 API 的子集，**尚不支持工具调用，未验证 Claude Code / OpenCode 的完整工作流**。请求示例见 [HTTP 使用说明](docs/HTTP_SERVER.md)。

已支持稠密 Qwen2 / Qwen2.5、Qwen3 和 llama GGUF，温度与 top-p 采样，以及交互式 `roton chat`。Metal 3 / Metal 4 MPP 分块 Prefill 可用 `--prefill-batch 64` 启用；`roton run` 默认仍按 token 顺序处理。

第一版聚焦单机推理；**第二版计划通过雷电连接多台 Mac，联合内存运行更大的模型**。MoE 专家统计和裁剪属于研究方向，尚未实现。

> 名称取自朗道超流理论中的准粒子 *roton（旋子）*——寓意 Token 在统一内存中零阻力高速流动。

> 计时说明：当前 CLI 的 decode 吞吐按 prefill 之后的实际 forward 次数统计（包含预测停止 token 的步骤），不包含流式输出耗时。第一个输出 token 在 prefill 中预测。

## 实测性能（Apple M5 Pro · Apple10 · macOS 26）

### Qwen2.5 与 Qwen3 端到端冒烟实测（`v0.4.0`）

Apple M5 Pro（48 GiB，macOS 26），零拷贝 `mmap` → Metal，`--chat`（ChatML 特殊控制符）+ 贪心解码（`--temp 0`）：

| 模型（`Q4_K_M`） | Prompt | Prefill 路径 | Prefill 耗时 / 速度 | Decode 速度 | 说明 |
|---|---:|---|---:|---:|---|
| **Qwen2.5-0.5B-Instruct**（`qwen2`，24 层，Q/K/V 偏置） | 18 tok | 串行 GEMV | 288.82 ms（62.3 tok/s） | 194.8 steps/s | 三种路径 26-tok 输出完全一致 |
| **Qwen2.5-0.5B-Instruct**（`qwen2`） | 18 tok | Metal 3 batch 64 | 91.93 ms（195.8 tok/s） | 194.0 steps/s | Prefill 较串行快 3.14× |
| **Qwen2.5-0.5B-Instruct**（`qwen2`） | 18 tok | **Metal 4 MPP batch 64** | **69.78 ms（258.0 tok/s）** | **199.1 steps/s** | **较串行快 4.14×，较 Metal 3 快 1.32×** |
| **Qwen3-0.6B**（`qwen3`，28 层，`q_dim=2048`，QK-Norm） | 21 tok | **Metal 4 MPP batch 64** | **78.71 ms（266.8 tok/s）** | **101.1 steps/s** | 原生 `<think>` 推理输出通过 |


### Qwen3-1.7B 重复实测（`v0.6.0` 发布程序）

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

### 算子微基准（`roton bench`，运行时编译 MSL + CPU 参考校验）

| 计算阶段 / 算子路径 | 规模 | GPU 耗时 | 实测算力 / 带宽 | 加速比 | 精度校验 |
|---|---|---:|---:|---:|---:|
| Prefill · Metal 3 (`simdgroup_matrix`, M1–M5 通用) | 2048 × 2048 × 2048 | 4.08 ms | 4.21 TFLOPS | 1.00× | CPU 基准 |
| **Prefill · Metal 4 / MPP FP16 (`matmul2d`)** | 2048 × 2048 × 2048 | **1.06 ms** | **16.14 TFLOPS** | **3.84×** | `6.26e-7` |
| **Prefill · Metal 4 / MPP W8A16 (`half × int8`)** | 2048 × 2048 × 2048 | **1.07 ms** | **16.12 TFLOPS** | **3.83×** | `< 1e-2` |
| **Decode · `Q4_0` GEMV（统一内存）** | 14336 × 4096 | **0.121 ms** | **273.6 GB/s** | — | `< 1e-4` |
| **Decode · `Q8_0` GEMV（`float4` 向量化）** | 14336 × 4096 | **0.246 ms** | **253.9 GB/s** | +62% | `< 1e-4` |
| **Decode · `Q4_K` GEMV（8-lane 块内并行）** | 14336 × 4096 | **0.139 ms** | **237.4 GB/s** | +81% | `< 1e-4` |
| **Decode · `Q6_K` GEMV（8-lane 块内并行）** | 14336 × 4096 | **0.209 ms** | **231.0 GB/s** | +43% | `< 1e-4` |

## 快速开始

一行安装预编译 `macos-arm64` 单二进制（自动校验 `SHA256SUMS`，无需 Rust/Python/Xcode）：

```bash
curl -fsSL https://raw.githubusercontent.com/chainhelen/roton/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
roton info
```

安装脚本不包含模型。按下方步骤下载模型后即可运行；需要 HTTP 文本接口时，见[模型下载、启动服务与 curl 请求示例](docs/HTTP_SERVER.md)。

### 手动下载或源码编译

Apple Silicon Mac 可以直接下载二进制，**不需要 Cargo、Rust 或 Xcode**。构建目标为 macOS 13+；CI 在 macOS 15 上验证，真实模型推理在 macOS 26 上验证。

```bash
(
set -eu
mkdir -p /tmp/roton-install "$HOME/.local/bin"
cd /tmp/roton-install
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.6.0/roton-macos-arm64.tar.gz
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.6.0/SHA256SUMS
shasum -a 256 -c SHA256SUMS
# 仅在校验通过后继续
tar -xzf roton-macos-arm64.tar.gz
install -m 755 roton "$HOME/.local/bin/roton"
)
export PATH="$HOME/.local/bin:$PATH"
roton info
```

将 PATH 那行加入 `~/.zshrc` 后，新终端也可直接使用 `roton`。发布包暂未经过 Apple 公证；如 macOS 拦截，请按系统提示在“隐私与安全性”中审核，不建议关闭系统安全检查。

下载示例模型并运行：

```bash
curl -fL -o SmolLM2-135M-Instruct-Q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
roton run SmolLM2-135M-Instruct-Q8_0.gguf \
  "The capital of France is" --max-tokens 64 --max-ctx 256
roton bench 2048 2048 2048
```

### 开发者：从源码构建

仅修改源码时需要 Rust 和 Apple Command Line Tools。

```bash
git clone https://github.com/chainhelen/roton
cd roton
cargo build --release --locked
./target/release/roton info
```

## 当前支持范围与限制（`v0.6.0`）

- **已验证可端到端运行（`roton run`）**：
  - 稠密 `llama`、`qwen2`（Qwen2.5）和 `qwen3` GGUF 模型，覆盖 SmolLM2-135M 的四种量化，以及 Qwen2.5-0.5B、Qwen3-0.6B、Qwen3-1.7B 的 `Q4_K_M` 冒烟测试。短输出测试不等于一般性的模型精度验证。
  - 已支持的矩阵权重量化类型：`Q8_0`、`Q4_0`、`Q4_K`、`Q5_0`、`Q5_1`、`Q5_K`、`Q6_K`、`F16`、`F32`（RMSNorm 权重为 `F32`）。
  - 支持零拷贝 `mmap` → Metal `newBufferWithBytesNoCopy`、内置 GGUF BPE / SentencePiece 分词器及单 Command Buffer 逐 Token GPU 执行。
- **当前限制**：
  - **HTTP 服务仅支持文本子集**：工具定义、工具结果和图片不受支持，未支持字段可能被静默忽略；达到 token 上限时的停止原因尚未准确区分。不能据此宣称完整兼容编程 Agent。
  - `roton chat` 每轮重新 Prefill 历史记录，尚未跨轮复用 KV 前缀。
  - **默认按 token 顺序 Prefill**；可选分块 FP16 路径会改变数值舍入，部分输入的生成结果可能不同。
  - **MoE（`Qwen3.6` / `LFM2.5`）、GLM-5.x** 原生运行器、工具调用和跨请求 KV 前缀缓存仍在路线图阶段。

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
