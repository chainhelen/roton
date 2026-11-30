<div align="center">

# roton — Apple Silicon 上的 Rust + Metal 大模型推理引擎

**单个二进制文件，在 Mac 上运行 GGUF 模型。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE-MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M5)-black.svg)](#硬件自动分流)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](Cargo.toml)

</div>

---

`roton` 是面向 Apple Silicon Mac 的实验性本地 LLM 推理引擎，基于 **Rust 与 Metal**，将 GGUF 权重内存映射至 Metal 缓冲区。提供预编译 macOS arm64 二进制，无需 Cargo、Rust、Python、Xcode 或系统库外的运行依赖。

当前支持 `llama` 架构稠密模型、贪心解码和逐 token prefill，已验证 SmolLM2-135M-Instruct 的 Q8_0、Q4_K_M、Q5_K_M 和 Q5_K_S。下一重点是将**批处理 Metal 4 / MPP Prefill 接入真实模型推理**；下方 MPP 成绩目前仅来自独立算子基准。

第一版聚焦单机推理；**第二版计划通过雷电连接多台 Mac，联合内存运行更大的模型**。MoE 专家统计和裁剪属于研究方向，尚未实现。

> 名称取自朗道超流理论中的准粒子 *roton（旋子）*——寓意 Token 在统一内存中零阻力高速流动。

> 计时说明：当前 CLI 的 decode 吞吐按 prefill 之后的实际 forward 次数统计（包含预测停止 token 的步骤），不包含流式输出耗时。第一个输出 token 在 prefill 中预测。下方 v0.2.0 历史数据使用旧计时口径，不能直接比较。

## 实测性能（Apple M5 Pro · Apple10 · macOS 26）

### 端到端真实模型推理（`roton run`，真实 GGUF 权重）

在 Apple M5 Pro（48 GiB 统一内存）上通过零拷贝 `mmap` → Metal `newBufferWithBytesNoCopy` 与单 Command Buffer 逐 Token 执行实测：

```bash
./target/release/roton run SmolLM2-135M-Instruct-Q8_0.gguf \
  "The capital of France is" --max-tokens 64 --max-ctx 256
```

| 模型 | 量化格式 | Prompt | 输出开头 | Prefill | Decode |
|---|---|---:|---|---:|---:|
| **SmolLM2-135M-Instruct**（`bartowski/SmolLM2-135M-Instruct-GGUF`） | `Q8_0`（138 MB） | 5 tok | `" Paris."`（共 64 tok） | **134.0 tok/s** | **353.3 tok/s** |

### 算子微基准（`roton bench`，运行时编译 MSL + CPU 参考校验）

| 计算阶段 / 算子路径 | 规模 | GPU 耗时 | 实测算力 / 带宽 | 加速比 | 精度校验 |
|---|---|---:|---:|---:|---:|
| Prefill · Metal 3 (`simdgroup_matrix`, M1–M5 通用) | 2048 × 2048 × 2048 | 4.08 ms | 4.21 TFLOPS | 1.00× | CPU 基准 |
| **Prefill · Metal 4 / MPP FP16 (`matmul2d`)** | 2048 × 2048 × 2048 | **1.06 ms** | **16.14 TFLOPS** | **3.84×** | `6.26e-7` |
| **Prefill · Metal 4 / MPP W8A16 (`half × int8`)** | 2048 × 2048 × 2048 | **1.07 ms** | **16.12 TFLOPS** | **3.83×** | `< 1e-2` |
| Decode · `Q8_0` GEMV（零拷贝统一内存） | 14336 × 4096 | 0.398 ms | **156.9 GB/s** | — | `< 1e-4` |
| **Decode · `Q4_0` GEMV（零拷贝统一内存）** | 14336 × 4096 | **0.138 ms** | **239.8 GB/s** | — | `< 1e-4` |

## 快速开始

Apple Silicon Mac 可以直接下载二进制，**不需要 Cargo、Rust 或 Xcode**。构建目标为 macOS 13+；CI 在 macOS 15 上验证，真实模型推理在 macOS 26 上验证。

```bash
(
set -eu
mkdir -p /tmp/roton-install "$HOME/.local/bin"
cd /tmp/roton-install
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.2.3/roton-macos-arm64.tar.gz
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.2.3/SHA256SUMS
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

## 当前支持范围与限制（`v0.2.3`）

- **已验证可端到端运行（`roton run`）**：
  - 标准 `llama` 稠密 GGUF 模型（支持 tied 或独立 `output.weight`），已完成 **`SmolLM2-135M-Instruct-Q8_0.gguf`**（`bartowski/SmolLM2-135M-Instruct-GGUF`，138 MB）真实推理验证。
  - 已支持的矩阵权重量化类型：`Q8_0`、`Q4_0`、`Q4_K`、`Q5_0`、`Q5_1`、`Q5_K`、`Q6_K`、`F16`、`F32`（RMSNorm 权重为 `F32`）。
  - 支持零拷贝 `mmap` → Metal `newBufferWithBytesNoCopy`、内置 GGUF BPE / SentencePiece 分词器及单 Command Buffer 逐 Token GPU 执行。
- **当前限制**：
  - **仅支持 Greedy（贪心）解码**（温度采样与 top-p 采样尚未接入 `roton run`）。
  - **Prompt Prefill 为逐 Token 串行执行**（批处理 Metal 4 / MPP Prefill 在后续里程碑实现）。
  - **Qwen、MoE（`Qwen3.6` / `LFM2.5`）、GLM-5.x** 原生运行器与 OpenAI/Anthropic HTTP 服务仍在路线图阶段，尚未在 `roton run` 中开放。

## 混合量化 GGUF

v0.2.3 增加 Q5_0、Q5_1、Q5_K CPU 解码和 Metal GEMV。文件名不代表所有张量都采用同一种格式：SmolLM2 的 Q4_K_M 包含 Q5_0，Q5_K_M 和 Q5_K_S 在非 256 对齐维度上包含 Q5_1。旧版 v0.2.1 会拒绝这些文件，现在已通过真实推理验证。

```sh
curl -fL -o SmolLM2-135M-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
roton run SmolLM2-135M-Instruct-Q4_K_M.gguf \
  "The capital of France is" --max-tokens 32 --max-ctx 256
```

测试文件、参考数据与误差标准见[验证与复现说明](docs/VALIDATION.md)。这些验证不代表已经完成与其他引擎的整模型对齐或性能领先证明。

## 硬件自动分流

以下为 GEMM 基准路径。模型运行器当前使用量化 GEMV 和逐 token prefill，尚未实现按模型自动调优。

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
└── roton-cli/       # 单二进制 `roton` CLI（`info`、`plan`、`bench`、`inspect`、`run`）
```

完整系统设计请查看 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**，分阶段开发里程碑请查看 **[docs/ROADMAP.md](docs/ROADMAP.md)**。

## 参与贡献

欢迎提交不同 M1–M5 芯片的实测数据、Metal 算子优化或新模型家族支持，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 开源协议

[MIT License](LICENSE-MIT) © 2026 [chainhelen](https://github.com/chainhelen)。
