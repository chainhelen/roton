<div align="center">

# roton

**面向 Apple Silicon 的零依赖 Rust + Metal 4 / MPP 端侧推理引擎。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE-MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M5)-black.svg)](#硬件自动分流)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](Cargo.toml)

</div>

---

`roton` 是专为 Apple Silicon（`M1`–`M5`）从零打造的纯 Rust 大模型与 MoE 推理引擎。它编译为单一无依赖二进制文件，**不需要 Python**，也**不需要安装 15 GB 的 Xcode**（Metal Shader 在运行时直接编译）。在 macOS 26+ 上会自动启用 **Metal 4 / MetalPerformancePrimitives（`matmul2d`）** 释放 Apple M5 GPU 神经网络加速器算力，在 M1–M4 或旧版 macOS 上自动平滑回退到 **Metal 3（`simdgroup_matrix`）**。

> 名称取自朗道超流理论中的准粒子 *roton（旋子）*——寓意 Token 在统一内存中零阻力高速流动。

## 为什么做 `roton`？

| 核心目标 | `roton` 的设计思路 |
|---|---|
| **榨干 M5 新硬件，同时全系兼容 M1–M4** | 启动时自动能力探测：macOS 26+ 走 Metal 4 / MPP `matmul2d`（支持原生 `int4b`/`uint4b` 硬件张量算子），旧系统与旧芯片自动走 Metal 3 `simdgroup_matrix`。 |
| **极简纯 Rust 单二进制** | 零外部重型依赖，仅靠 Apple Command Line Tools 数秒编完；没有 Python 环境冲突与版本地狱。 |
| **面向 MoE 与 Coding Agent 场景** | 重点打磨 Qwen3.6、LFM2.5、GLM-5.x MoE（KDA + DSA + MTP），并规划**在线专家热度画像与个人领域一键剪枝**，让百 GB 级 MoE 裁成 24–36 GB 装进个人 Mac 内存全速运行。 |
| **多台 Mac 异构雷电互联（v2.0）** | 支持 M5 + M4 + M3 混合雷电线直连，按每台机器实测内存与算力动态按权切分层与专家。 |

## 实测算子性能（Apple M5 Pro · Apple10 · macOS 26）

在本地通过 `cargo run --release -- bench` 实测（FP16 → FP32 GEMM，运行时编译 MSL，结果与 CPU FP32 参考实现逐元素校验）：

| 后端路径 | 矩阵规模 (`M × N × K`) | GPU 耗时 | 实测算力 | 加速比 | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| Metal 3 (`simdgroup_matrix`, M1–M5 通用) | 2048 × 2048 × 2048 | 4.12 ms | 4.17 TFLOPS | 1.00× | — |
| **Metal 4 / MPP (`matmul2d`, M5 硬件加速)** | 2048 × 2048 × 2048 | **1.08 ms** | **15.95 TFLOPS** | **3.83×** | `6.26e-7` |
| Metal 3 (`simdgroup_matrix`) | 4096 × 4096 × 4096 | 35.13 ms | 3.91 TFLOPS | 1.00× | — |
| **Metal 4 / MPP (`matmul2d`)** | 4096 × 4096 × 4096 | **12.12 ms** | **11.34 TFLOPS** | **2.90×** | `1.59e-6` |

## 硬件自动分流

```text
roton 启动探测 (MTLDevice + NSProcessInfo)
  ├── Apple10 (M5) + macOS 26+     ──▶ Metal 4 / MPP `matmul2d`（调用 GPU 内置神经网络加速器）
  ├── Apple7–9 (M1–M4) + macOS 26+ ──▶ MPP `matmul2d` / Metal 3 `simdgroup_matrix`（按实测择优）
  └── macOS 13–15（全系 M 芯片）    ──▶ Metal 3 `simdgroup_matrix` 通用回退路径
```

## 快速开始

环境要求：Apple Silicon Mac、Rust（`rustup`）、Apple Command Line Tools（`xcode-select --install`）。

```bash
git clone https://github.com/chainhelen/roton
cd roton

# 1. 探测当前 Mac 的 GPU 架构代际、统一内存常驻上限与 Metal 4 / MPP 状态
cargo run --release -- info

# 2. 评估主流 MoE 模型在当前机器内存下是全内存运行还是流式运行
cargo run --release -- plan

# 3. 直接在本机 GPU 上对比 Metal 3 与 Metal 4 / MPP 矩阵乘性能
cargo run --release -- bench 2048 2048 2048

# 4. 解析任意 GGUF v2/v3 权重文件的元数据与张量布局
cargo run --release -- inspect /path/to/model.gguf
```

## 架构与路线图

完整系统设计请查看 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**，分阶段开发里程碑请查看 **[docs/ROADMAP.md](docs/ROADMAP.md)**。

## 参与贡献

欢迎提交不同 M1–M5 芯片的实测数据、Metal 算子优化或新模型家族支持，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 开源协议

[MIT License](LICENSE-MIT) © 2026 [chainhelen](https://github.com/chainhelen)。
