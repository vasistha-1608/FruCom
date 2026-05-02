# [FruCom(Frugal Compute)]

> **A high-performance, memory-efficient inference engine for language models on consumer-grade NVIDIA GPUs.**

## 📌 Project Overview
**[FruCom]** is a custom-built C++/CUDA inference engine designed to run language models — from SLMs to LLMs and LRMs — on consumer GPUs with 6-16GB VRAM.

Current inference engines often prioritize data center hardware (A100/H100) or rely on heavy frameworks like PyTorch. This project aims to strip away the abstraction layers, communicating directly with the GPU to maximize token throughput and minimize memory footprint.

## 🎯 Goals & Philosophy
* **Memory is King:** The primary constraint is fitting useful models (Phi-3, Gemma, Llama-3, DeepSeek-R1-distill) into limited VRAM.
* **Speed Matters:** Inference must be interactive — low-latency token generation for real-time chat.
* **Zero-Dependency Core:** Raw C++ and CUDA. No PyTorch, no TensorFlow, no ONNX runtime.
* **Quantization-First:** 4-bit and 8-bit quantization to fit 7B-14B models on 6-8GB GPUs.

## 🛠️ Tech Stack
* **Language:** C++ (Host logic), CUDA (Device kernels)
* **Build System:** CMake
* **Target Hardware:** NVIDIA GPUs (Ampere/Ada Lovelace) with 6-16GB VRAM.
* **Supported OS:** Linux & Windows

## 👥 Target Audience
* **Students & Researchers:** Who want to run experiments on local gaming laptops (e.g., RTX 3060/4050/4060) without cloud costs.
* **Edge Developers:** Deploying AI on resource-constrained devices or desktops where the GPU is shared.
* **Systems Engineers:** Developers looking to understand the low-level implementation of Transformer inference.

## 🗺️ Roadmap
### Phase 1: Foundations
- [x] Define project architecture and requirements.
- [x] Implement Safetensors model loader (C++, mmap, multi-shard).
- [x] GPU Tensor class with host/device transfers.
- [x] Model config parsing (Hugging Face config.json).
- [x] Structured weight loading for Phi-3 (all layers to GPU).

### Phase 2: The Core (Current Focus)
- [ ] Tokenizer (SentencePiece BPE).
- [ ] Core CUDA kernels (matmul, RMSNorm, RoPE, SiLU, softmax).
- [ ] Transformer forward pass (attention + MLP).
- [ ] End-to-end inference on Phi-3 Mini.

### Phase 3: Optimization & Scale
- [ ] KV Cache for autoregressive generation.
- [ ] 4-bit / 8-bit quantization (fit 7B+ models on 6-8GB VRAM).
- [ ] Speculative decoding.
- [ ] Support for additional architectures (Llama, Gemma, DeepSeek).

## ⚠️ Scope & Limitations
* **Inference Only:** No training or fine-tuning.
* **Single GPU:** Optimized for single-card setups (6-16GB VRAM).
* **NVIDIA Only:** CUDA-enabled devices. No CPU, AMD, or Intel GPU support currently.

## 🤝 Contributing
This project is currently in the **Pre-Alpha / Architecture** phase. We are laying the groundwork before writing the core kernels.
