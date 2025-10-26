# ⚡ Local Vision-Language Playground (MLX + LLaVA)

## 🧠 Overview
A local **Vision-Language Model (VLM)** experiment built around **Apple’s MLX** framework.  
Powered by **LLaVA-1.5-7B-4bit**, it runs fully offline on Apple Silicon — no APIs, no latency, no cloud.  

This setup provides a simple **chat interface** with rolling context and **AppleScript popups** for quick, system-wide AI responses.

---

## ✨ Features
- 🚀 **Fully local** — everything runs on-device via MLX  
- 🧩 **LLaVA-1.5-7B-4bit** — fast and lightweight VLM  
- 💬 **Contextual chat loop** — remembers your last messages  
- 🍎 **macOS integration** — answers pop up with AppleScript  
- 🧠 Designed for **testing multimodal models locally**

---

## 🧰 Requirements
- macOS (Apple Silicon: M1/M2/M3)
- Python 3.10+
- Install MLX and LLaVA tools:
  ```bash
  pip install mlx mlx-lm
