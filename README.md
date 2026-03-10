# 🩺 Medical LLM Fine-Tuning (Llama-3 8B)

This repository contains the training pipeline and adapter configurations for a domain-specific Large Language Model trained on medical QA data (MedQuAD). The project demonstrates how to effectively fine-tune an 8-Billion parameter model (Meta Llama-3 8B) on highly constrained consumer hardware (e.g., a single 16GB Google Colab GPU) without sacrificing linguistic capability or encountering Out-of-Memory (OOM) errors.

## 🚀 Key Features & Approach

### 1. Hardware & Memory Optimization
Successfully trained an 8-billion parameter model on a single GPU by shrinking its core memory footprint from 16GB to ~4GB. 
* Utilized **4-bit NormalFloat (NF4)** with double quantization via `bitsandbytes`.
* Prevented memory crashes and improved learning efficiency by pairing a **32-bit Paged AdamW optimizer** which dynamically pages gradient states between GPU VRAM and CPU RAM.

### 2. Depth-Gated Architecture Strategy
Instead of blindly fine-tuning all layers, this pipeline implements **mechanistic interpretability** to target specific matrices and layers based on how Llama-3 processes information:
* **Lower Layers (0-10):** Completely **frozen** to protect the model's foundational English fluency, grammar, and syntax.
* **Middle Layers (11-20):** Gently steered the model's attention toward medical context by tuning just the `q_proj` (Query) and `v_proj` (Value) matrices.
* **Upper Layers (21-31):** Systematically injected deep medical facts by aggressively fine-tuning all attention and feed-forward matrices (`q_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) where the model naturally synthesizes abstract knowledge.

### 3. Weight-Decomposed Low-Rank Adaptation (DoRA)
Standard LoRA inextricably links weight updates in terms of magnitude and direction. This project uses **DoRA (Rank=16, Alpha=32)**, which cleanly separates weight updates into magnitude and direction. This allows the model to efficiently pivot its internal vectors toward medical concepts without destabilizing the pre-trained weights.

## ⚙️ Tech Stack
* **Base Model:** Meta Llama-3 8B (Decoder-only Transformer)
* **Dataset:** MedQuAD (Medical Question Answering Dataset)
* **Libraries:** PyTorch, Hugging Face `transformers`, `peft` (DoRA), `bitsandbytes`, `trl`
* **Inference:** Standard Hugging Face Pipeline / PEFT

## 🧠 Why DoRA over LoRA?
DoRA decomposes the pre-trained weight matrix into a magnitude vector ($m$) and a directional matrix ($V$). Applying low-rank updates strictly to the directional matrix allows the model to learn much more like it would during full-parameter fine-tuning, resulting in a steeper gradient descent curve and better mastery of the niche medical domain.

## 🔮 Future Developments
* **vLLM Integration:** Merge the DoRA adapter weights back into the FP16 base tensors to deploy a local execution engine via vLLM. This will exploit PagedAttention to dynamically partition the KV-cache, eliminate GPU memory fragmentation, and achieve maximum generation throughput for local real-time inference.
