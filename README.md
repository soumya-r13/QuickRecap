QuickRecap: Adaptive On-Device Meeting Summarizer

A high-performance, privacy-first transcription tool engineered for Apple Silicon.
**QuickRecap** uses quantization and dynamic context heuristics to transcribe and summarize meetings locally—zero cloud latency, zero data leaks.

<p align="center">
  <img src="https://img.shields.io/badge/Chip-Apple%20M1%2F%2FM2%2F%2FM3-white?logo=apple" alt="Apple Silicon">
  <img src="https://img.shields.io/badge/Privacy-100%25%20Offline-green" alt="Privacy">
  <img src="https://img.shields.io/badge/Framework-MLX-blue" alt="MLX">
</p>

* **Engine:** Built on [MLX](https://github.com/ml-explore/mlx) (Apple's native array framework).
* **Adaptive Logic:** Implements heuristic-based "Context Switching" to dynamically adjust token budgets and prompt styles based on transcript length.
* **Latency:** Achieves **<1.5s** end-to-end summarization on M-Series chips.
* **Memory:** Optimized to run within **4GB Unified Memory** using 4-bit quantization.

> Architecture
`[Audio Input] -> [FFmpeg] -> [Whisper-Small] -> [Heuristic Selector] -> [Llama-3.2 (4-bit)]`

> The "Smart Context" Engine
Unlike standard wrappers, QuickRecap analyzes input density before inference:
* **Short Memos (<7 min):** Zero-shot bullet extraction (Low latency).
* **Standard Meetings:** Executive Summary + Key Takeaways.
* **Long Reports (>30 min):** Structured "Meeting Minutes" with Action Items & Decisions.

> Benchmarks (M-Series)
| Metric | QuickRecap | Cloud API Approach |
| :--- | :--- | :--- |
| **Data Privacy** | 100% Local | Vulnerable in transit |
| **Inference Cost** | $0.00 | ~$0.02 per minute |
| **Context Logic** | Dynamic (Adaptive) | Static (One-size-fits-all) |

> How to Run
1. Clone the repo:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/QuickRecap.git](https://github.com/YOUR_USERNAME/QuickRecap.git)
   cd QuickRecap