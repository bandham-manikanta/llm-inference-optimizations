# LLM Inference Optimizations

This is a collection of my systems-level inference optimization studies.

| # | Study | Setup | Key Result |
| :---: | :--- | :--- | :--- |
| **01** | [**Single-GPU Serving Optimization**](./01-single-gpu-serving-optimization/) | [`Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)<br>`1× A100-80GB` | • **`2.34×` throughput** (`504.8 → 1,184.0 tok/s`)<br>• **`2.41×` lower TPOT** (`17.87 → 7.42 ms`)<br>• **`2.16×` lower TTFT** (`998 → 463 ms`) |
| **02** | [**Multi-GPU TP Scaling**](./02-multi-gpu-tp-scaling/) | [`Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B)<br>`4× A100-80GB` | • **`1.96×` prefill input throughput vs. `TP=4`** (`5,813 → 11,367 tok/s`)<br>• **`1.96×` decode output throughput vs. `TP=4`** (`1,121 → 2,201 tok/s`)<br>• **`2.09×` lower p99 TTFT vs. `TP=4`** (`41.9 → 20.0 s`) |