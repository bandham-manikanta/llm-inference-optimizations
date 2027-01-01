#!/usr/bin/env python3
"""Micro-benchmark profiler for vLLM Qwen3.5-27B TP=1/2/4 on A100."""
import argparse
import os
import time

os.environ.setdefault("HF_HOME", "/gpfs/projects/MaffeiGroup/cache/hf")
os.environ.setdefault("VLLM_CACHE_ROOT", "/gpfs/projects/MaffeiGroup/cache/vllm")

from vllm import LLM, SamplingParams
from vllm.config import ProfilerConfig
from vllm.sampling_params import RequestOutputKind

DEFAULT_MODEL = "/gpfs/projects/MaffeiGroup/cache/hf/hub/models--Qwen--Qwen3.5-27B/snapshots/fc05daec18b0a78c049392ed2e771dde82bdf654"


def run_prefill(llm: LLM, num_tokens: int) -> None:
    prompt_ids = [101 + (i % 500) for i in range(num_tokens)]
    llm.generate(
        [{"prompt_token_ids": prompt_ids}],
        SamplingParams(max_tokens=1, min_tokens=1, temperature=0.0),
        use_tqdm=False,
    )


def run_decode(llm: LLM, batch_size: int, seq_offset: int = 0) -> None:
    seen = {}
    for idx in range(batch_size):
        sp = SamplingParams(
            max_tokens=30,
            min_tokens=30,
            temperature=0.0,
            ignore_eos=True,
            output_kind=RequestOutputKind.CUMULATIVE,
        )
        llm.llm_engine.add_request(
            f"dec_b{batch_size}_{seq_offset}_{idx}",
            {"prompt_token_ids": [101 + ((i + idx) % 500) for i in range(256)]},
            sp,
        )
    # Wait until every request has completed prefill + at least 1 decode token.
    while llm.llm_engine.has_unfinished_requests():
        outs = llm.llm_engine.step()
        for o in outs:
            if o.outputs:
                seen[o.request_id] = len(o.outputs[0].token_ids)
        if len(seen) == batch_size and min(seen.values()) >= 2:
            break
    time.sleep(0.5)
    # Step remaining decode tokens cleanly.
    while llm.llm_engine.has_unfinished_requests():
        llm.llm_engine.step()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--tp", type=int, required=True, choices=[1, 2, 4])
    p.add_argument("--mode", required=True, choices=["suite", "prefill", "decode"])
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    args = p.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=False,
        trust_remote_code=True,
        profiler_config=ProfilerConfig(profiler="cuda"),
    )

    # Warmup CUDA graphs and Triton kernels outside profiler capture.
    llm.generate(
        [{"prompt_token_ids": [100] * 128} for _ in range(4)],
        SamplingParams(max_tokens=4, min_tokens=4, temperature=0.0),
        use_tqdm=False,
    )

    llm.start_profile()
    time.sleep(0.5)

    if args.mode == "suite":
        for m in [512, 2048, 8192]:
            print(f"[SUITE TP={args.tp}] PREFILL M={m}", flush=True)
            run_prefill(llm, m)
            time.sleep(0.8)
        for off, b in enumerate([1, 8, 32]):
            print(f"[SUITE TP={args.tp}] DECODE B={b}", flush=True)
            run_decode(llm, b, seq_offset=off)
            time.sleep(0.8)
    elif args.mode == "prefill":
        run_prefill(llm, args.tokens)
    else:
        run_decode(llm, args.batch)

    llm.stop_profile()
    print(f"[PROFILE TP={args.tp} MODE={args.mode}] DONE", flush=True)


if __name__ == "__main__":
    main()