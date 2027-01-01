#!/usr/bin/env python3
"""
Generate 100 x 4096-token real Python code prompts for vLLM (real_code_4k.jsonl)
and SGLang ShareGPT (real_code_4k_sglang.json) speculative-decoding benchmarks.
"""
import argparse
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer


def collect_py_sources(source_dir: str | None) -> list[Path]:
    roots = []
    if source_dir:
        roots.append(Path(source_dir))
    else:
        for pkg in ("vllm", "sglang"):
            try:
                mod = __import__(pkg)
                roots.append(Path(mod.__file__).resolve().parent)
            except Exception:
                pass
        roots.append(Path(sys.executable).resolve().parent.parent / "lib")
    files = []
    seen = set()
    for r in roots:
        if not r.exists():
            continue
        for p in sorted(r.rglob("*.py")):
            rp = p.resolve()
            if rp not in seen and p.is_file() and p.stat().st_size > 2048:
                seen.add(rp)
                files.append(p)
        if len(files) >= 500:
            break
    return files


def build_exact_chunk(tok, ids: list[int], target_len: int) -> tuple[str, int]:
    cur = min(len(ids), target_len)
    for delta in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6]:
        n = cur + delta
        if n <= 0 or n > len(ids):
            continue
        text = tok.decode(ids[:n], skip_special_tokens=True)
        if len(tok.encode(text, add_special_tokens=False)) == target_len:
            return text, n
    return tok.decode(ids[:cur], skip_special_tokens=True), cur


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--num-prompts", type=int, default=100)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--source-dir", default=None, help="Optional root directory of .py files.")
    p.add_argument("--out-dir", default=".")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    files = collect_py_sources(args.source_dir)
    if not files:
        raise RuntimeError("No Python source files found to build dataset.")

    token_pool: list[int] = []
    prompts: list[str] = []
    f_idx = 0

    while len(prompts) < args.num_prompts:
        while len(token_pool) < args.seq_len + 64 and f_idx < len(files):
            try:
                raw = files[f_idx].read_text(encoding="utf-8", errors="ignore")
                if raw.strip():
                    token_pool.extend(tok.encode(raw + "\n", add_special_tokens=False))
            except Exception:
                pass
            f_idx += 1
        if len(token_pool) < args.seq_len:
            raise RuntimeError(f"Ran out of source tokens after {len(prompts)} prompts.")
        text, consumed = build_exact_chunk(tok, token_pool[: args.seq_len + 32], args.seq_len)
        prompts.append(text)
        token_pool = token_pool[consumed:]

    jsonl_path = out_dir / "real_code_4k.jsonl"
    sglang_path = out_dir / "real_code_4k_sglang.json"

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for pr in prompts:
            f.write(json.dumps({"prompt": pr}) + "\n")

    sglang_rows = [
        {"conversations": [{"from": "human", "value": pr}, {"from": "gpt", "value": "ok"}]}
        for pr in prompts
    ]
    with open(sglang_path, "w", encoding="utf-8") as f:
        json.dump(sglang_rows, f)

    print(f"[✓] Generated {len(prompts)} prompts -> {jsonl_path} & {sglang_path}")


if __name__ == "__main__":
    main()