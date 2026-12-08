#!/usr/bin/env python3
"""Minimal Qwen3-VL chat-template tokenizer helper for ArcFlux CLI."""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Path to tokenizer.json or directory containing it")
    ap.add_argument("--prompt", required=True, help="Prompt string")
    ap.add_argument("--pad-multiple", type=int, default=80, help="Pad length to multiple of N (default: 80)")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--qwen21", action="store_true", help="Use Qwen-Image-2.1 system prompt template (unpadded)")
    args = ap.parse_args()

    p = Path(args.tokenizer)
    if p.is_dir():
        if (p / "tokenizer.json").is_file():
            p = p / "tokenizer.json"
        elif (p / "text_encoder" / "tokenizer.json").is_file():
            p = p / "text_encoder" / "tokenizer.json"

    tok = Tokenizer.from_file(str(p))
    if args.qwen21:
        formatted = (
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
            f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
        args.pad_multiple = 1
    else:
        # Exact Qwen3-VL chat template for single user prompt + generation prompt
        formatted = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    enc = tok.encode(formatted, add_special_tokens=True)
    ids = enc.ids[: args.max_length]
    real_len = len(ids)

    pad_id = tok.token_to_id("<|endoftext|>")
    if pad_id is None:
        pad_id = 151643

    mult = max(1, args.pad_multiple)
    pad_len = min(((real_len + mult - 1) // mult) * mult, args.max_length)
    mask = [1] * real_len + [0] * (pad_len - real_len)
    ids = ids + [pad_id] * (pad_len - real_len)

    print(json.dumps({"ids": ids, "mask": mask, "real_len": real_len}))


if __name__ == "__main__":
    main()
