import argparse
import json
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer

from orbit_mini_core import OrbitMini, format_chat

STOP_TOKENS = ("<|end|>", "<|eos|>", "<|im_end|>", "<|endoftext|>")


def safe_local_path(raw: str, allowed_suffixes: tuple[str, ...]) -> Path:
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path.name}")
    if path.suffix.lower() not in allowed_suffixes:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return path


def load_tokenizer(path: Path):
    tok = Tokenizer.from_file(str(path))
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        tok = tok.compile()
    return tok


def load_weights(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        for key in ("model_bf16", "model", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


def sample_next(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    scaled = logits.float() / temperature
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = cdf - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        pick = torch.multinomial(sorted_probs, 1)
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, 1).item())


def generate(model, tok, prompt: str, device: str, max_new: int, temperature: float, top_p: float) -> str:
    max_ctx = max(1, int(model.cfg["block_size"]) - min(max_new, 256))
    ids = tok.encode(prompt).ids[-max_ctx:]
    if not ids:
        return ""
    stop_ids = {tok.token_to_id(t) for t in STOP_TOKENS if tok.token_to_id(t) is not None}
    out = []
    with torch.no_grad():
        lg, kvs = model.forward_with_cache(torch.tensor([ids], dtype=torch.long, device=device), None)
        for _ in range(max_new):
            nxt = sample_next(lg[0, -1], temperature, top_p)
            if nxt in stop_ids:
                break
            out.append(nxt)
            lg, kvs = model.forward_with_cache(torch.tensor([[nxt]], dtype=torch.long, device=device), kvs)
    text = tok.decode(out, skip_special_tokens=False)
    for token in STOP_TOKENS:
        text = text.replace(token, "")
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description="Run Orbit Mini locally (offline).")
    parser.add_argument("--weights", required=True, help="Path to orbit-mini.safetensors or .pt")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--system", default=None, help="Optional system prompt")
    parser.add_argument("--max-new", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    max_new = max(1, min(args.max_new, 512))
    temperature = max(0.0, min(args.temperature, 2.0))
    top_p = max(0.05, min(args.top_p, 1.0))

    weights_path = safe_local_path(args.weights, (".safetensors", ".pt"))
    tok_path = safe_local_path(args.tokenizer, (".json",))
    cfg_path = safe_local_path(args.config, (".json",))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tok = load_tokenizer(tok_path)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    model = OrbitMini(cfg)
    state = load_weights(weights_path)
    model.load_state_dict(state, strict=True)
    if device == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    model.eval()

    history = []
    print(f"Orbit Mini ready on {device}. Type 'exit' to quit.")
    while True:
        try:
            user_msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("exit", "quit"):
            break
        turns = history + [("user", user_msg)]
        prompt = format_chat(turns, system=args.system)
        reply = generate(model, tok, prompt, device, max_new, temperature, top_p)
        print(f"Orbit: {reply}")
        history.extend([("user", user_msg), ("assistant", reply)])
        if len(history) > 12:
            history = history[-12:]


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
