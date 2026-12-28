# Orbit Mini

Lightweight bilingual (English / Spanish) chat model inference code. Runs **100% offline** on CPU or CUDA with **zero API keys** and **zero telemetry**.

## Architecture

| Parameter | Value |
|---|---|
| Layers | 28 |
| Hidden size | 1024 |
| Attention | GQA (16 query / 4 KV heads, interleaved RoPE) |
| FFN | SwiGLU (`d_ff = 2816`) |
| Vocabulary | 32,000 |
| Context length | 1024 |
| Weight tying | Enabled (`tok_emb` / `lm_head`) |
| Chat format | `chatml_v1` |

## Evaluation

Public 0-shot benchmark average (`ARC-E`, `HellaSwag`, `WinoGrande`, `BoolQ`): **`44.4%`**.

## Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `orbit-mini.safetensors` and `tokenizer.json` from this repository's **Releases** page (once published).
3. Run locally:
   ```bash
   python inference.py --weights orbit-mini.safetensors --tokenizer tokenizer.json --config config.json
   ```

## Security

- Prefer `.safetensors` weights (no pickle deserialization).
- `.pt` files are loaded strictly with `weights_only=True`.
- See [SECURITY.md](SECURITY.md) for responsible disclosure.

## Limitations

Orbit Mini is a small experimental language model. It can produce inaccurate or nonsensical outputs and should not be used for medical, legal, financial, or safety-critical decisions.

## License

Released under the [Apache License 2.0](LICENSE) — provided **"AS IS"**, without warranty of any kind.
