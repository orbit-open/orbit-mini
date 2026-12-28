# Security Policy

## Reporting a Vulnerability

Please report security issues privately using GitHub's **Private Vulnerability Reporting** feature on this repository (**Security → Report a vulnerability**). Do not open public issues for suspected vulnerabilities.

## Security Design

- **Offline inference only:** `inference.py` makes no network requests, sends no telemetry, and requires no API keys.
- **Safe weight loading:** Prefer `.safetensors` weights. When loading `.pt` files, `weights_only=True` is enforced to prevent arbitrary code execution via pickle.
- **Bounded inputs:** Generation length, sampling parameters, context window, and file extensions are validated locally.
