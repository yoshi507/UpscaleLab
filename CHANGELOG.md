# Changelog

## v1.1.1 — 2026-12-25

- Linux arm64 builds (Raspberry Pi 3/4/5 on 64-bit Raspberry Pi OS):
  `upscalelab_1.1.1_arm64.deb` and `UpscaleLab-1.1.1-aarch64.AppImage`,
  built natively on `ubuntu-22.04-arm` (glibc ≤ 2.35) with the official
  ONNX Runtime 1.22.0 aarch64 CPU library (SHA-256 pinned). CI builds,
  tests and runs a real Light-mode upscale on arm64.
- arm64 is CPU-only for now: the upstream Real-ESRGAN ncnn-Vulkan GPU
  engine is published x86_64-only, so no GPU sidecar is bundled on
  arm64; Auto/GPU selection falls back to CPU as designed. Light mode
  recommended on a Pi.
- x86_64 Linux builds move from ubuntu-24.04 to pinned ubuntu-22.04
  (glibc floor 2.35, was 2.39); GPU path unchanged.
- Release checksums are now per-architecture:
  `SHA256SUMS-amd64.txt` / `SHA256SUMS-arm64.txt`.

## v1.1.0 — 2026-12-13

- Vulkan GPU path (Intel/AMD/NVIDIA via bundled ncnn-Vulkan) with
  Auto/GPU/CPU device selector and automatic CPU fallback.

## v1.0.0 — 2026-12-13

- First release: Light / Standard / Max Real-ESRGAN modes, 2x/4x,
  batch, before/after slider, CPU (ONNX Runtime).
