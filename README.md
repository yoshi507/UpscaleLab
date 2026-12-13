# UpscaleLab

![UpscaleLab icon](assets/icon-256.png)

A lightweight **Rust** AI image upscaler for Linux. No Electron, no Vulkan GPU
required — it runs on the CPU, including old computers.

## Modes

| Mode | Model | For |
|---|---|---|
| **Light** | Real-ESRGAN general-x4v3 (4.7 MB) | Old computers. CPU-only, tiled, low RAM. |
| **Standard** | Real-ESRGAN x4plus (fp16, 33 MB) | Everyday quality. CPU, no GPU needed. |
| **Max** | x4plus + 4-way test-time augmentation, bigger overlap | Highest quality. Very slow on CPU — minutes per image. |

All modes upscale 4x natively; 2x runs 4x then downscales with Lanczos for
extra quality. Alpha channels are preserved.

## Features

- Drag & drop images or folders, file/folder pickers, batch queue
- Before/after comparison slider
- 2x / 4x, PNG / JPG / WebP output
- Progress with honest ETA, cancel between tiles
- Settings persist (`~/.config/upscalelab/settings.json`)
- CLI too: `upscalelab upscale in.png out.png --mode light --scale 4`
- Models bundled — works offline

## Install (Linux x64)

Download from [Releases](https://github.com/yoshi507/UpscaleLab/releases):

```bash
# .deb (Debian/Ubuntu/Mint)
sudo apt install ./upscalelab_1.0.0_amd64.deb

# or AppImage
chmod +x UpscaleLab-1.0.0-x86_64.AppImage
./UpscaleLab-1.0.0-x86_64.AppImage
```

## How fast is it?

Measured in a 4-thread VM, 128×128 → 512×512: Light ~1s, Standard ~14s,
Max (2x) ~53s. A 1024×1024 photo has 64 Standard tiles, so expect roughly
15 minutes on that VM and longer on a 2-core Pentium — Light mode exists for
exactly that machine. There is no GPU path in v1.0.0; Standard/Max are CPU.

## Build from source

```bash
./scripts/fetch-models.sh   # Real-ESRGAN ONNX models, SHA-256 verified
./scripts/fetch-ort.sh      # official ONNX Runtime 1.22.0, SHA-256 verified
export ORT_LIB_LOCATION="$PWD/vendor/onnxruntime/lib"
export ORT_PREFER_DYNAMIC_LINK=1
cargo build --release
./packaging/build_deb.sh        # dist/upscalelab_<version>_amd64.deb
./packaging/build_appimage.sh   # dist/UpscaleLab-<version>-x86_64.AppImage
```

## Licences

App code: MIT. Bundled Real-ESRGAN model weights: BSD-3-Clause
(© 2021 Xintao Wang) — see [NOTICE](NOTICE). No non-commercial community
models are used. Inference: ONNX Runtime (MIT) via the `ort` crate.
UI: egui/eframe.
