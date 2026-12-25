# UpscaleLab

![UpscaleLab icon](assets/icon-256.png)

A lightweight **Rust** AI image upscaler for Linux. No Electron. Uses a
Vulkan GPU (Intel/AMD/NVIDIA) when one is available and falls back to CPU
automatically — including old computers with no usable GPU.

## Modes

| Mode | Model | For |
|---|---|---|
| **Light** | Real-ESRGAN general-x4v3 | Old computers. Tiled, low RAM, CPU or GPU. |
| **Standard** | Real-ESRGAN x4plus | Everyday quality. Fast on GPU, works on CPU. |
| **Max** | x4plus + 4-way test-time augmentation | Highest quality. GPU recommended; very slow on CPU. |

All modes upscale 4x natively; 2x runs 4x then downscales with Lanczos for
extra quality. Alpha channels are preserved.

## Features

- Drag & drop images or folders, file/folder pickers, batch queue
- Before/after comparison slider
- 2x / 4x, PNG / JPG / WebP output
- Progress with honest ETA, cancel between tiles
- Settings persist (`~/.config/upscalelab/settings.json`)
- **Device selector: Auto / GPU / CPU** — Auto detects a Vulkan GPU and
  falls back to CPU if GPU inference fails for any reason. The status line
  always says which backend actually ran.
- CLI too: `upscalelab upscale in.png out.png --mode light --scale 4 --device auto`
  and `upscalelab --gpu-info` to see what was detected
- Models bundled — works offline

## Install (Linux x86_64 and arm64)

Download from [Releases](https://github.com/yoshi507/UpscaleLab/releases):

```bash
# x86_64 .deb (Debian/Ubuntu/Mint)
sudo apt install ./upscalelab_1.1.1_amd64.deb

# or x86_64 AppImage
chmod +x UpscaleLab-1.1.1-x86_64.AppImage
./UpscaleLab-1.1.1-x86_64.AppImage

# Raspberry Pi 3/4/5 (64-bit Raspberry Pi OS) arm64 .deb
curl -LO https://github.com/yoshi507/UpscaleLab/releases/download/v1.1.1/upscalelab_1.1.1_arm64.deb
sudo apt install ./upscalelab_1.1.1_arm64.deb
upscalelab

# or arm64 AppImage
chmod +x UpscaleLab-1.1.1-aarch64.AppImage
./UpscaleLab-1.1.1-aarch64.AppImage
```

arm64 note: the arm64 build runs the CPU (ONNX Runtime aarch64) path.
The bundled ncnn-Vulkan GPU engine is only published upstream as an
x86_64 binary, so there is no GPU sidecar on arm64 yet — Auto/GPU
selection falls back to CPU and the status line says so. Light mode is
the sensible mode on a Pi; Standard/Max on CPU will be slow.

## How fast is it?

CPU, measured in a 4-thread VM, 128×128 → 512×512: Light ~1s, Standard
~14s, Max (2x) ~53s. A 1024×1024 photo has 64 Standard tiles, so expect
roughly 15 minutes on that VM and longer on a 2-core Pentium — Light mode
exists for exactly that machine.

GPU (v1.1.0+): inference runs through the bundled Real-ESRGAN
ncnn-Vulkan engine on any Vulkan GPU (Intel/AMD/NVIDIA integrated or
discrete). Why not ONNX Runtime GPU? ORT 1.22's Linux GPU build is a
227 MB CUDA-only tarball needing system CUDA/cuDNN, and its WebGPU
provider isn't in the native Linux build. ncnn-Vulkan is a 10 MB binary
needing only the system Vulkan loader (`libvulkan1`, pulled in by the
.deb; bundled in the AppImage). Very old integrated graphics (pre-Vulkan,
e.g. GMA-era) can't use it — Auto detects that at runtime and uses CPU.

## Build from source

```bash
./scripts/fetch-models.sh   # Real-ESRGAN ONNX models, SHA-256 verified
./scripts/fetch-ort.sh      # official ONNX Runtime 1.22.0, SHA-256 verified
./scripts/fetch-gpu.sh      # ncnn-Vulkan GPU engine + models, SHA-256 verified
export ORT_LIB_LOCATION="$PWD/vendor/onnxruntime/lib"
export ORT_PREFER_DYNAMIC_LINK=1
cargo build --release
./packaging/build_deb.sh        # dist/upscalelab_<version>_<arch>.deb
./packaging/build_appimage.sh   # dist/UpscaleLab-<version>-<arch>.AppImage
```

## Licences

App code: MIT. Bundled Real-ESRGAN model weights: BSD-3-Clause
(© 2021 Xintao Wang) — see [NOTICE](NOTICE). No non-commercial community
models are used. Inference: ONNX Runtime (MIT) via the `ort` crate on CPU;
Real-ESRGAN ncnn-Vulkan + ncnn (BSD-3-Clause) on GPU — see NOTICE.
UI: egui/eframe.
