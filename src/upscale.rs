use image::{DynamicImage, GenericImageView, ImageBuffer, Rgba};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Mode {
    Light,
    Standard,
    Max,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Mode::Light => "Light",
            Mode::Standard => "Standard",
            Mode::Max => "Max",
        }
    }
    pub fn blurb(self) -> &'static str {
        match self {
            Mode::Light => "For old computers. Small Real-ESRGAN general-x4v3 model, low RAM. GPU if available, else CPU.",
            Mode::Standard => "Everyday quality. Real-ESRGAN x4plus. Fast on a Vulkan GPU, works on CPU too.",
            Mode::Max => "Highest quality. x4plus + 4-way test-time augmentation. GPU recommended — very slow on CPU.",
        }
    }
    /// ncnn model name for the Vulkan GPU path (models-ncnn/<name>.param/.bin).
    pub fn ncnn_model_name(self) -> &'static str {
        match self {
            Mode::Light => "realesr-general-x4v3",
            Mode::Standard | Mode::Max => "realesrgan-x4plus",
        }
    }
    pub fn model_file(self) -> &'static str {
        match self {
            Mode::Light => "realesr-general-x4v3.onnx",
            Mode::Standard | Mode::Max => "realesrgan-x4plus-fp16.onnx",
        }
    }
    fn core_tile(self) -> u32 {
        match self {
            Mode::Light => 256,
            Mode::Standard | Mode::Max => 128,
        }
    }
    fn halo(self) -> u32 {
        match self {
            Mode::Light => 12,
            Mode::Standard => 16,
            Mode::Max => 32,
        }
    }
    fn tta_passes(self) -> usize {
        match self {
            Mode::Max => 4,
            _ => 1,
        }
    }
    pub fn parse(s: &str) -> Option<Mode> {
        match s.to_ascii_lowercase().as_str() {
            "light" => Some(Mode::Light),
            "standard" => Some(Mode::Standard),
            "max" => Some(Mode::Max),
            _ => None,
        }
    }
}

pub fn find_models_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("UPSCALELAB_MODELS") {
        candidates.push(PathBuf::from(d));
    }
    if let Ok(appdir) = std::env::var("APPDIR") {
        candidates.push(PathBuf::from(appdir).join("usr/share/upscalelab/models"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models"));
            candidates.push(dir.join("../share/upscalelab/models"));
            candidates.push(dir.join("../models"));
        }
    }
    candidates.push(PathBuf::from("models"));
    candidates.push(PathBuf::from("/usr/share/upscalelab/models"));
    candidates
        .into_iter()
        .find(|d| d.join(Mode::Light.model_file()).exists())
}

/// Which device the user wants inference on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Default)]
pub enum DevicePref {
    /// GPU if a Vulkan device is detected, CPU otherwise (and on GPU failure).
    #[default]
    Auto,
    /// Try the Vulkan GPU even if detection found nothing; CPU fallback on failure.
    Gpu,
    /// Never touch the GPU — the exact v1.0.0 CPU path.
    Cpu,
}

impl DevicePref {
    pub fn label(self) -> &'static str {
        match self {
            DevicePref::Auto => "Auto",
            DevicePref::Gpu => "GPU",
            DevicePref::Cpu => "CPU",
        }
    }
    pub fn parse(s: &str) -> Option<DevicePref> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(DevicePref::Auto),
            "gpu" => Some(DevicePref::Gpu),
            "cpu" => Some(DevicePref::Cpu),
            _ => None,
        }
    }
}

/// What actually ran, for honest status reporting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendUsed {
    Cpu,
    Gpu(String),
    /// GPU was attempted, failed, and the image was redone on CPU.
    GpuFellBackToCpu(String),
}

impl BackendUsed {
    pub fn describe(&self) -> String {
        match self {
            BackendUsed::Cpu => "CPU".to_string(),
            BackendUsed::Gpu(name) => format!("GPU ({name})"),
            BackendUsed::GpuFellBackToCpu(reason) => {
                format!("CPU (GPU failed: {reason})")
            }
        }
    }
}

pub fn vendor_name(vendor_id: &str) -> Option<&'static str> {
    match vendor_id.trim().to_ascii_lowercase().as_str() {
        "0x10de" => Some("NVIDIA"),
        "0x1002" => Some("AMD"),
        "0x8086" => Some("Intel"),
        _ => None,
    }
}

/// Detect a plausible Vulkan GPU from sysfs DRM cards + Vulkan ICDs.
/// This is a hint, not proof: very old Intel graphics (e.g. GMA-era, as in a
/// Pentium P6200 laptop) show up in sysfs but have no Vulkan support, so the
/// GPU attempt can still fail at runtime — callers must fall back to CPU.
pub fn detect_gpu() -> Option<String> {
    detect_gpu_in(
        Path::new("/sys/class/drm"),
        &[
            Path::new("/usr/share/vulkan/icd.d"),
            Path::new("/etc/vulkan/icd.d"),
        ],
    )
}

pub fn detect_gpu_in(drm_dir: &Path, icd_dirs: &[&Path]) -> Option<String> {
    // No Vulkan ICD installed => no Vulkan device can be created.
    let has_icd = icd_dirs.iter().any(|d| {
        std::fs::read_dir(d)
            .map(|mut e| {
                e.any(|f| {
                    f.map(|f| f.file_name().to_string_lossy().ends_with(".json"))
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false)
    });
    if !has_icd {
        return None;
    }
    let entries = std::fs::read_dir(drm_dir).ok()?;
    let mut names: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        // card0, card1, … but not card0-DP-1 connector entries.
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        if let Ok(vendor) = std::fs::read_to_string(entry.path().join("device/vendor")) {
            if let Some(v) = vendor_name(&vendor) {
                names.push(v.to_string());
            }
        }
    }
    names.sort();
    names.dedup();
    // Prefer discrete vendors over integrated when both exist.
    for pref in ["NVIDIA", "AMD", "Intel"] {
        if names.iter().any(|n| n == pref) {
            return Some(format!("{pref} Vulkan"));
        }
    }
    None
}

/// Bundled GPU engine + ncnn models.
pub struct GpuAssets {
    pub binary: PathBuf,
    pub models_dir: PathBuf,
}

pub fn find_gpu_assets() -> Option<GpuAssets> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("UPSCALELAB_GPU_DIR") {
        roots.push(PathBuf::from(d));
    }
    if let Ok(appdir) = std::env::var("APPDIR") {
        roots.push(PathBuf::from(appdir).join("usr"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // Installed: /usr/lib/upscalelab/upscalelab (+ gpu/ beside it,
            // models in /usr/share/upscalelab/models-ncnn)
            roots.push(dir.to_path_buf());
            roots.push(dir.join(".."));
            // Dev tree: target/release/upscalelab -> repo root has vendor/gpu
            roots.push(dir.join("../.."));
        }
    }
    roots.push(PathBuf::from("/usr"));
    roots.push(PathBuf::from("."));
    for root in roots {
        let binary_candidates = [
            root.join("gpu/realesrgan-ncnn-vulkan"),
            root.join("lib/upscalelab/gpu/realesrgan-ncnn-vulkan"),
            root.join("vendor/gpu/realesrgan-ncnn-vulkan"),
        ];
        let model_candidates = [
            root.join("models-ncnn"),
            root.join("share/upscalelab/models-ncnn"),
            root.join("../share/upscalelab/models-ncnn"),
        ];
        if let Some(binary) = binary_candidates.iter().find(|p| p.exists()) {
            if let Some(models_dir) = model_candidates
                .iter()
                .find(|p| p.join("realesrgan-x4plus.bin").exists())
            {
                return Some(GpuAssets {
                    binary: binary.clone(),
                    models_dir: models_dir.clone(),
                });
            }
        }
    }
    None
}

/// Pure decision: should we attempt the GPU at all?
pub fn should_try_gpu(pref: DevicePref, detected: Option<&str>, assets: bool) -> bool {
    if !assets {
        return false;
    }
    match pref {
        DevicePref::Cpu => false,
        DevicePref::Gpu => true,
        DevicePref::Auto => detected.is_some(),
    }
}

pub struct Progress {
    pub tiles_done: usize,
    pub tiles_total: usize,
    pub elapsed_secs: f64,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        if self.tiles_total == 0 {
            0.0
        } else {
            self.tiles_done as f32 / self.tiles_total as f32
        }
    }
    pub fn eta_secs(&self) -> Option<f64> {
        if self.tiles_done == 0 || self.tiles_done >= self.tiles_total {
            None
        } else {
            Some(
                self.elapsed_secs / self.tiles_done as f64
                    * (self.tiles_total - self.tiles_done) as f64,
            )
        }
    }
}

/// Upscale `input` by 4x with the mode's model, then optionally downscale to 2x.
/// Returns an RGBA image plus which backend actually ran. Alpha (if any) is
/// upscaled with Lanczos and recombined. GPU (Vulkan/ncnn) is attempted per
/// `device`; any GPU failure falls back to the CPU (ONNX) path.
pub fn upscale_image(
    input: &DynamicImage,
    mode: Mode,
    scale: u32,
    models_dir: &Path,
    device: DevicePref,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(Progress),
) -> Result<(DynamicImage, BackendUsed), String> {
    let detected = detect_gpu();
    let assets = find_gpu_assets();
    if should_try_gpu(device, detected.as_deref(), assets.is_some()) {
        let assets = assets.unwrap();
        let gpu_name = detected.clone().unwrap_or_else(|| "Vulkan".to_string());
        match upscale_gpu_ncnn(input, mode, scale, &assets, cancel, &mut on_progress) {
            Ok(img) => return Ok((img, BackendUsed::Gpu(gpu_name))),
            Err(e) if e == "Cancelled" => return Err(e),
            Err(reason) => {
                // Redo on CPU. Reset progress so the bar doesn't lie.
                on_progress(Progress {
                    tiles_done: 0,
                    tiles_total: 1,
                    elapsed_secs: 0.0,
                });
                let img = upscale_cpu(input, mode, scale, models_dir, cancel, on_progress)?;
                return Ok((img, BackendUsed::GpuFellBackToCpu(reason)));
            }
        }
    }
    let img = upscale_cpu(input, mode, scale, models_dir, cancel, on_progress)?;
    Ok((img, BackendUsed::Cpu))
}

/// GPU path: bundled realesrgan-ncnn-vulkan sidecar (Intel/AMD/NVIDIA Vulkan).
/// The sidecar exits 0 even when no GPU exists, so success is judged by the
/// output file existing with the right dimensions, not the exit code.
fn upscale_gpu_ncnn(
    input: &DynamicImage,
    mode: Mode,
    scale: u32,
    assets: &GpuAssets,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(Progress),
) -> Result<DynamicImage, String> {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let started = Instant::now();
    let (w, h) = input.dimensions();
    let model = mode.ncnn_model_name();
    if !assets.models_dir.join(format!("{model}.bin")).exists() {
        return Err(format!("GPU model missing: {model}"));
    }
    let tmp = std::env::temp_dir().join(format!(
        "upscalelab-gpu-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let cleanup = |tmp: &Path| {
        let _ = std::fs::remove_dir_all(tmp);
    };
    let in_path = tmp.join("in.png");
    let out_path = tmp.join("out.png");
    // RGB only into the GPU; alpha is recombined below like the CPU path.
    if let Err(e) = input.to_rgb8().save(&in_path) {
        cleanup(&tmp);
        return Err(format!("GPU temp input failed: {e}"));
    }

    let mut cmd = Command::new(&assets.binary);
    cmd.arg("-i")
        .arg(&in_path)
        .arg("-o")
        .arg(&out_path)
        .arg("-s")
        .arg("4")
        .arg("-m")
        .arg(&assets.models_dir)
        .arg("-n")
        .arg(model)
        .arg("-f")
        .arg("png")
        .arg("-v")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if mode == Mode::Max {
        cmd.arg("-x"); // TTA, same idea as CPU Max
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            cleanup(&tmp);
            // e.g. libvulkan.so.1 missing on a CPU-only install
            return Err(format!("GPU engine could not start: {e}"));
        }
    };
    // Drain stderr on a thread, forwarding %-progress if the engine emits it.
    let stderr = child.stderr.take();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    if let Some(stderr) = stderr {
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let _ = tx.send(line);
            }
        });
    }
    let mut log_tail: Vec<String> = Vec::new();
    let status = loop {
        while let Ok(line) = rx.try_recv() {
            if let Some(pct) = parse_percent(&line) {
                on_progress(Progress {
                    tiles_done: pct as usize,
                    tiles_total: 100,
                    elapsed_secs: started.elapsed().as_secs_f64(),
                });
            }
            log_tail.push(line);
            if log_tail.len() > 8 {
                log_tail.remove(0);
            }
        }
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => {
                if cancel.load(Ordering::Relaxed) {
                    let _ = child.kill();
                    let _ = child.wait();
                    cleanup(&tmp);
                    return Err("Cancelled".to_string());
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            Err(e) => {
                cleanup(&tmp);
                return Err(format!("GPU engine wait failed: {e}"));
            }
        }
    };
    while let Ok(line) = rx.try_recv() {
        log_tail.push(line);
    }
    if !out_path.exists() {
        cleanup(&tmp);
        let hint = log_tail
            .iter()
            .rev()
            .find(|l| {
                let l = l.to_ascii_lowercase();
                l.contains("invalid gpu") || l.contains("vkcreate") || l.contains("failed")
            })
            .cloned()
            .unwrap_or_else(|| format!("exit {status}, no output"));
        return Err(format!("no usable Vulkan GPU ({hint})"));
    }
    let up = match image::open(&out_path) {
        Ok(img) => img,
        Err(e) => {
            cleanup(&tmp);
            return Err(format!("GPU output unreadable: {e}"));
        }
    };
    cleanup(&tmp);
    if up.dimensions() != (w * 4, h * 4) {
        return Err(format!(
            "GPU output was {}x{}, expected {}x{}",
            up.width(),
            up.height(),
            w * 4,
            h * 4
        ));
    }
    // Recombine alpha (Lanczos) exactly like the CPU path.
    let mut rgba = up.to_rgba8();
    if input.color().has_alpha() {
        let a = input.to_rgba8();
        let mut alpha_img: ImageBuffer<image::Luma<u8>, Vec<u8>> = ImageBuffer::new(w, h);
        for (x, y, p) in a.enumerate_pixels() {
            alpha_img.put_pixel(x, y, image::Luma([p[3]]));
        }
        let alpha = image::imageops::resize(
            &alpha_img,
            w * 4,
            h * 4,
            image::imageops::FilterType::Lanczos3,
        );
        for (x, y, p) in rgba.enumerate_pixels_mut() {
            p[3] = alpha.get_pixel(x, y)[0];
        }
    }
    let mut result = DynamicImage::ImageRgba8(rgba);
    if scale == 2 {
        result = result.resize_exact(w * 2, h * 2, image::imageops::FilterType::Lanczos3);
    }
    on_progress(Progress {
        tiles_done: 100,
        tiles_total: 100,
        elapsed_secs: started.elapsed().as_secs_f64(),
    });
    Ok(result)
}

fn parse_percent(line: &str) -> Option<f32> {
    let idx = line.find('%')?;
    let start = line[..idx]
        .rfind(|c: char| !(c.is_ascii_digit() || c == '.'))
        .map(|i| i + 1)
        .unwrap_or(0);
    line[start..idx]
        .parse::<f32>()
        .ok()
        .filter(|p| (0.0..=100.0).contains(p))
}

fn upscale_cpu(
    input: &DynamicImage,
    mode: Mode,
    scale: u32,
    models_dir: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(Progress),
) -> Result<DynamicImage, String> {
    let started = Instant::now();
    let model_path = models_dir.join(mode.model_file());
    if !model_path.exists() {
        return Err(format!(
            "Model file missing: {} (looked in {})",
            mode.model_file(),
            models_dir.display()
        ));
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(4);
    let mut session = Session::builder()
        .map_err(|e| e.to_string())?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| e.to_string())?
        .with_intra_threads(threads)
        .map_err(|e| e.to_string())?
        .with_inter_threads(1)
        .map_err(|e| e.to_string())?
        .commit_from_file(&model_path)
        .map_err(|e| format!("Could not load model {}: {e}", model_path.display()))?;

    let (w, h) = input.dimensions();
    let rgb = input.to_rgb8();
    let core = mode.core_tile();
    let halo = mode.halo();
    let tiles_x = w.div_ceil(core);
    let tiles_y = h.div_ceil(core);
    let tiles_total = (tiles_x * tiles_y) as usize * mode.tta_passes();
    let mut tiles_done = 0usize;

    // f32 accumulator for TTA averaging, 4x output size.
    let ow = w * 4;
    let oh = h * 4;
    let mut acc = vec![0f32; (ow as usize) * (oh as usize) * 3];

    for pass in 0..mode.tta_passes() {
        let flip_x = pass & 1 == 1;
        let flip_y = pass & 2 == 2;
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".to_string());
                }
                let cx0 = tx * core;
                let cy0 = ty * core;
                let cx1 = (cx0 + core).min(w);
                let cy1 = (cy0 + core).min(h);
                // Input tile including halo, edge-clamped.
                let ix0 = cx0.saturating_sub(halo);
                let iy0 = cy0.saturating_sub(halo);
                let ix1 = (cx1 + halo).min(w);
                let iy1 = (cy1 + halo).min(h);
                let tw = ix1 - ix0;
                let th = iy1 - iy0;

                let mut data = vec![0f32; 3 * (tw as usize) * (th as usize)];
                for y in 0..th {
                    for x in 0..tw {
                        let sx = if flip_x { ix1 - 1 - x } else { ix0 + x };
                        let sy = if flip_y { iy1 - 1 - y } else { iy0 + y };
                        let p = rgb.get_pixel(sx, sy);
                        let idx = (y as usize) * (tw as usize) + (x as usize);
                        data[idx] = p[0] as f32 / 255.0;
                        data[(tw as usize) * (th as usize) + idx] = p[1] as f32 / 255.0;
                        data[2 * (tw as usize) * (th as usize) + idx] = p[2] as f32 / 255.0;
                    }
                }
                let tensor = Tensor::from_array((
                    [1usize, 3, th as usize, tw as usize],
                    data.into_boxed_slice(),
                ))
                .map_err(|e| e.to_string())?;
                let outputs = session
                    .run(ort::inputs![tensor])
                    .map_err(|e| format!("Inference failed: {e}"))?;
                let (_shape, out) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                let otw = (tw * 4) as usize;
                let oth = (th * 4) as usize;
                if out.len() < 3 * otw * oth {
                    return Err(format!(
                        "Model returned {} values, expected {}",
                        out.len(),
                        3 * otw * oth
                    ));
                }
                // Crop the halo back off and accumulate.
                let crop_x = ((cx0 - ix0) * 4) as usize;
                let crop_y = ((cy0 - iy0) * 4) as usize;
                let core_w = ((cx1 - cx0) * 4) as usize;
                let core_h = ((cy1 - cy0) * 4) as usize;
                for y in 0..core_h {
                    for x in 0..core_w {
                        // Position in the (possibly flipped) tile output.
                        let ox = if flip_x {
                            otw - 1 - (crop_x + x)
                        } else {
                            crop_x + x
                        };
                        let oy = if flip_y {
                            oth - 1 - (crop_y + y)
                        } else {
                            crop_y + y
                        };
                        let src = oy * otw + ox;
                        let dst =
                            ((cy0 as usize * 4 + y) * ow as usize + (cx0 as usize * 4 + x)) * 3;
                        acc[dst] += out[src];
                        acc[dst + 1] += out[otw * oth + src];
                        acc[dst + 2] += out[2 * otw * oth + src];
                    }
                }
                tiles_done += 1;
                on_progress(Progress {
                    tiles_done,
                    tiles_total,
                    elapsed_secs: started.elapsed().as_secs_f64(),
                });
            }
        }
    }

    let passes = mode.tta_passes() as f32;
    let mut out_img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(ow, oh);
    // Alpha: Lanczos-upscale the original alpha channel if present.
    let alpha = if input.color().has_alpha() {
        let a = input.to_rgba8();
        let mut alpha_img: ImageBuffer<image::Luma<u8>, Vec<u8>> = ImageBuffer::new(w, h);
        for (x, y, p) in a.enumerate_pixels() {
            alpha_img.put_pixel(x, y, image::Luma([p[3]]));
        }
        Some(image::imageops::resize(
            &alpha_img,
            ow,
            oh,
            image::imageops::FilterType::Lanczos3,
        ))
    } else {
        None
    };
    for y in 0..oh {
        for x in 0..ow {
            let i = ((y as usize) * (ow as usize) + (x as usize)) * 3;
            let r = (acc[i] / passes).clamp(0.0, 1.0);
            let g = (acc[i + 1] / passes).clamp(0.0, 1.0);
            let b = (acc[i + 2] / passes).clamp(0.0, 1.0);
            let a = alpha
                .as_ref()
                .map(|im| im.get_pixel(x, y)[0])
                .unwrap_or(255);
            out_img.put_pixel(
                x,
                y,
                Rgba([
                    (r * 255.0).round() as u8,
                    (g * 255.0).round() as u8,
                    (b * 255.0).round() as u8,
                    a,
                ]),
            );
        }
    }
    let mut result = DynamicImage::ImageRgba8(out_img);
    if scale == 2 {
        result = result.resize_exact(w * 2, h * 2, image::imageops::FilterType::Lanczos3);
    }
    Ok(result)
}

pub fn save_image(img: &DynamicImage, path: &Path, format: &str) -> Result<(), String> {
    match format {
        "jpg" | "jpeg" => {
            let rgb = img.to_rgb8();
            let mut buf =
                std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 92);
            enc.encode_image(&rgb).map_err(|e| e.to_string())
        }
        "webp" => img
            .save_with_format(path, image::ImageFormat::WebP)
            .map_err(|e| e.to_string()),
        _ => img
            .save_with_format(path, image::ImageFormat::Png)
            .map_err(|e| e.to_string()),
    }
}

pub fn output_path(input: &Path, out_dir: Option<&Path>, scale: u32, format: &str) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "image".to_string());
    let dir = out_dir
        .map(|d| d.to_path_buf())
        .or_else(|| input.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let ext = if format == "jpeg" { "jpg" } else { format };
    let mut candidate = dir.join(format!("{stem}_upscaled_{scale}x.{ext}"));
    let mut n = 1;
    while candidate.exists() {
        candidate = dir.join(format!("{stem}_upscaled_{scale}x_{n}.{ext}"));
        n += 1;
    }
    candidate
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parse_and_files() {
        assert_eq!(Mode::parse("LIGHT"), Some(Mode::Light));
        assert_eq!(Mode::parse("max"), Some(Mode::Max));
        assert_eq!(Mode::parse("nope"), None);
        assert!(Mode::Light.model_file().ends_with(".onnx"));
    }

    #[test]
    fn output_path_names() {
        let p = output_path(Path::new("/tmp/photo.png"), None, 4, "jpg");
        assert_eq!(p, PathBuf::from("/tmp/photo_upscaled_4x.jpg"));
    }

    #[test]
    fn device_parse_and_selection() {
        assert_eq!(DevicePref::parse("GPU"), Some(DevicePref::Gpu));
        assert_eq!(DevicePref::parse("cpu"), Some(DevicePref::Cpu));
        assert_eq!(DevicePref::parse("auto"), Some(DevicePref::Auto));
        assert_eq!(DevicePref::parse("tpu"), None);
        // CPU pref never tries GPU; Auto needs detection; GPU forces attempt.
        assert!(!should_try_gpu(
            DevicePref::Cpu,
            Some("NVIDIA Vulkan"),
            true
        ));
        assert!(should_try_gpu(DevicePref::Auto, Some("Intel Vulkan"), true));
        assert!(!should_try_gpu(DevicePref::Auto, None, true));
        assert!(should_try_gpu(DevicePref::Gpu, None, true));
        // No bundled assets => never, whatever the pref.
        assert!(!should_try_gpu(DevicePref::Gpu, Some("AMD Vulkan"), false));
        assert_eq!(vendor_name("0x10de"), Some("NVIDIA"));
        assert_eq!(vendor_name("0x8086\n"), Some("Intel"));
        assert_eq!(vendor_name("0x1234"), None);
    }

    #[test]
    fn gpu_detection_fake_sysfs() {
        let base = std::env::temp_dir().join(format!("upscalelab-test-{}", std::process::id()));
        let drm = base.join("drm");
        let icd = base.join("icd.d");
        std::fs::create_dir_all(drm.join("card0/device")).unwrap();
        std::fs::create_dir_all(drm.join("card1/device")).unwrap();
        std::fs::create_dir_all(drm.join("card0-DP-1/device")).unwrap();
        std::fs::create_dir_all(&icd).unwrap();
        std::fs::write(drm.join("card0/device/vendor"), "0x8086\n").unwrap();
        std::fs::write(drm.join("card1/device/vendor"), "0x10de\n").unwrap();
        std::fs::write(drm.join("card0-DP-1/device/vendor"), "0x1002\n").unwrap();
        // No ICD => no Vulkan, even with GPUs in sysfs.
        assert_eq!(detect_gpu_in(&drm, &[&icd]), None);
        std::fs::write(icd.join("nvidia_icd.json"), "{}").unwrap();
        // Discrete NVIDIA preferred over Intel; connector entry ignored.
        assert_eq!(
            detect_gpu_in(&drm, &[&icd]).as_deref(),
            Some("NVIDIA Vulkan")
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn percent_parse() {
        assert_eq!(parse_percent("  42.5%"), Some(42.5));
        assert_eq!(parse_percent("tile 3/10 done"), None);
        assert_eq!(parse_percent("100%"), Some(100.0));
    }

    #[test]
    fn progress_eta() {
        let p = Progress {
            tiles_done: 5,
            tiles_total: 10,
            elapsed_secs: 10.0,
        };
        assert_eq!(p.fraction(), 0.5);
        assert_eq!(p.eta_secs(), Some(10.0));
    }
}
