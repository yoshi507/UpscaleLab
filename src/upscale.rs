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
            Mode::Light => "For old computers. Small Real-ESRGAN general-x4v3 model, CPU only, low RAM.",
            Mode::Standard => "Everyday quality. Real-ESRGAN x4plus, CPU (no Vulkan GPU needed).",
            Mode::Max => "Highest quality. x4plus + 4-way test-time augmentation. Very slow on CPU — expect minutes per image.",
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
            Some(self.elapsed_secs / self.tiles_done as f64 * (self.tiles_total - self.tiles_done) as f64)
        }
    }
}

/// Upscale `input` by 4x with the mode's model, then optionally downscale to 2x.
/// Returns an RGBA image. Alpha (if any) is upscaled with Lanczos and recombined.
pub fn upscale_image(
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
                        let dst = ((cy0 as usize * 4 + y) * ow as usize + (cx0 as usize * 4 + x)) * 3;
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
        Some(
            image::imageops::resize(&alpha_img, ow, oh, image::imageops::FilterType::Lanczos3),
        )
    } else {
        None
    };
    for y in 0..oh {
        for x in 0..ow {
            let i = ((y as usize) * (ow as usize) + (x as usize)) * 3;
            let r = (acc[i] / passes).clamp(0.0, 1.0);
            let g = (acc[i + 1] / passes).clamp(0.0, 1.0);
            let b = (acc[i + 2] / passes).clamp(0.0, 1.0);
            let a = alpha.as_ref().map(|im| im.get_pixel(x, y)[0]).unwrap_or(255);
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
            let mut buf = std::io::BufWriter::new(
                std::fs::File::create(path).map_err(|e| e.to_string())?,
            );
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
    fn progress_eta() {
        let p = Progress { tiles_done: 5, tiles_total: 10, elapsed_secs: 10.0 };
        assert_eq!(p.fraction(), 0.5);
        assert_eq!(p.eta_secs(), Some(10.0));
    }
}
