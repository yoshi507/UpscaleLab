mod upscale;

use eframe::egui;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use upscale::{DevicePref, Mode};

#[derive(Clone, Serialize, Deserialize)]
struct Settings {
    mode: Mode,
    #[serde(default)]
    device: DevicePref,
    scale: u32,
    format: String,
    out_dir: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            mode: Mode::Light,
            device: DevicePref::Auto,
            scale: 4,
            format: "png".to_string(),
            out_dir: None,
        }
    }
}

fn settings_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".config/upscalelab/settings.json"))
}

fn load_settings() -> Settings {
    settings_path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_settings(s: &Settings) {
    if let Some(p) = settings_path() {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(json) = serde_json::to_string_pretty(s) {
            let _ = std::fs::write(p, json);
        }
    }
}

enum JobMsg {
    Progress {
        file: String,
        fraction: f32,
        eta_secs: Option<f64>,
    },
    Done {
        input: PathBuf,
        output: PathBuf,
        secs: f64,
        backend: String,
    },
    Failed {
        input: PathBuf,
        error: String,
    },
    AllDone,
}

struct App {
    settings: Settings,
    queue: Vec<PathBuf>,
    status: String,
    running: bool,
    cancel: Arc<AtomicBool>,
    rx: Option<mpsc::Receiver<JobMsg>>,
    progress_fraction: f32,
    progress_label: String,
    before_tex: Option<egui::TextureHandle>,
    after_tex: Option<egui::TextureHandle>,
    before_size: [u32; 2],
    after_size: [u32; 2],
    compare: f32,
    last_output: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    gpu_detected: Option<String>,
}

impl App {
    fn new() -> Self {
        App {
            settings: load_settings(),
            queue: Vec::new(),
            status: "Drop images here, or pick files / a folder.".to_string(),
            running: false,
            cancel: Arc::new(AtomicBool::new(false)),
            rx: None,
            progress_fraction: 0.0,
            progress_label: String::new(),
            before_tex: None,
            after_tex: None,
            before_size: [0, 0],
            after_size: [0, 0],
            compare: 0.5,
            last_output: None,
            models_dir: upscale::find_models_dir(),
            gpu_detected: upscale::detect_gpu(),
        }
    }

    fn add_files(&mut self, files: Vec<PathBuf>) {
        let mut added = 0;
        for f in files {
            let ext = f
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if ["png", "jpg", "jpeg", "webp", "bmp", "gif"].contains(&ext.as_str())
                && !self.queue.contains(&f)
            {
                self.queue.push(f);
                added += 1;
            }
        }
        if added > 0 {
            self.status = format!("{} image(s) queued.", self.queue.len());
            if let Some(first) = self.queue.first().cloned() {
                self.load_before(&first);
            }
        }
    }

    fn load_before(&mut self, path: &PathBuf) {
        // Texture is (re)loaded in update() where we have a Context; store path in status.
        self.status = format!("Ready: {}", path.display());
    }

    fn start_job(&mut self, ctx: &egui::Context) {
        let Some(models_dir) = self.models_dir.clone() else {
            self.status = "Models folder not found. Reinstall UpscaleLab or set UPSCALELAB_MODELS."
                .to_string();
            return;
        };
        if self.queue.is_empty() || self.running {
            return;
        }
        save_settings(&self.settings);
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        let (tx, rx) = mpsc::channel::<JobMsg>();
        self.rx = Some(rx);
        self.running = true;
        self.progress_fraction = 0.0;
        let queue = self.queue.clone();
        let settings = self.settings.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for input in &queue {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let started = std::time::Instant::now();
                let name = input
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                let result = (|| -> Result<(PathBuf, String), String> {
                    let img =
                        image::open(input).map_err(|e| format!("Could not open image: {e}"))?;
                    let tx2 = tx.clone();
                    let ctx2 = ctx.clone();
                    let name2 = name.clone();
                    let (out, backend) = upscale::upscale_image(
                        &img,
                        settings.mode,
                        settings.scale,
                        &models_dir,
                        settings.device,
                        &cancel,
                        move |p| {
                            let _ = tx2.send(JobMsg::Progress {
                                file: name2.clone(),
                                fraction: p.fraction(),
                                eta_secs: p.eta_secs(),
                            });
                            ctx2.request_repaint();
                        },
                    )?;
                    let out_path = upscale::output_path(
                        input,
                        settings.out_dir.as_deref(),
                        settings.scale,
                        &settings.format,
                    );
                    upscale::save_image(&out, &out_path, &settings.format)?;
                    Ok((out_path, backend.describe()))
                })();
                match result {
                    Ok((output, backend)) => {
                        let _ = tx.send(JobMsg::Done {
                            input: input.clone(),
                            output,
                            secs: started.elapsed().as_secs_f64(),
                            backend,
                        });
                    }
                    Err(error) => {
                        let _ = tx.send(JobMsg::Failed {
                            input: input.clone(),
                            error,
                        });
                    }
                }
                ctx.request_repaint();
            }
            let _ = tx.send(JobMsg::AllDone);
            ctx.request_repaint();
        });
    }

    fn poll_messages(&mut self, ctx: &egui::Context) {
        let mut messages = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(m) = rx.try_recv() {
                messages.push(m);
            }
        }
        for m in messages {
            match m {
                JobMsg::Progress {
                    file,
                    fraction,
                    eta_secs,
                } => {
                    self.progress_fraction = fraction;
                    self.progress_label = match eta_secs {
                        Some(eta) => format!(
                            "{file} — {:.0}% · about {} left",
                            fraction * 100.0,
                            fmt_duration(eta)
                        ),
                        None => format!("{file} — {:.0}%", fraction * 100.0),
                    };
                }
                JobMsg::Done {
                    input,
                    output,
                    secs,
                    backend,
                } => {
                    self.status = format!(
                        "Done in {} on {}: {}",
                        fmt_duration(secs),
                        backend,
                        output.display()
                    );
                    self.queue.retain(|p| p != &input);
                    self.last_output = Some(output.clone());
                    self.load_textures(ctx, &input, &output);
                }
                JobMsg::Failed { input, error } => {
                    self.status = format!("Failed {}: {error}", input.display());
                    self.queue.retain(|p| p != &input);
                }
                JobMsg::AllDone => {
                    self.running = false;
                    self.progress_fraction = 0.0;
                    self.progress_label.clear();
                    if self.queue.is_empty() {
                        self.status = format!("All done. {}", self.status);
                    }
                }
            }
        }
    }

    fn load_textures(&mut self, ctx: &egui::Context, before: &PathBuf, after: &PathBuf) {
        if let Ok(img) = image::open(before) {
            self.before_size = [img.width(), img.height()];
            self.before_tex = Some(ctx.load_texture(
                "before",
                to_color_image(&img),
                egui::TextureOptions::LINEAR,
            ));
        }
        if let Ok(img) = image::open(after) {
            self.after_size = [img.width(), img.height()];
            // Downscale preview texture to keep GPU memory sane on old hardware.
            let preview = if img.width() > 1600 || img.height() > 1600 {
                img.thumbnail(1600, 1600)
            } else {
                img
            };
            self.after_tex = Some(ctx.load_texture(
                "after",
                to_color_image(&preview),
                egui::TextureOptions::LINEAR,
            ));
        }
    }
}

fn to_color_image(img: &image::DynamicImage) -> egui::ColorImage {
    let rgba = img.to_rgba8();
    egui::ColorImage::from_rgba_unmultiplied(
        [rgba.width() as usize, rgba.height() as usize],
        rgba.as_raw(),
    )
}

fn fmt_duration(secs: f64) -> String {
    if secs < 90.0 {
        format!("{secs:.0}s")
    } else if secs < 5400.0 {
        format!("{:.1} min", secs / 60.0)
    } else {
        format!("{:.1} hours", secs / 3600.0)
    }
}

impl eframe::App for App {
    fn ui(&mut self, root_ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx_owned = root_ui.ctx().clone();
        let ctx = &ctx_owned;
        self.poll_messages(ctx);

        // Drag and drop
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if !dropped.is_empty() {
            let mut files = Vec::new();
            for p in dropped {
                if p.is_dir() {
                    if let Ok(entries) = std::fs::read_dir(&p) {
                        files.extend(entries.filter_map(|e| e.ok().map(|e| e.path())));
                    }
                } else {
                    files.push(p);
                }
            }
            self.add_files(files);
        }
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());

        let mut visuals = egui::Visuals::dark();
        visuals.window_corner_radius = egui::CornerRadius::same(14);
        visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(10);
        visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(10);
        visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(10);
        visuals.widgets.active.corner_radius = egui::CornerRadius::same(10);
        visuals.selection.bg_fill = egui::Color32::from_rgb(124, 92, 255);
        ctx.set_visuals(visuals);

        egui::Panel::left("controls")
            .exact_size(300.0)
            .show(root_ui, |ui| {
                ui.add_space(10.0);
                ui.heading("UpscaleLab");
                ui.label("AI image upscaler · Rust · GPU + CPU");
                ui.add_space(12.0);

                ui.label(egui::RichText::new("Mode").strong());
                for mode in [Mode::Light, Mode::Standard, Mode::Max] {
                    let selected = self.settings.mode == mode;
                    let frame = egui::Frame::group(ui.style())
                        .fill(if selected {
                            egui::Color32::from_rgba_unmultiplied(124, 92, 255, 60)
                        } else {
                            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 10)
                        })
                        .corner_radius(egui::CornerRadius::same(12));
                    frame.show(ui, |ui| {
                        if ui
                            .selectable_label(selected, egui::RichText::new(mode.label()).strong())
                            .clicked()
                        {
                            self.settings.mode = mode;
                            save_settings(&self.settings);
                        }
                        ui.label(egui::RichText::new(mode.blurb()).small().weak());
                    });
                    ui.add_space(6.0);
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Scale").strong());
                    for s in [2u32, 4] {
                        if ui
                            .selectable_label(self.settings.scale == s, format!("{s}x"))
                            .clicked()
                        {
                            self.settings.scale = s;
                            save_settings(&self.settings);
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Format").strong());
                    for f in ["png", "jpg", "webp"] {
                        if ui
                            .selectable_label(self.settings.format == f, f.to_uppercase())
                            .clicked()
                        {
                            self.settings.format = f.to_string();
                            save_settings(&self.settings);
                        }
                    }
                });

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Device").strong());
                    for d in [DevicePref::Auto, DevicePref::Gpu, DevicePref::Cpu] {
                        if ui
                            .selectable_label(self.settings.device == d, d.label())
                            .clicked()
                        {
                            self.settings.device = d;
                            save_settings(&self.settings);
                        }
                    }
                });
                ui.label(
                    egui::RichText::new(match &self.gpu_detected {
                        Some(name) => format!(
                            "GPU detected: {name}. Auto uses it, falls back to CPU if it fails."
                        ),
                        None => "No Vulkan GPU found — using CPU. Light mode is made for this."
                            .to_string(),
                    })
                    .small()
                    .weak(),
                );

                ui.add_space(12.0);
                if ui.button("📁  Pick images").clicked() {
                    if let Some(files) = rfd::FileDialog::new()
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "gif"])
                        .pick_files()
                    {
                        self.add_files(files);
                    }
                }
                if ui.button("🗂  Pick folder (batch)").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        if let Ok(entries) = std::fs::read_dir(&dir) {
                            self.add_files(
                                entries.filter_map(|e| e.ok().map(|e| e.path())).collect(),
                            );
                        }
                    }
                }
                ui.horizontal(|ui| {
                    if ui.button("Output folder…").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.settings.out_dir = Some(dir);
                            save_settings(&self.settings);
                        }
                    }
                    if self.settings.out_dir.is_some() && ui.button("Same as input").clicked() {
                        self.settings.out_dir = None;
                        save_settings(&self.settings);
                    }
                });
                ui.label(
                    egui::RichText::new(match &self.settings.out_dir {
                        Some(d) => format!("Saving to {}", d.display()),
                        None => "Saving next to each input image".to_string(),
                    })
                    .small()
                    .weak(),
                );

                ui.add_space(14.0);
                if self.running {
                    ui.add(
                        egui::ProgressBar::new(self.progress_fraction)
                            .show_percentage()
                            .animate(true),
                    );
                    ui.label(&self.progress_label);
                    if ui.button("⏹  Cancel").clicked() {
                        self.cancel.store(true, Ordering::Relaxed);
                        self.status = "Cancelling after current tile…".to_string();
                    }
                } else {
                    let label = if self.queue.len() > 1 {
                        format!("✨  Upscale {} images", self.queue.len())
                    } else {
                        "✨  Upscale".to_string()
                    };
                    if ui
                        .add_enabled(!self.queue.is_empty(), egui::Button::new(label))
                        .clicked()
                    {
                        self.start_job(ctx);
                    }
                }

                if !self.queue.is_empty() {
                    ui.add_space(10.0);
                    ui.label(egui::RichText::new("Queue").strong());
                    egui::ScrollArea::vertical()
                        .max_height(140.0)
                        .show(ui, |ui| {
                            let mut remove = None;
                            for (i, p) in self.queue.iter().enumerate() {
                                ui.horizontal(|ui| {
                                    if ui.small_button("✕").clicked() {
                                        remove = Some(i);
                                    }
                                    ui.label(
                                        p.file_name()
                                            .map(|n| n.to_string_lossy().to_string())
                                            .unwrap_or_default(),
                                    );
                                });
                            }
                            if let Some(i) = remove {
                                self.queue.remove(i);
                            }
                        });
                }

                ui.add_space(12.0);
                ui.label(egui::RichText::new(&self.status).small());
                if self.models_dir.is_none() {
                    ui.colored_label(egui::Color32::LIGHT_RED, "⚠ Models folder not found");
                }
            });

        egui::CentralPanel::default().show(root_ui, |ui| {
            if hovering {
                ui.centered_and_justified(|ui| {
                    ui.heading("Drop to add images");
                });
                return;
            }
            if let (Some(before), Some(after)) = (&self.before_tex, &self.after_tex) {
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Before {}×{}",
                        self.before_size[0], self.before_size[1]
                    ));
                    ui.label("·");
                    ui.label(format!(
                        "After {}×{}",
                        self.after_size[0], self.after_size[1]
                    ));
                    if let Some(out) = &self.last_output {
                        ui.label(
                            egui::RichText::new(out.display().to_string())
                                .small()
                                .weak(),
                        );
                    }
                });
                ui.add(egui::Slider::new(&mut self.compare, 0.0..=1.0).text("Before / after"));
                let avail = ui.available_size();
                let aspect = self.after_size[0] as f32 / self.after_size[1].max(1) as f32;
                let mut size = avail;
                if size.x / size.y > aspect {
                    size.x = size.y * aspect;
                } else {
                    size.y = size.x / aspect;
                }
                let (rect, _resp) = ui.allocate_exact_size(size, egui::Sense::hover());
                let painter = ui.painter_at(rect);
                // After (full), then Before clipped to the left of the slider.
                painter.image(
                    after.id(),
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
                let split_x = rect.left() + rect.width() * self.compare;
                let before_rect =
                    egui::Rect::from_min_max(rect.min, egui::pos2(split_x, rect.bottom()));
                painter.with_clip_rect(before_rect).image(
                    before.id(),
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
                painter.line_segment(
                    [
                        egui::pos2(split_x, rect.top()),
                        egui::pos2(split_x, rect.bottom()),
                    ],
                    egui::Stroke::new(2.0, egui::Color32::from_rgb(124, 92, 255)),
                );
            } else {
                ui.centered_and_justified(|ui| {
                    ui.vertical_centered(|ui| {
                        ui.heading("Drop an image to upscale it");
                        ui.label(
                            "Light mode runs on old CPUs; a Vulkan GPU makes Standard/Max fast.",
                        );
                        ui.label(
                            egui::RichText::new(
                                "PNG · JPG · WebP · BMP · GIF — batch folders supported",
                            )
                            .weak(),
                        );
                    });
                });
            }
        });
    }
}

fn print_help() {
    println!(
        "UpscaleLab {} — Rust AI image upscaler\n\n\
         Usage:\n  upscalelab                     Open the app\n  \
         upscalelab upscale <in> <out> [--mode light|standard|max] [--scale 2|4] [--device auto|gpu|cpu]\n  \
         upscalelab --gpu-info   Show detected GPU / GPU engine\n  \
         upscalelab --version\n\n\
         Modes: light (old computers, CPU), standard (x4plus), max (x4plus + TTA, slow)",
        env!("CARGO_PKG_VERSION")
    );
}

fn cli_upscale(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("Usage: upscalelab upscale <in> <out> [--mode light|standard|max] [--scale 2|4] [--device auto|gpu|cpu]");
        return 2;
    }
    let input = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    let mut mode = Mode::Light;
    let mut scale = 4u32;
    let mut device = DevicePref::Auto;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                match Mode::parse(&args[i + 1]) {
                    Some(m) => mode = m,
                    None => {
                        eprintln!("Unknown mode: {}", args[i + 1]);
                        return 2;
                    }
                }
                i += 2;
            }
            "--scale" if i + 1 < args.len() => {
                scale = args[i + 1].parse().unwrap_or(0);
                if scale != 2 && scale != 4 {
                    eprintln!("Scale must be 2 or 4");
                    return 2;
                }
                i += 2;
            }
            "--device" if i + 1 < args.len() => {
                match DevicePref::parse(&args[i + 1]) {
                    Some(d) => device = d,
                    None => {
                        eprintln!("Unknown device: {} (auto|gpu|cpu)", args[i + 1]);
                        return 2;
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return 2;
            }
        }
    }
    let Some(models_dir) = upscale::find_models_dir() else {
        eprintln!("Models folder not found (set UPSCALELAB_MODELS)");
        return 1;
    };
    let img = match image::open(&input) {
        Ok(img) => img,
        Err(e) => {
            eprintln!("Could not open {}: {e}", input.display());
            return 1;
        }
    };
    let (w, h) = (img.width(), img.height());
    let cancel = AtomicBool::new(false);
    let started = std::time::Instant::now();
    let mut last_pct = 0;
    let result = upscale::upscale_image(&img, mode, scale, &models_dir, device, &cancel, |p| {
        let pct = (p.fraction() * 100.0) as i32;
        if pct >= last_pct + 10 {
            last_pct = pct;
            eprintln!(
                "  {}% ({}/{}){}",
                pct,
                p.tiles_done,
                p.tiles_total,
                p.eta_secs()
                    .map(|e| format!(" · about {} left", fmt_duration(e)))
                    .unwrap_or_default()
            );
        }
    });
    match result {
        Ok((out, backend)) => {
            let format = output
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_else(|| "png".to_string());
            if let Err(e) = upscale::save_image(&out, &output, &format) {
                eprintln!("Could not save: {e}");
                return 1;
            }
            println!(
                "{} {}x{} -> {} {}x{} in {} ({})",
                input.display(),
                w,
                h,
                output.display(),
                out.width(),
                out.height(),
                fmt_duration(started.elapsed().as_secs_f64()),
                mode.label()
            );
            println!("Backend: {}", backend.describe());
            0
        }
        Err(e) => {
            eprintln!("Upscale failed: {e}");
            1
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("--help") | Some("-h") | Some("help") => {
            print_help();
            return;
        }
        Some("--version") | Some("-V") | Some("version") => {
            println!("upscalelab {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Some("--gpu-info") => {
            match upscale::detect_gpu() {
                Some(name) => println!("GPU detected: {name} (Auto will try GPU, CPU fallback)"),
                None => println!("No Vulkan GPU found — using CPU"),
            }
            match upscale::find_gpu_assets() {
                Some(a) => println!(
                    "GPU engine: {}\nGPU models: {}",
                    a.binary.display(),
                    a.models_dir.display()
                ),
                None => println!("GPU engine: not found (CPU only)"),
            }
            return;
        }
        Some("upscale") => {
            std::process::exit(cli_upscale(&args[1..]));
        }
        Some(other) => {
            eprintln!("Unknown command: {other}\n");
            print_help();
            std::process::exit(2);
        }
        None => {}
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("UpscaleLab")
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([860.0, 560.0]),
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "UpscaleLab",
        options,
        Box::new(|_cc| Ok(Box::new(App::new()))),
    ) {
        eprintln!("UpscaleLab failed to start: {e}");
        std::process::exit(1);
    }
}
