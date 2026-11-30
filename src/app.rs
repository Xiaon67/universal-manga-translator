use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::watch;

use rune::file_dialog::{FileDialogOptions, FileDialogs};
use rune::tok::type_;
use rune::{
    Align, App, AppHandle, AppSpec, ColorScheme, Cx, El, ScrollSpec, TextEdit, col, el, icon, row,
    spacer, text, text_input,
};
use rune_kit::{
    Badge, BadgeVariant, Button, ButtonVariant, Card, ControlSize, Divider, Kit, Progress,
    SegmentedControl, Switch,
};

static GLOBAL_TOKIO_RT: OnceLock<Arc<tokio::runtime::Runtime>> = OnceLock::new();

use crate::browser_installer::{
    DetectedBrowsers, detect_installed_browsers, extract_extensions, inject_chromium_extension,
    inject_firefox_extension,
};
use crate::config::{AppConfig, GpuProfile, ModelPreset, TranslatorBackend, curated_presets};
use crate::downloader::{DownloadProgress, download_missing_assets};
use crate::server::run_http_server;
use crate::telemetry::{GpuTelemetry, query_gpu_telemetry};
use crate::theme_m3::{
    ICON_APP_MARK, ICON_BROWSER, ICON_FOLDER, ICON_GPU, ICON_POWER, ICON_SPARK, ICON_TRANSLATE,
    material_you_kit,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Dashboard,
    Models,
    Browser,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ServerState {
    Stopped,
    Starting,
    Running,
    Error,
}

pub struct UiState {
    cfg: AppConfig,
    presets: Vec<ModelPreset>,
    tab: ActiveTab,
    server_state: ServerState,
    status_message: String,
    download: DownloadProgress,
    include_manga_ocr: bool,
    custom_url_edit: TextEdit,
    custom_mmproj_edit: TextEdit,
    browsers: DetectedBrowsers,
    browser_permission_granted: bool,
    browser_injecting: bool,
    browser_feedback: String,
    telemetry: GpuTelemetry,
    handle: Option<AppHandle<UiState>>,
    tokio_rt: Arc<tokio::runtime::Runtime>,
    server_shutdown: Arc<Mutex<Option<watch::Sender<bool>>>>,
    server_gen: u64,
}

impl UiState {
    fn new(tokio_rt: Arc<tokio::runtime::Runtime>) -> Self {
        let cfg = AppConfig::load_or_default();
        let presets = curated_presets();
        let initial_tab = if !cfg.first_run_completed || !cfg.models_ready() {
            ActiveTab::Models
        } else {
            ActiveTab::Dashboard
        };
        let mut custom_url_edit = TextEdit::default();
        custom_url_edit.text = cfg.custom_gguf_url.clone();
        let mut custom_mmproj_edit = TextEdit::default();
        custom_mmproj_edit.text = cfg.custom_mmproj_url.clone();

        Self {
            browsers: detect_installed_browsers(),
            cfg,
            presets,
            tab: initial_tab,
            server_state: ServerState::Stopped,
            status_message: "Ready".into(),
            download: DownloadProgress::default(),
            include_manga_ocr: true,
            custom_url_edit,
            custom_mmproj_edit,
            browser_permission_granted: false,
            browser_injecting: false,
            browser_feedback: String::new(),
            telemetry: query_gpu_telemetry(),
            handle: None,
            tokio_rt,
            server_shutdown: Arc::new(Mutex::new(None)),
            server_gen: 0,
        }
    }

    fn selected_preset(&self) -> Option<&ModelPreset> {
        self.presets
            .iter()
            .find(|p| p.id == self.cfg.selected_preset_id)
    }

    fn toggle_master_translator(&mut self) {
        self.cfg.translator_enabled = !self.cfg.translator_enabled;
        let enabled = self.cfg.translator_enabled;
        let _ = self.cfg.save();
        self.status_message = if enabled {
            "Translator Master Switch: ON (Browser bubbles active)".into()
        } else {
            "Translator Master Switch: OFF (Browser bubbles paused)".into()
        };

        if self.server_state == ServerState::Running {
            let url = format!("http://{}:{}/v1/toggle", self.cfg.server_host, self.cfg.server_port);
            self.tokio_rt.spawn(async move {
                let client = reqwest::Client::new();
                let _ = client
                    .post(&url)
                    .json(&serde_json::json!({ "enabled": enabled }))
                    .send()
                    .await;
            });
        }
    }

    fn pick_install_folder(&mut self) {
        let Some(handle) = self.handle.clone() else {
            return;
        };
        let rt = self.tokio_rt.clone();
        let start_dir = PathBuf::from(&self.cfg.models_dir)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(AppConfig::resolve_base_dir);

        rt.spawn(async move {
            let opts = FileDialogOptions {
                title: "Select Install & Models Folder".into(),
                directory: Some(start_dir),
                ..Default::default()
            };
            if let Ok(Some(folder)) = FileDialogs::native().open_folder(opts).await {
                handle.update(move |s, _| {
                    let new_models = folder.join("models");
                    let new_bin = folder.join("bin");
                    let new_ext = folder.join("extension_dist");
                    let _ = std::fs::create_dir_all(&new_models);
                    let _ = std::fs::create_dir_all(&new_bin);
                    let _ = std::fs::create_dir_all(&new_ext);

                    s.cfg.models_dir = new_models.to_string_lossy().into_owned();
                    s.cfg.bin_dir = new_bin.to_string_lossy().into_owned();
                    s.cfg.extension_dir = new_ext.to_string_lossy().into_owned();

                    if let Some(p) = s.selected_preset().cloned()
                        && !p.is_lm_studio
                    {
                        s.cfg.active_gguf_path = new_models
                            .join(&p.gguf_filename)
                            .to_string_lossy()
                            .into_owned();
                    }
                    let _ = s.cfg.save();
                    s.status_message = format!("Install folder set to {}", folder.display());
                });
            }
        });
    }

    fn inject_browser_extension(&mut self, kind: &'static str, exe: PathBuf) {
        if self.browser_injecting {
            return;
        }
        let Some(handle) = self.handle.clone() else {
            return;
        };
        let ext_base = PathBuf::from(&self.cfg.extension_dir);
        self.browser_injecting = true;
        self.browser_feedback = format!("Extracting extension assets & injecting into {kind}...");

        self.tokio_rt.spawn_blocking(move || {
            let res = (|| -> anyhow::Result<String> {
                let (chrom_dir, ff_dir) = extract_extensions(&ext_base)?;
                match kind {
                    "Firefox" => inject_firefox_extension(&exe, &ff_dir),
                    _ => inject_chromium_extension(&exe, &chrom_dir, kind),
                }
            })();

            handle.update(move |s, _| {
                s.browser_injecting = false;
                match res {
                    Ok(msg) => {
                        s.browser_feedback = msg;
                        s.status_message = format!("{kind} extension injected cleanly.");
                    }
                    Err(e) => {
                        s.browser_feedback = format!("{kind} injection failed: {e}");
                    }
                }
            });
        });
    }

    fn start_custom_url_fetch(&mut self) {
        if self.download.active {
            return;
        }
        let raw_url = self.custom_url_edit.text.trim().to_string();
        if raw_url.is_empty() {
            self.status_message = "Paste a Hugging Face repo or .gguf link first.".into();
            return;
        }
        let norm_url = AppConfig::normalize_hf_url(&raw_url);
        self.custom_url_edit.text = norm_url.clone();
        self.cfg.backend = TranslatorBackend::ManagedLlamaServer;
        self.cfg.selected_preset_id = "custom-url".into();
        self.cfg.custom_gguf_url = norm_url.clone();

        let raw_mm = self.custom_mmproj_edit.text.trim().to_string();
        if raw_mm.is_empty() {
            self.cfg.custom_mmproj_url.clear();
            self.cfg.active_mmproj_path.clear();
        } else {
            let norm_mm = AppConfig::normalize_hf_url(&raw_mm);
            self.custom_mmproj_edit.text = norm_mm.clone();
            self.cfg.custom_mmproj_url = norm_mm;
        }

        if norm_url.split(['?', '#']).next().unwrap_or(&norm_url).to_ascii_lowercase().ends_with(".gguf") {
            let fname = AppConfig::filename_from_url(&norm_url, "custom-model.gguf");
            self.cfg.active_gguf_path = PathBuf::from(&self.cfg.models_dir)
                .join(fname)
                .to_string_lossy()
                .into_owned();
        }

        self.status_message = "Looking up & fetching model from URL...".into();
        self.start_download_and_boot();
    }

    fn start_download_and_boot(&mut self) {
        if self.download.active {
            return;
        }
        let raw_url = self.custom_url_edit.text.trim().to_string();
        self.cfg.custom_gguf_url = if raw_url.is_empty() {
            String::new()
        } else {
            AppConfig::normalize_hf_url(&raw_url)
        };
        let raw_mm = self.custom_mmproj_edit.text.trim().to_string();
        self.cfg.custom_mmproj_url = if raw_mm.is_empty() {
            String::new()
        } else {
            AppConfig::normalize_hf_url(&raw_mm)
        };
        let _ = self.cfg.save();

        let mut cfg = self.cfg.clone();
        let include_mocr = self.include_manga_ocr;
        let Some(handle) = self.handle.clone() else {
            return;
        };
        let rt = self.tokio_rt.clone();

        self.download = DownloadProgress {
            active: true,
            stage: "Looking up & preparing downloads...".into(),
            ..Default::default()
        };

        rt.spawn(async move {
            let h_prog = handle.clone();
            let res = download_missing_assets(&mut cfg, include_mocr, move |prog| {
                h_prog.update(move |s, _| {
                    s.download = prog;
                });
            })
            .await;

            match res {
                Ok(()) => {
                    let updated_cfg = cfg;
                    handle.update(move |s, _| {
                        s.cfg = updated_cfg;
                        s.cfg.first_run_completed = true;
                        s.custom_url_edit.text = s.cfg.custom_gguf_url.clone();
                        s.custom_mmproj_edit.text = s.cfg.custom_mmproj_url.clone();
                        let _ = s.cfg.save();
                        s.download.active = false;
                        s.download.finished = true;
                        s.tab = ActiveTab::Dashboard;
                        if s.server_state == ServerState::Running
                            || s.server_state == ServerState::Starting
                        {
                            s.stop_server();
                        }
                        s.start_server();
                    });
                }
                Err(err) => {
                    let msg = err.to_string();
                    handle.update(move |s, _| {
                        s.download.active = false;
                        s.download.error = Some(msg.clone());
                        s.status_message = format!("Download error: {msg}");
                    });
                }
            }
        });
    }

    fn start_server(&mut self) {
        if self.server_state == ServerState::Starting || self.server_state == ServerState::Running {
            return;
        }
        if !self.cfg.models_ready() {
            self.tab = ActiveTab::Models;
            self.status_message = "Required models missing — download them first.".into();
            return;
        }
        self.stop_server();

        let (tx, rx) = watch::channel(false);
        if let Ok(mut guard) = self.server_shutdown.lock() {
            *guard = Some(tx);
        }
        self.server_gen = self.server_gen.wrapping_add(1);
        let gen_id = self.server_gen;

        self.server_state = ServerState::Starting;
        self.status_message = "Starting GPU inference & translation server...".into();

        let cfg = self.cfg.clone();
        let Some(handle) = self.handle.clone() else {
            return;
        };
        let rt = self.tokio_rt.clone();

        let probe_url = format!("http://{}:{}/health", cfg.server_host, cfg.server_port);
        let h_probe = handle.clone();
        let rx_probe = rx.clone();
        rt.spawn(async move {
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(2))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new());
            for _ in 0..200 {
                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                if *rx_probe.borrow() {
                    break;
                }
                if let Ok(r) = client.get(&probe_url).send().await
                    && r.status().is_success()
                {
                    h_probe.update(move |s, _| {
                        if s.server_gen == gen_id {
                            s.server_state = ServerState::Running;
                            s.status_message = format!(
                                "Listening on http://{}:{}",
                                s.cfg.server_host, s.cfg.server_port
                            );
                        }
                    });
                    break;
                }
            }
        });

        rt.spawn(async move {
            if let Err(err) = run_http_server(cfg, rx).await {
                let msg = err.to_string();
                handle.update(move |s, _| {
                    if s.server_gen == gen_id && !msg.contains("cancelled") {
                        s.server_state = ServerState::Error;
                        s.status_message = format!("Server error: {msg}");
                    }
                });
            } else {
                handle.update(move |s, _| {
                    if s.server_gen == gen_id {
                        s.server_state = ServerState::Stopped;
                        s.status_message = "Server stopped".into();
                    }
                });
            }
        });
    }

    fn stop_server(&mut self) {
        self.server_gen = self.server_gen.wrapping_add(1);
        if let Ok(mut guard) = self.server_shutdown.lock()
            && let Some(tx) = guard.take()
        {
            let _ = tx.send(true);
        }
        self.server_state = ServerState::Stopped;
    }
}

fn init_ui_state() -> UiState {
    let rt = GLOBAL_TOKIO_RT.get().expect("tokio runtime initialized").clone();
    UiState::new(rt)
}

pub fn run_rune_app(tokio_rt: Arc<tokio::runtime::Runtime>) {
    let _ = GLOBAL_TOKIO_RT.set(tokio_rt.clone());
    let _ = rune::set_app_icon(include_bytes!("../assets/icon.png").to_vec());

    let spec = AppSpec {
        fonts: rune_theme_opencode::FONTS,
        families: rune_theme_opencode::FAMILIES,
        ..AppSpec::new(
            "Universal Manga Translator",
            (960.0, 720.0),
            init_ui_state,
            view,
        )
    };

    let app = App::new(spec)
        .color_scheme(ColorScheme::Dark)
        .on_close(|s, _| {
            s.stop_server();
        });
    let handle = app.handle();
    let handle_for_init = handle.clone();
    let is_tooling = std::env::args().any(|a| a == "--snap" || a == "--tree");
    handle.update(move |s, _| {
        s.handle = Some(handle_for_init);
        if is_tooling {
            s.server_state = ServerState::Running;
            s.status_message = "Listening on http://127.0.0.1:8765 (Material You Ready)".into();
        } else if s.cfg.first_run_completed && s.cfg.models_ready() {
            s.start_server();
        }
    });

    let h_tel = handle.clone();
    tokio_rt.spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            let tel = tokio::task::spawn_blocking(query_gpu_telemetry)
                .await
                .unwrap_or_default();
            h_tel.update_if(move |s, _| {
                let changed = s.telemetry.vram_used_mb != tel.vram_used_mb
                    || s.telemetry.gpu_util_pct != tel.gpu_util_pct;
                s.telemetry = tel;
                changed
            });
        }
    });

    app.run();
}

fn view(s: &UiState, cx: &mut Cx<UiState>) -> El {
    let k = material_you_kit(cx.system_dark());
    let c = &k.c;

    let tab_idx = match s.tab {
        ActiveTab::Dashboard => 0,
        ActiveTab::Models => 1,
        ActiveTab::Browser => 2,
    };

    let status_badge = match s.server_state {
        ServerState::Running => Badge::new("Engine Online").variant(BadgeVariant::Accent).build(k),
        ServerState::Starting => Badge::new("Warming GPU...").variant(BadgeVariant::Subtle).build(k),
        ServerState::Error => Badge::new("Error").variant(BadgeVariant::Neutral).high_contrast().build(k),
        ServerState::Stopped => Badge::new("Offline").variant(BadgeVariant::Neutral).build(k),
    };

    let master_btn = Button::new(if s.cfg.translator_enabled {
        "Translator: ON"
    } else {
        "Translator: OFF"
    })
    .icon(&ICON_POWER)
    .variant(if s.cfg.translator_enabled {
        ButtonVariant::Contrast
    } else {
        ButtonVariant::Outline
    })
    .control_size(ControlSize::Large)
    .on_press(|s: &mut UiState| s.toggle_master_translator())
    .build(k);

    let brand_badge = col()
        .size(44.0, 44.0)
        .radius(14.0)
        .fill(rune::color::hex("#4F378B").unwrap())
        .center()
        .child(icon(&ICON_APP_MARK, 24.0).color(c.submit_fg));

    let header = row()
        .w_full()
        .center_y()
        .gap(14.0)
        .padding(14.0)
        .radius(20.0)
        .fill(c.layer_01)
        .child(brand_badge)
        .child(
            col()
                .gap(2.0)
                .child(
                    text("Universal Manga Translator")
                        .font(type_::TITLE)
                        .color(c.text_base),
                )
                .child(
                    text("Material You Edition • Offline < 2 GB VRAM • JA / KO / ZH / 33+ Langs")
                        .font(k.ty.small)
                        .color(c.text_muted),
                ),
        )
        .child(spacer())
        .child(status_badge)
        .child(master_btn);

    let nav = SegmentedControl::new(
        &["Dashboard", "Models & Storage", "Browser Inject"],
        Some(tab_idx),
    )
    .icon(0, &ICON_GPU)
    .icon(1, &ICON_FOLDER)
    .icon(2, &ICON_BROWSER)
    .as_tabs()
    .fit()
    .on_pick(|s: &mut UiState, idx, _| {
        s.tab = match idx {
            0 => ActiveTab::Dashboard,
            1 => ActiveTab::Models,
            _ => ActiveTab::Browser,
        };
    })
    .build(k);

    let body = match s.tab {
        ActiveTab::Dashboard => dashboard_view(s, k),
        ActiveTab::Models => models_view(s, k),
        ActiveTab::Browser => browser_view(s, k),
    };

    col()
        .w_full()
        .h_full()
        .fill(c.bg_base)
        .padding(20.0)
        .gap(14.0)
        .child(header)
        .child(
            row()
                .w_full()
                .center_y()
                .child(nav)
                .child(spacer())
                .child(
                    text("Hotkeys: Alt+Shift+T / Alt+Q toggle  •  Alt+Shift+R re-scan")
                        .font(k.ty.small)
                        .color(c.text_faint),
                ),
        )
        .child(Divider::horizontal().build(k))
        .child(
            col()
                .grow(1.0)
                .min_h(0.0)
                .w_full()
                .scroll(ScrollSpec::default())
                .gap(14.0)
                .child(body),
        )
}

fn dashboard_view(s: &UiState, k: &Kit) -> El {
    let c = &k.c;
    let vram_frac = if s.telemetry.vram_total_mb > 0 {
        (s.telemetry.vram_used_mb as f32 / 2048.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let gpu_label = if s.telemetry.available {
        format!(
            "{} — {} MB used / 2048 MB budget ({}% GPU load)",
            s.telemetry.gpu_name, s.telemetry.vram_used_mb, s.telemetry.gpu_util_pct
        )
    } else {
        "GPU Telemetry unavailable (DirectML / CPU fallback active)".into()
    };

    let active_model_name = s
        .selected_preset()
        .map(|p| p.name.as_str())
        .unwrap_or("Custom GGUF");

    let gpu_profile_idx = match s.cfg.gpu_profile {
        GpuProfile::AllGpuUnder2Gb => 0,
        GpuProfile::EcoCpuOcrGpuLlm => 1,
    };

    let master_banner = Card::new()
        .accent(if s.cfg.translator_enabled {
            c.border_active
        } else {
            c.border_weak
        })
        .title(
            if s.cfg.translator_enabled {
                "Auto-Translation Active in Browser"
            } else {
                "Auto-Translation Paused"
            },
            None,
        )
        .description(if s.cfg.translator_enabled {
            "Scroll-locked comic fonts (Comic Neue / Patrick Hand / Bangers) overlay translated speech bubbles automatically."
        } else {
            "Raw manga/manhwa images are shown untouched in your browser. Click Turn Translator ON anytime."
        })
        .action(
            Button::new(if s.cfg.translator_enabled {
                "Turn Translator OFF"
            } else {
                "Turn Translator ON"
            })
            .icon(&ICON_POWER)
            .variant(if s.cfg.translator_enabled {
                ButtonVariant::Outline
            } else {
                ButtonVariant::Contrast
            })
            .control_size(ControlSize::Large)
            .on_press(|s: &mut UiState| s.toggle_master_translator())
            .build(k),
        )
        .build(k);

    let engine_card = Card::new()
        .accent(c.border_active)
        .title("Translation Server & GPU Pipeline", None)
        .description(format!(
            "Endpoint: http://{}:{}  |  Model: {}  |  Models Dir: {}",
            s.cfg.server_host, s.cfg.server_port, active_model_name, s.cfg.models_dir
        ))
        .child(Progress::new(Some(vram_frac)).label(gpu_label).show_value().build(k))
        .child(
            row()
                .w_full()
                .center_y()
                .gap(10.0)
                .pt(8.0)
                .child(icon(&ICON_GPU, 16.0).color(c.text_accent))
                .child(text("VRAM Profile:").font(k.ty.body_medium).color(c.text_base))
                .child(
                    SegmentedControl::new(
                        &["Hybrid Fast (<1.9 GB)", "Eco CPU-OCR (<1.5 GB)"],
                        Some(gpu_profile_idx),
                    )
                    .fit()
                    .on_pick(|s: &mut UiState, idx, _| {
                        s.cfg.gpu_profile = if idx == 0 {
                            GpuProfile::AllGpuUnder2Gb
                        } else {
                            GpuProfile::EcoCpuOcrGpuLlm
                        };
                        let _ = s.cfg.save();
                    })
                    .build(k),
                ),
        )
        .child(
            col()
                .w_full()
                .gap(8.0)
                .pt(8.0)
                .child(
                    Switch::new(s.cfg.allow_nsfw_translation)
                        .label("Uncensored / 18+ Manga & Doujinshi Translation Mode")
                        .on_toggle(|s: &mut UiState| {
                            s.cfg.allow_nsfw_translation = !s.cfg.allow_nsfw_translation;
                            let _ = s.cfg.save();
                        })
                        .build(k),
                )
                .child(
                    Switch::new(s.cfg.enable_vlm_crop_rescue)
                        .label("VLM Crop Rescue (Standalone LFM Vision / LM Studio, tiny bubbles)")
                        .on_toggle(|s: &mut UiState| {
                            if !s.cfg.enable_vlm_crop_rescue
                                && crate::pipeline::translator::vlm_endpoint_and_model(&s.cfg).is_none()
                            {
                                s.status_message = "VLM Crop Rescue requires LFM3-Omni Abliterated (or a GGUF + mmproj / LM Studio).".into();
                                return;
                            }
                            s.cfg.enable_vlm_crop_rescue = !s.cfg.enable_vlm_crop_rescue;
                            let _ = s.cfg.save();
                        })
                        .build(k),
                )
                .child(
                    Switch::new(s.cfg.whole_page_vlm_mode)
                        .label("Whole-Page LFM3-Omni Vision Mode (Standalone llama-server --mmproj / LM Studio, bypasses OCR)")
                        .on_toggle(|s: &mut UiState| {
                            if !s.cfg.whole_page_vlm_mode
                                && crate::pipeline::translator::vlm_endpoint_and_model(&s.cfg).is_none()
                            {
                                s.status_message = "Select & download 'LFM3-Omni 2B Abliterated (Standalone)' (or load GGUF + mmproj) in Models & Storage first.".into();
                                return;
                            }
                            s.cfg.whole_page_vlm_mode = !s.cfg.whole_page_vlm_mode;
                            let _ = s.cfg.save();
                        })
                        .build(k),
                ),
        )
        .action(
            Button::new(if s.server_state == ServerState::Running {
                "Restart Engine"
            } else {
                "Start Engine"
            })
            .icon(&ICON_SPARK)
            .variant(ButtonVariant::Contrast)
            .control_size(ControlSize::Large)
            .on_press(|s: &mut UiState| {
                s.stop_server();
                s.start_server();
            })
            .build(k),
        )
        .action(
            Button::new("Stop Engine")
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Large)
                .disabled(s.server_state == ServerState::Stopped)
                .on_press(|s: &mut UiState| s.stop_server())
                .build(k),
        )
        .build(k);

    let status_card = Card::new()
        .title("Pipeline Telemetry & Small-Text Engine", None)
        .description(s.status_message.clone())
        .child(
            text("Vision Stack: comic-text-detector (DirectML GPU) + PP-OCRv3/v5 + manga-ocr INT8 / Standalone LFM3-Omni (--mmproj) + HY-MT1.5 / HY-MT3 CUDA13")
                .font(k.ty.small)
                .color(c.text_muted)
                .wrap()
                .w_full(),
        )
        .build(k);

    col()
        .w_full()
        .gap(12.0)
        .child(master_banner)
        .child(engine_card)
        .child(status_card)
}

fn models_view(s: &UiState, k: &Kit) -> El {
    let c = &k.c;

    let storage_card = Card::new()
        .accent(c.border_active)
        .title("Step 1: Choose Install & Model Storage Folder", None)
        .description("Pick where translation models (~1.4 GB), ONNX vision weights, GPU runtimes, and browser extension files are saved.")
        .child(
            col()
                .w_full()
                .gap(4.0)
                .padding(10.0)
                .radius(12.0)
                .fill(c.layer_03)
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .center_y()
                        .child(icon(&ICON_FOLDER, 16.0).color(c.text_accent))
                        .child(
                            text(format!("Models Folder: {}", s.cfg.models_dir))
                                .font(k.ty.mono)
                                .color(c.text_base)
                                .wrap(),
                        ),
                )
                .child(
                    text(format!("Runtime Binaries: {}  •  Extension: {}", s.cfg.bin_dir, s.cfg.extension_dir))
                        .font(k.ty.small)
                        .color(c.text_muted)
                        .wrap(),
                ),
        )
        .action(
            Button::new("Choose Install / Models Folder...")
                .icon(&ICON_FOLDER)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Large)
                .disabled(s.download.active)
                .on_press(|s: &mut UiState| s.pick_install_folder())
                .build(k),
        )
        .build(k);

    let mut list = col().w_full().gap(10.0);
    for (idx, preset) in s.presets.iter().enumerate() {
        let is_selected = s.cfg.selected_preset_id == preset.id;
        let pid = preset.id.clone();
        let pname = preset.name.clone();
        let pdesc = preset.description.clone();
        let pfile = preset.gguf_filename.clone();
        let pmmfile = preset.mmproj_filename.clone();
        let pmmurl = preset.mmproj_url.clone();
        let is_lms = preset.is_lm_studio;

        let models_dir = PathBuf::from(&s.cfg.models_dir);
        let is_downloaded = if is_lms {
            true
        } else {
            let gguf_ok = models_dir.join(&pfile).exists();
            let mm_ok = pmmfile.as_ref().is_none_or(|m| models_dir.join(m).exists());
            gguf_ok && mm_ok
        };

        let badge = if preset.uncensored {
            Badge::new("18+ Ready").variant(BadgeVariant::Accent).build(k)
        } else {
            Badge::new(format!("~{} MB", preset.approx_size_mb))
                .variant(BadgeVariant::Neutral)
                .build(k)
        };
        let vram_badge = Badge::new(format!("~{} MB VRAM", preset.est_vram_mb))
            .variant(BadgeVariant::Subtle)
            .build(k);
        let status_badge = if is_lms {
            Badge::new("External Server").variant(BadgeVariant::Neutral).build(k)
        } else if is_downloaded {
            Badge::new("Downloaded").variant(BadgeVariant::Accent).build(k)
        } else {
            Badge::new("Not Downloaded").variant(BadgeVariant::Neutral).build(k)
        };

        let mut badges = row().gap(8.0).child(badge).child(vram_badge).child(status_badge);
        if preset.supports_vision {
            badges = badges.child(Badge::new("Vision (--mmproj)").variant(BadgeVariant::Accent).build(k));
        }

        let btn_label = if is_lms {
            if is_selected { "Selected" } else { "Use LM Studio" }
        } else if !is_downloaded {
            "Download & Use"
        } else if is_selected {
            "Selected"
        } else {
            "Use Model"
        };

        let card = Card::new()
            .accent(if is_selected {
                c.border_active
            } else {
                c.border_weak
            })
            .title(pname, None)
            .description(pdesc)
            .child(badges)
            .action(
                Button::new(btn_label)
                    .icon(&ICON_TRANSLATE)
                    .variant(if is_selected {
                        ButtonVariant::Contrast
                    } else {
                        ButtonVariant::Outline
                    })
                    .disabled(s.download.active)
                    .on_press(move |s: &mut UiState| {
                        s.cfg.selected_preset_id = pid.clone();
                        s.cfg.custom_gguf_url.clear();
                        s.cfg.custom_mmproj_url.clear();
                        s.custom_url_edit.text.clear();
                        s.custom_mmproj_edit.text.clear();
                        if is_lms {
                            s.cfg.backend = TranslatorBackend::LmStudio;
                            s.cfg.active_mmproj_path.clear();
                        } else {
                            s.cfg.backend = TranslatorBackend::ManagedLlamaServer;
                            s.cfg.active_gguf_path = PathBuf::from(&s.cfg.models_dir)
                                .join(&pfile)
                                .to_string_lossy()
                                .into_owned();
                            if let Some(ref mm_name) = pmmfile {
                                s.cfg.active_mmproj_path = PathBuf::from(&s.cfg.models_dir)
                                    .join(mm_name)
                                    .to_string_lossy()
                                    .into_owned();
                                s.cfg.custom_mmproj_url = pmmurl.clone().unwrap_or_default();
                            } else {
                                s.cfg.active_mmproj_path.clear();
                            }
                        }
                        let _ = s.cfg.save();

                        if !is_lms && !is_downloaded {
                            s.start_download_and_boot();
                        } else if s.server_state == ServerState::Running
                            || s.server_state == ServerState::Starting
                        {
                            s.stop_server();
                            s.start_server();
                        }
                    })
                    .build(k),
            )
            .build(k)
            .key(format!("preset-{idx}"));
        list = list.child(card);
    }

    let custom_card = Card::new()
        .title("Custom GGUF & Vision Projector (URL or Local File)", None)
        .description("Paste any Hugging Face repo URL or .gguf link and click Fetch (automatically resolves /blob/ links, picks Q4_K_M, and downloads matching mmproj for VLM models):")
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .center_y()
                        .child(
                            text_input(&s.custom_url_edit, k.ty.body)
                                .key("custom-gguf-input")
                                .label("Custom GGUF or HF Repo URL")
                                .placeholder("https://huggingface.co/abliter8-ai/lfm3-2b-omni-abliter8-gguf", c.text_faint)
                                .color(c.text_base)
                                .grow(1.0)
                                .h(38.0)
                                .padding(10.0)
                                .radius(12.0)
                                .fill(c.layer_03)
                                .on_edit(|s: &mut UiState| &mut s.custom_url_edit),
                        )
                        .child(
                            Button::new(if s.download.active { "Fetching..." } else { "Fetch" })
                                .icon(&ICON_SPARK)
                                .variant(ButtonVariant::Contrast)
                                .disabled(s.download.active)
                                .on_press(|s: &mut UiState| s.start_custom_url_fetch())
                                .build(k),
                        )
                        .child(
                            Button::new("Browse .gguf")
                                .variant(ButtonVariant::Outline)
                                .on_press(|s: &mut UiState| {
                                    let h = s.handle.clone();
                                    let rt = s.tokio_rt.clone();
                                    rt.spawn(async move {
                                        let opts = FileDialogOptions {
                                            title: "Select GGUF Model".into(),
                                            ..Default::default()
                                        }
                                        .filter("GGUF Model", &["gguf"]);
                                        if let Ok(Some(path)) = FileDialogs::native().open(opts).await
                                            && let Some(h) = h
                                        {
                                            let pstr = path.to_string_lossy().into_owned();
                                            h.update(move |st, _| {
                                                st.cfg.backend = TranslatorBackend::ManagedLlamaServer;
                                                st.cfg.selected_preset_id = "custom-local".into();
                                                st.cfg.active_gguf_path = pstr;
                                                st.cfg.custom_gguf_url.clear();
                                                st.custom_url_edit.text.clear();
                                                let _ = st.cfg.save();
                                                if st.server_state == ServerState::Running
                                                    || st.server_state == ServerState::Starting
                                                {
                                                    st.stop_server();
                                                    st.start_server();
                                                }
                                            });
                                        }
                                    });
                                })
                                .build(k),
                        ),
                )
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .center_y()
                        .child(
                            text_input(&s.custom_mmproj_edit, k.ty.body)
                                .key("custom-mmproj-input")
                                .label("Optional Vision Projector (--mmproj) URL")
                                .placeholder("Auto-detected on Fetch, or paste custom mmproj-*.gguf URL", c.text_faint)
                                .color(c.text_base)
                                .grow(1.0)
                                .h(38.0)
                                .padding(10.0)
                                .radius(12.0)
                                .fill(c.layer_03)
                                .on_edit(|s: &mut UiState| &mut s.custom_mmproj_edit),
                        )
                        .child(
                            Button::new("Browse .mmproj")
                                .variant(ButtonVariant::Outline)
                                .on_press(|s: &mut UiState| {
                                    let h = s.handle.clone();
                                    let rt = s.tokio_rt.clone();
                                    rt.spawn(async move {
                                        let opts = FileDialogOptions {
                                            title: "Select Vision Projector (.mmproj / .gguf)".into(),
                                            ..Default::default()
                                        }
                                        .filter("GGUF Projector", &["gguf"]);
                                        if let Ok(Some(path)) = FileDialogs::native().open(opts).await
                                            && let Some(h) = h
                                        {
                                            let pstr = path.to_string_lossy().into_owned();
                                            h.update(move |st, _| {
                                                st.cfg.active_mmproj_path = pstr;
                                                st.cfg.custom_mmproj_url.clear();
                                                st.custom_mmproj_edit.text.clear();
                                                let _ = st.cfg.save();
                                                if st.server_state == ServerState::Running
                                                    || st.server_state == ServerState::Starting
                                                {
                                                    st.stop_server();
                                                    st.start_server();
                                                }
                                            });
                                        }
                                    });
                                })
                                .build(k),
                        ),
                ),
        )
        .build(k);

    let progress_el = if s.download.active || s.download.finished || s.download.error.is_some() {
        let lbl = if let Some(err) = &s.download.error {
            format!("Error: {err}")
        } else if s.download.active {
            format!(
                "{} ({}/{}) — {:.1} / {:.1} MB ({:.1} MB/s)",
                s.download.current_file,
                s.download.files_done + 1,
                s.download.files_total.max(1),
                s.download.bytes_done as f32 / (1024.0 * 1024.0),
                s.download.bytes_total as f32 / (1024.0 * 1024.0),
                s.download.speed_mb_s
            )
        } else {
            s.download.stage.clone()
        };
        Progress::new(Some(s.download.overall_fraction()))
            .label(lbl)
            .show_value()
            .build(k)
    } else {
        el()
    };

    let action_card = Card::new()
        .accent(c.border_active)
        .title("Step 2: Auto-Install Models & Launch Engine", None)
        .description("Downloads bubble detector, small-text PP-OCRv3/v5 weights, DirectML GPU runtime DLLs, and your chosen LLM.")
        .child(
            Switch::new(s.include_manga_ocr)
                .label("Include Japanese manga-ocr INT8 (+111 MB, best for vertical furigana)")
                .on_toggle(|s: &mut UiState| s.include_manga_ocr = !s.include_manga_ocr)
                .build(k),
        )
        .child(progress_el)
        .action(
            Button::new(if s.download.active {
                "Downloading..."
            } else if s.cfg.models_ready() {
                "Verify Models & Launch Engine"
            } else {
                "Download Selected Model & Launch"
            })
            .icon(&ICON_SPARK)
            .variant(ButtonVariant::Contrast)
            .control_size(ControlSize::Large)
            .disabled(s.download.active)
            .on_press(|s: &mut UiState| s.start_download_and_boot())
            .build(k),
        )
        .build(k);

    col()
        .w_full()
        .gap(12.0)
        .child(storage_card)
        .child(action_card)
        .child(list)
        .child(custom_card)
}

fn browser_card(
    title: &'static str,
    kind: &'static str,
    exe_opt: &Option<PathBuf>,
    subtitle: &'static str,
    s: &UiState,
    k: &Kit,
) -> El {
    let c = &k.c;
    let detected = exe_opt.is_some();
    let path_str = exe_opt
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "Browser executable not found in standard Windows paths".into());

    let badge = if detected {
        Badge::new("Detected").variant(BadgeVariant::Accent).build(k)
    } else {
        Badge::new("Not Installed").variant(BadgeVariant::Neutral).build(k)
    };

    let exe_clone = exe_opt.clone();
    Card::new()
        .accent(if detected { c.border_active } else { c.border_weak })
        .title(title, None)
        .description(subtitle)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(badge)
                .child(text(path_str).font(k.ty.small).color(c.text_muted).wrap()),
        )
        .action(
            Button::new(if s.browser_injecting {
                "Injecting...".into()
            } else {
                format!("Add Extension to {kind}")
            })
            .icon(&ICON_BROWSER)
            .variant(if detected {
                ButtonVariant::Contrast
            } else {
                ButtonVariant::Outline
            })
            .control_size(ControlSize::Large)
            .disabled(!s.browser_permission_granted || !detected || s.browser_injecting)
            .on_press(move |s: &mut UiState| {
                if let Some(exe) = exe_clone.clone() {
                    s.inject_browser_extension(kind, exe);
                }
            })
            .build(k),
        )
        .build(k)
}

fn browser_view(s: &UiState, k: &Kit) -> El {
    let c = &k.c;
    let perm_card = Card::new()
        .accent(c.border_active)
        .title("1-Click Browser Extension Injector (Permission Required)", None)
        .description("Grant permission below, then click 'Add Extension' under your detected browser — no manual zip/about:debugging clicks required.")
        .child(
            Switch::new(s.browser_permission_granted)
                .label("I grant permission to automatically install the Universal Manga Translator extension in my browser")
                .on_toggle(|s: &mut UiState| s.browser_permission_granted = !s.browser_permission_granted)
                .build(k),
        )
        .child(if !s.browser_feedback.is_empty() {
            col()
                .w_full()
                .padding(10.0)
                .radius(12.0)
                .fill(c.layer_03)
                .child(
                    text(s.browser_feedback.clone())
                        .font(k.ty.body)
                        .color(c.text_base)
                        .wrap()
                        .w_full(),
                )
        } else {
            el()
        })
        .build(k);

    let edge_card = browser_card(
        "Microsoft Edge",
        "Edge",
        &s.browsers.edge,
        "Auto-launches Edge and injects the MV3 extension live via local CDP Extensions.loadUnpacked + creates a Desktop Reader shortcut.",
        s,
        k,
    );
    let chrome_card = browser_card(
        "Google Chrome",
        "Chrome",
        &s.browsers.chrome,
        "Auto-launches Chrome and injects the MV3 extension live via local CDP Extensions.loadUnpacked + creates a Desktop Reader shortcut.",
        s,
        k,
    );
    let firefox_card = browser_card(
        "Mozilla Firefox",
        "Firefox",
        &s.browsers.firefox,
        "Auto-launches Firefox with Marionette and installs the WebExtension directly via Mozilla Addon:Install.",
        s,
        k,
    );

    col()
        .w_full()
        .gap(12.0)
        .child(perm_card)
        .child(
            row()
                .w_full()
                .gap(12.0)
                .align(Align::Start)
                .child(col().grow(1.0).child(edge_card))
                .child(col().grow(1.0).child(chrome_card))
                .child(col().grow(1.0).child(firefox_card)),
        )
}
