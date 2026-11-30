use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{Multipart, State},
    http::StatusCode,
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::process::{Child, Command, Stdio};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, RwLock, watch};
use tower_http::cors::{Any, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;

use crate::config::{AppConfig, TranslatorBackend};
use crate::pipeline::{TranslatePageResponse, TranslationPipeline};
use crate::telemetry::{GpuTelemetry, query_gpu_telemetry};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
mod win_job {
    use std::ffi::c_void;
    use std::process::Child;

    type Handle = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimitInfo {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimitInfo {
        basic_limit_information: BasicLimitInfo,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFO: u32 = 9;

    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
    }

    pub struct JobGuard(Handle);

    unsafe impl Send for JobGuard {}
    unsafe impl Sync for JobGuard {}

    impl JobGuard {
        /// Creates a Windows Job Object with KILL_ON_JOB_CLOSE and binds `child` to it
        /// so `llama-server.exe` can never orphan if the host process exits abruptly.
        pub fn attach(child: &Child) -> Option<Self> {
            use std::os::windows::io::AsRawHandle;
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info = ExtendedLimitInfo::default();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFO,
                    (&raw const info).cast(),
                    std::mem::size_of::<ExtendedLimitInfo>() as u32,
                );
                if ok == 0 {
                    CloseHandle(job);
                    return None;
                }
                let proc_handle = child.as_raw_handle();
                if AssignProcessToJobObject(job, proc_handle) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }
    }

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }
}

pub struct ServerStats {
    pub pages_translated: AtomicU64,
    pub total_latency_ms: AtomicU64,
}

impl Default for ServerStats {
    fn default() -> Self {
        Self {
            pages_translated: AtomicU64::new(0),
            total_latency_ms: AtomicU64::new(0),
        }
    }
}

pub struct ServerContext {
    pub cfg: RwLock<AppConfig>,
    pub pipeline: Arc<TranslationPipeline>,
    pub stats: ServerStats,
    pub telemetry: RwLock<GpuTelemetry>,
    pub llama_child: Mutex<Option<Child>>,
    #[cfg(target_os = "windows")]
    pub llama_job: Mutex<Option<win_job::JobGuard>>,
}

impl Drop for ServerContext {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.llama_child.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(target_os = "windows")]
        if let Ok(mut guard) = self.llama_job.lock() {
            let _ = guard.take();
        }
    }
}

static SERVER_LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();

fn server_lifecycle_lock() -> &'static AsyncMutex<()> {
    SERVER_LOCK.get_or_init(|| AsyncMutex::new(()))
}

fn kill_stale_llama_servers_on_port(port: u16) {
    #[cfg(target_os = "windows")]
    {
        let script = format!(
            "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" -ErrorAction SilentlyContinue | Where-Object {{ $_.CommandLine -match '--port\\s+{port}(\\s|$)' }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}"
        );
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000);
        let _ = cmd.status();
    }
    #[cfg(not(target_os = "windows"))]
    let _ = port;
}

#[derive(Serialize)]
struct HealthResponse {
    ok: bool,
    translator_enabled: bool,
    active_model: String,
    backend: String,
    vram_used_mb: u64,
    vram_total_mb: u64,
    pages_translated: u64,
    avg_latency_ms: u64,
}

#[derive(Deserialize)]
struct ConfigPatch {
    source_lang: Option<String>,
    reading_mode: Option<String>,
    translator_enabled: Option<bool>,
}

#[derive(Deserialize)]
struct ToggleRequest {
    enabled: bool,
}

pub struct ManagedLlama {
    pub child: Child,
    #[cfg(target_os = "windows")]
    pub job: Option<win_job::JobGuard>,
}

pub async fn start_managed_llama_if_needed(
    cfg: &AppConfig,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<Option<ManagedLlama>> {
    if cfg.backend != TranslatorBackend::ManagedLlamaServer {
        return Ok(None);
    }

    if *shutdown_rx.borrow() {
        anyhow::bail!("Server startup cancelled");
    }

    let llama_port = cfg.llama_port;
    tokio::task::spawn_blocking(move || kill_stale_llama_servers_on_port(llama_port))
        .await
        .ok();

    let bin = cfg
        .find_llama_server()
        .context("llama-server.exe not found; run model/runtime installer first")?;

    tracing::info!("Starting managed llama-server: {} ({})", bin.display(), cfg.active_gguf_path);

    let extra_dirs = AppConfig::llama_vendor_dirs(&bin);
    let vision_ready = cfg.is_managed_vision_ready();
    let attempt_modes: &[bool] = if vision_ready { &[true, false] } else { &[true] };

    for (attempt_idx, &offload_mmproj) in attempt_modes.iter().enumerate() {
        let mut attempt_cmd = Command::new(&bin);
        if let Some(parent) = bin.parent() {
            attempt_cmd.current_dir(parent);
        }
        if !extra_dirs.is_empty() {
            let mut paths = extra_dirs.clone();
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                attempt_cmd.env("PATH", joined);
            }
        }
        let args = build_llama_server_args(cfg, offload_mmproj);
        attempt_cmd.args(&args).stdout(Stdio::null()).stderr(Stdio::null());

        #[cfg(target_os = "windows")]
        attempt_cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let mut child = attempt_cmd
            .spawn()
            .with_context(|| format!("Failed to spawn {}", bin.display()))?;
        #[cfg(target_os = "windows")]
        let job = win_job::JobGuard::attach(&child);

        // Wait up to 45s (180 * 250ms) for /health while honoring immediate shutdown cancellation.
        let client = reqwest::Client::builder().timeout(Duration::from_secs(2)).build()?;
        let health_url = format!("http://{}:{}/health", cfg.server_host, cfg.llama_port);
        let mut exited_early = None;
        for _ in 0..180 {
            if *shutdown_rx.borrow() {
                let _ = child.kill();
                let _ = child.wait();
                anyhow::bail!("Server startup cancelled");
            }
            if let Ok(Some(status)) = child.try_wait() {
                exited_early = Some(status);
                break;
            }
            if let Ok(r) = client.get(&health_url).send().await
                && r.status().is_success()
            {
                tracing::info!(
                    "Managed llama-server ready on port {} (vision={vision_ready}, mmproj_offload={offload_mmproj})",
                    cfg.llama_port
                );
                return Ok(Some(ManagedLlama {
                    child,
                    #[cfg(target_os = "windows")]
                    job,
                }));
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
                _ = shutdown_rx.changed() => {
                    let _ = child.kill();
                    let _ = child.wait();
                    anyhow::bail!("Server startup cancelled");
                }
            }
        }

        if let Some(status) = exited_early {
            if vision_ready && offload_mmproj && attempt_idx + 1 < attempt_modes.len() {
                tracing::warn!(
                    "llama-server exited early with {status} while offloading mmproj; retrying with --no-mmproj-offload"
                );
                continue;
            }
            anyhow::bail!("llama-server exited early with {status}");
        }

        let _ = child.kill();
        let _ = child.wait();
        anyhow::bail!("Timed out waiting for llama-server readiness")
    }

    unreachable!("attempt_modes is never empty")
}

pub fn build_llama_server_args(cfg: &AppConfig, offload_mmproj: bool) -> Vec<String> {
    let vision = cfg.is_managed_vision_ready();
    let ctx_size = if vision { cfg.ctx_size.max(3072) } else { cfg.ctx_size };
    let parallel = if vision { "2" } else { "3" };
    let mut args = vec![
        "--host".into(),
        cfg.server_host.clone(),
        "--port".into(),
        cfg.llama_port.to_string(),
        "-m".into(),
        cfg.active_gguf_path.clone(),
        "--ctx-size".into(),
        ctx_size.to_string(),
        "-ngl".into(),
        cfg.n_gpu_layers.to_string(),
        "--cache-type-k".into(),
        cfg.kv_cache_type.clone(),
        "--cache-type-v".into(),
        cfg.kv_cache_type.clone(),
        "--flash-attn".into(),
        "on".into(),
        "--parallel".into(),
        parallel.into(),
    ];
    if vision {
        args.push("--mmproj".into());
        args.push(cfg.active_mmproj_path.clone());
        args.push("--jinja".into());
        if !offload_mmproj {
            args.push("--no-mmproj-offload".into());
        }
    }
    args
}

pub async fn run_http_server(
    cfg: AppConfig,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<()> {
    let _lifecycle_guard = server_lifecycle_lock().lock().await;
    if *shutdown_rx.borrow() {
        return Ok(());
    }

    let llama = start_managed_llama_if_needed(&cfg, &mut shutdown_rx).await?;
    let (llama_child, _llama_job) = match llama {
        Some(m) => (
            Some(m.child),
            #[cfg(target_os = "windows")]
            m.job,
        ),
        None => (
            None,
            #[cfg(target_os = "windows")]
            None,
        ),
    };

    let cfg_for_load = cfg.clone();
    let pipeline = tokio::task::spawn_blocking(move || TranslationPipeline::load(&cfg_for_load))
        .await
        .context("TranslationPipeline::load task panicked")??;

    if *shutdown_rx.borrow() {
        if let Some(mut c) = llama_child {
            let _ = c.kill();
            let _ = c.wait();
        }
        return Ok(());
    }

    let initial_tel = tokio::task::spawn_blocking(query_gpu_telemetry).await.unwrap_or_default();
    let ctx = Arc::new(ServerContext {
        cfg: RwLock::new(cfg.clone()),
        pipeline,
        stats: ServerStats::default(),
        telemetry: RwLock::new(initial_tel),
        llama_child: Mutex::new(llama_child),
        #[cfg(target_os = "windows")]
        llama_job: Mutex::new(_llama_job),
    });

    // Background telemetry updater so `/health` responds in <1ms without spawning `nvidia-smi` per request
    let ctx_tel = ctx.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(3));
        loop {
            interval.tick().await;
            if let Ok(tel) = tokio::task::spawn_blocking(query_gpu_telemetry).await {
                *ctx_tel.telemetry.write().await = tel;
            }
        }
    });

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/health", get(handle_health))
        .route("/v1/translate-page", post(handle_translate_page))
        .route("/v1/config", post(handle_config))
        .route("/v1/toggle", post(handle_toggle))
        .layer(RequestBodyLimitLayer::new(32 * 1024 * 1024))
        .layer(cors)
        .with_state(ctx.clone());

    let addr: SocketAddr = format!("{}:{}", cfg.server_host, cfg.server_port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Universal Manga Translator API listening on http://{addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            while !*shutdown_rx.borrow() {
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await?;

    Ok(())
}

async fn handle_health(State(ctx): State<Arc<ServerContext>>) -> Json<HealthResponse> {
    let cfg = ctx.cfg.read().await;
    let tel = ctx.telemetry.read().await.clone();
    let pages = ctx.stats.pages_translated.load(Ordering::Relaxed);
    let total_ms = ctx.stats.total_latency_ms.load(Ordering::Relaxed);
    let avg = if pages > 0 { total_ms / pages } else { 0 };

    let active_model = match cfg.backend {
        TranslatorBackend::ManagedLlamaServer => cfg.selected_preset_id.clone(),
        TranslatorBackend::LmStudio => cfg.lm_studio_model.clone(),
    };

    Json(HealthResponse {
        ok: true,
        translator_enabled: cfg.translator_enabled,
        active_model,
        backend: format!("{:?}", cfg.backend),
        vram_used_mb: tel.vram_used_mb,
        vram_total_mb: tel.vram_total_mb,
        pages_translated: pages,
        avg_latency_ms: avg,
    })
}

async fn handle_toggle(
    State(ctx): State<Arc<ServerContext>>,
    Json(req): Json<ToggleRequest>,
) -> Json<serde_json::Value> {
    let mut cfg = ctx.cfg.write().await;
    cfg.translator_enabled = req.enabled;
    let _ = cfg.save();
    tracing::info!("Master translator toggled: {}", req.enabled);
    Json(serde_json::json!({ "ok": true, "translator_enabled": req.enabled }))
}

async fn handle_config(
    State(ctx): State<Arc<ServerContext>>,
    Json(patch): Json<ConfigPatch>,
) -> Json<serde_json::Value> {
    let mut cfg = ctx.cfg.write().await;
    if let Some(lang) = patch.source_lang {
        cfg.default_source_lang = lang;
    }
    if let Some(mode) = patch.reading_mode {
        cfg.default_reading_mode = mode;
    }
    if let Some(en) = patch.translator_enabled {
        cfg.translator_enabled = en;
    }
    let _ = cfg.save();
    Json(serde_json::json!({ "ok": true, "translator_enabled": cfg.translator_enabled }))
}

async fn handle_translate_page(
    State(ctx): State<Arc<ServerContext>>,
    mut multipart: Multipart,
) -> Result<Json<TranslatePageResponse>, (StatusCode, String)> {
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut source_lang = String::from("auto");
    let mut reading_mode = String::from("auto");

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "image" => {
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                image_bytes = Some(data.to_vec());
            }
            "source_lang" => {
                if let Ok(v) = field.text().await {
                    source_lang = v;
                }
            }
            "reading_mode" => {
                if let Ok(v) = field.text().await {
                    reading_mode = v;
                }
            }
            _ => {}
        }
    }

    let bytes = image_bytes.ok_or((StatusCode::BAD_REQUEST, "Missing image field".to_string()))?;
    let cfg_snap = ctx.cfg.read().await.clone();
    if !cfg_snap.translator_enabled {
        return Ok(Json(TranslatePageResponse {
            width: 0,
            height: 0,
            bubbles: Vec::new(),
            elapsed_ms: 0,
            cache_hit: false,
        }));
    }

    let res = ctx
        .pipeline
        .translate_image_bytes(&cfg_snap, &bytes, &source_lang, &reading_mode)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    ctx.stats.pages_translated.fetch_add(1, Ordering::Relaxed);
    ctx.stats.total_latency_ms.fetch_add(res.elapsed_ms, Ordering::Relaxed);

    tracing::info!(
        "Translated {}x{} ({}, {}) -> {} bubbles in {} ms (cache={})",
        res.width,
        res.height,
        source_lang,
        reading_mode,
        res.bubbles.len(),
        res.elapsed_ms,
        res.cache_hit
    );

    Ok(Json(res))
}

#[cfg(test)]
mod tests {
    use crate::config::{AppConfig, TranslatorBackend};

    #[test]
    fn managed_llama_args_include_mmproj_only_when_vision_ready() {
        let dir = std::env::temp_dir().join(format!("umt_srv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = AppConfig::default_with_base(&dir);
        cfg.backend = TranslatorBackend::ManagedLlamaServer;

        let text_args = super::build_llama_server_args(&cfg, true);
        assert!(!text_args.iter().any(|a| a == "--mmproj"));

        let gguf = dir.join("LFM3-Omni-2B-Abliter8-Q4_K_M.gguf");
        let mmproj = dir.join("mmproj-LFM3-Omni-2B-Abliter8-BF16.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        std::fs::write(&mmproj, b"GGUF").unwrap();
        cfg.selected_preset_id = "lfm3-omni-2b-abliterated-managed".into();
        cfg.active_gguf_path = gguf.to_string_lossy().into_owned();
        cfg.active_mmproj_path = mmproj.to_string_lossy().into_owned();

        let vis_args = super::build_llama_server_args(&cfg, true);
        assert!(vis_args.windows(2).any(|w| w[0] == "--mmproj" && w[1] == cfg.active_mmproj_path));
        assert!(vis_args.iter().any(|a| a == "--jinja"));
        assert!(!vis_args.iter().any(|a| a == "--no-mmproj-offload"));

        let fallback_args = super::build_llama_server_args(&cfg, false);
        assert!(fallback_args.iter().any(|a| a == "--no-mmproj-offload"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn windows_job_object_attaches_and_kills_on_drop() {
        let child = std::process::Command::new("cmd")
            .args(["/C", "timeout", "/T", "10", "/NOBREAK"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn cmd");
        let job = super::win_job::JobGuard::attach(&child);
        assert!(job.is_some(), "JobGuard::attach should succeed on Windows x64");
        drop(job);
    }
}
