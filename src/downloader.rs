use anyhow::{Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

use crate::config::{AppConfig, TranslatorBackend, curated_presets, vision_assets};

#[derive(Debug, Clone, Default)]
pub struct DownloadProgress {
    pub active: bool,
    pub stage: String,
    pub current_file: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub speed_mb_s: f32,
    pub files_done: usize,
    pub files_total: usize,
    pub finished: bool,
    pub error: Option<String>,
}

impl DownloadProgress {
    pub fn file_fraction(&self) -> f32 {
        if self.bytes_total == 0 {
            0.0
        } else {
            (self.bytes_done as f32 / self.bytes_total as f32).clamp(0.0, 1.0)
        }
    }

    pub fn overall_fraction(&self) -> f32 {
        if self.files_total == 0 {
            return if self.finished { 1.0 } else { 0.0 };
        }
        let base = self.files_done as f32 / self.files_total as f32;
        let step = self.file_fraction() / self.files_total as f32;
        (base + step).clamp(0.0, 1.0)
    }
}

pub async fn download_missing_assets<F>(cfg: &AppConfig, include_optional_ocr: bool, mut on_progress: F) -> Result<()>
where
    F: FnMut(DownloadProgress) + Send,
{
    let models_dir = PathBuf::from(&cfg.models_dir);
    let bin_dir = PathBuf::from(&cfg.bin_dir);
    std::fs::create_dir_all(&models_dir)?;
    std::fs::create_dir_all(&bin_dir)?;

    let client = Client::builder()
        .user_agent("UniversalMangaTranslator/0.1")
        .timeout(Duration::from_secs(1800))
        .build()?;

    let mut tasks: Vec<(String, String, PathBuf, bool)> = Vec::new();

    // 1. Ensure onnxruntime.dll + DirectML.dll exist in bin/
    if !bin_dir.join("onnxruntime.dll").exists() {
        tasks.push((
            "ONNX Runtime DirectML (GPU)".into(),
            "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/1.24.4".into(),
            bin_dir.join("ort_directml.nupkg"),
            true,
        ));
    }

    // 2. Ensure llama-server.exe exists (either LM Studio backend or portable ggml-org release)
    if cfg.backend == TranslatorBackend::ManagedLlamaServer && cfg.find_llama_server().is_none() {
        if let Ok(url) = resolve_latest_llama_cpp_windows_url(&client).await {
            tasks.push((
                "llama.cpp Portable GPU Runtime".into(),
                url,
                bin_dir.join("llama_cpp_win.zip"),
                true,
            ));
        }
    }

    // 3. Vision & OCR ONNX models
    for asset in vision_assets() {
        if !asset.required && !include_optional_ocr {
            continue;
        }
        let dst = models_dir.join(&asset.filename);
        if !dst.exists() {
            tasks.push((asset.filename.clone(), asset.url, dst, false));
        }
    }

    // 4. Translation GGUF model (if ManagedLlamaServer)
    if cfg.backend == TranslatorBackend::ManagedLlamaServer {
        let gguf_dst = PathBuf::from(&cfg.active_gguf_path);
        if !gguf_dst.exists() {
            let url = if !cfg.custom_gguf_url.trim().is_empty() {
                cfg.custom_gguf_url.trim().to_string()
            } else {
                curated_presets()
                    .into_iter()
                    .find(|p| p.id == cfg.selected_preset_id)
                    .map(|p| p.gguf_url)
                    .unwrap_or_else(|| curated_presets()[0].gguf_url.clone())
            };
            if !url.is_empty() {
                let name = gguf_dst
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("model.gguf")
                    .to_string();
                tasks.push((name, url, gguf_dst, false));
            }
        }
    }

    let total_files = tasks.len();
    for (idx, (label, url, dst, is_archive)) in tasks.into_iter().enumerate() {
        let tmp_path = dst.with_extension("part");
        let resp = client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("Failed to download {label} from {url}"))?;
        if !resp.status().is_success() {
            anyhow::bail!("HTTP {} downloading {label}", resp.status());
        }
        let total_bytes = resp.content_length().unwrap_or(0);
        let mut file = tokio::fs::File::create(&tmp_path).await?;
        let mut stream = resp.bytes_stream();

        let mut downloaded = 0u64;
        let t_start = Instant::now();
        let mut last_emit = Instant::now();

        on_progress(DownloadProgress {
            active: true,
            stage: "Downloading models & GPU runtime...".into(),
            current_file: label.clone(),
            bytes_done: 0,
            bytes_total: total_bytes,
            speed_mb_s: 0.0,
            files_done: idx,
            files_total: total_files,
            finished: false,
            error: None,
        });

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            file.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;

            if last_emit.elapsed() >= Duration::from_millis(90) {
                let secs = t_start.elapsed().as_secs_f32().max(0.05);
                let speed = (downloaded as f32 / (1024.0 * 1024.0)) / secs;
                on_progress(DownloadProgress {
                    active: true,
                    stage: "Downloading models & GPU runtime...".into(),
                    current_file: label.clone(),
                    bytes_done: downloaded,
                    bytes_total: total_bytes,
                    speed_mb_s: speed,
                    files_done: idx,
                    files_total: total_files,
                    finished: false,
                    error: None,
                });
                last_emit = Instant::now();
            }
        }
        file.flush().await?;
        drop(file);
        if dst.exists() {
            let _ = std::fs::remove_file(&dst);
        }
        std::fs::rename(&tmp_path, &dst)?;

        if is_archive {
            on_progress(DownloadProgress {
                active: true,
                stage: format!("Extracting {label}..."),
                current_file: label.clone(),
                bytes_done: total_bytes,
                bytes_total: total_bytes,
                speed_mb_s: 0.0,
                files_done: idx,
                files_total: total_files,
                finished: false,
                error: None,
            });
            extract_runtime_archive(&dst, &bin_dir)?;
            let _ = std::fs::remove_file(&dst);
        }
    }

    on_progress(DownloadProgress {
        active: false,
        stage: "All models & runtimes ready!".into(),
        current_file: String::new(),
        bytes_done: 1,
        bytes_total: 1,
        speed_mb_s: 0.0,
        files_done: total_files,
        files_total: total_files,
        finished: true,
        error: None,
    });

    Ok(())
}

async fn resolve_latest_llama_cpp_windows_url(client: &Client) -> Result<String> {
    let resp: serde_json::Value = client
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
        .send()
        .await?
        .json()
        .await?;
    let assets = resp["assets"].as_array().context("No assets in llama.cpp release")?;
    // Prefer vulkan-x64 (works on NVIDIA/AMD/Intel without CUDA DLL bloat) or win-cuda-x64
    for needle in ["bin-win-vulkan-x64.zip", "bin-win-cuda-12.4-x64.zip", "bin-win-avx2-x64.zip"] {
        for a in assets {
            if let Some(name) = a["name"].as_str()
                && name.contains(needle)
                && let Some(url) = a["browser_download_url"].as_str()
            {
                return Ok(url.to_string());
            }
        }
    }
    anyhow::bail!("No compatible Windows llama.cpp release zip found")
}

fn extract_runtime_archive(archive_path: &Path, bin_dir: &Path) -> Result<()> {
    let bytes = std::fs::read(archive_path)?;
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes))?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().replace('\\', "/");
        let file_name = name.rsplit('/').next().unwrap_or("");
        let keep = file_name.eq_ignore_ascii_case("onnxruntime.dll")
            || file_name.eq_ignore_ascii_case("DirectML.dll")
            || file_name.eq_ignore_ascii_case("llama-server.exe")
            || (file_name.ends_with(".dll") && (name.contains("win-x64") || !name.contains('/')));
        if keep && !file_name.is_empty() {
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf)?;
            std::fs::write(bin_dir.join(file_name), buf)?;
        }
    }
    Ok(())
}
