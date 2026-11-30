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

pub async fn download_missing_assets<F>(
    cfg: &mut AppConfig,
    include_optional_ocr: bool,
    mut on_progress: F,
) -> Result<()>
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

    // 4. Translation GGUF model & optional Vision mmproj (if ManagedLlamaServer)
    if cfg.backend == TranslatorBackend::ManagedLlamaServer {
        if cfg.selected_preset_id == "custom-url" || !cfg.custom_gguf_url.trim().is_empty() {
            resolve_custom_hf_targets(&client, cfg, &models_dir).await?;
        }

        let gguf_dst = PathBuf::from(&cfg.active_gguf_path);
        if !gguf_dst.exists() {
            let url = if cfg.selected_preset_id == "custom-url"
                && !cfg.custom_gguf_url.trim().is_empty()
            {
                AppConfig::normalize_hf_url(&cfg.custom_gguf_url)
            } else {
                curated_presets()
                    .into_iter()
                    .find(|p| p.id == cfg.selected_preset_id)
                    .map(|p| p.gguf_url)
                    .filter(|u| !u.trim().is_empty())
                    .or_else(|| {
                        (!cfg.custom_gguf_url.trim().is_empty())
                            .then(|| AppConfig::normalize_hf_url(&cfg.custom_gguf_url))
                    })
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

        // Resolve and download mmproj when preset or custom URL uses vision multimodal
        let preset_mmproj = curated_presets()
            .into_iter()
            .find(|p| p.id == cfg.selected_preset_id)
            .and_then(|p| Some((p.mmproj_url?, p.mmproj_filename?)));

        let mmproj_spec: Option<(String, PathBuf)> = if cfg.selected_preset_id == "custom-url" {
            let norm_mm = AppConfig::normalize_hf_url(&cfg.custom_mmproj_url);
            if !norm_mm.is_empty() {
                let fname = AppConfig::filename_from_url(&norm_mm, "mmproj.gguf");
                let dst = if !cfg.active_mmproj_path.trim().is_empty() {
                    PathBuf::from(&cfg.active_mmproj_path)
                } else {
                    models_dir.join(&fname)
                };
                cfg.active_mmproj_path = dst.to_string_lossy().into_owned();
                Some((norm_mm, dst))
            } else {
                None
            }
        } else if let Some((mm_url, mm_fname)) = preset_mmproj {
            let dst = models_dir.join(&mm_fname);
            cfg.active_mmproj_path = dst.to_string_lossy().into_owned();
            Some((mm_url, dst))
        } else if !cfg.custom_mmproj_url.trim().is_empty() {
            let norm_mm = AppConfig::normalize_hf_url(&cfg.custom_mmproj_url);
            let fname = AppConfig::filename_from_url(&norm_mm, "mmproj.gguf");
            let dst = models_dir.join(&fname);
            cfg.active_mmproj_path = dst.to_string_lossy().into_owned();
            Some((norm_mm, dst))
        } else {
            None
        };

        if let Some((mm_url, mm_dst)) = mmproj_spec
            && !mm_dst.exists()
            && !mm_url.is_empty()
        {
            let name = mm_dst
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("mmproj.gguf")
                .to_string();
            tasks.push((name, mm_url, mm_dst, false));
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
            anyhow::bail!("HTTP {} downloading {label} from {url}", resp.status());
        }
        if let Some(ct) = resp.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok())
            && ct.to_ascii_lowercase().contains("text/html")
        {
            anyhow::bail!(
                "URL returned an HTML page instead of a binary file for {label}. For Hugging Face links, make sure it points to /resolve/ or click Fetch with a repo URL."
            );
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
        if dst.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            let mut magic = [0u8; 4];
            let mut f = std::fs::File::open(&tmp_path)?;
            if f.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
                let _ = std::fs::remove_file(&tmp_path);
                anyhow::bail!("Downloaded file {label} is not a valid GGUF binary (missing GGUF header)");
            }
        }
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

fn is_direct_gguf_url(url: &str) -> bool {
    let clean = url.split(['?', '#']).next().unwrap_or(url);
    clean.to_ascii_lowercase().ends_with(".gguf")
}

pub fn pick_best_gguf_sibling(filenames: &[String]) -> Option<String> {
    let models: Vec<&String> = filenames
        .iter()
        .filter(|f| {
            let low = f.to_ascii_lowercase();
            low.ends_with(".gguf") && !low.contains("mmproj")
        })
        .collect();
    for needle in ["q4_k_m", "q4_k_s", "iq4_xs", "iq4_nl", "q5_k_m", "q5_k_s", "q6_k", "q8_0"] {
        if let Some(found) = models.iter().find(|f| f.to_ascii_lowercase().contains(needle)) {
            return Some((*found).clone());
        }
    }
    models.first().map(|f| (*f).clone())
}

pub fn pick_best_mmproj_sibling(filenames: &[String]) -> Option<String> {
    let projs: Vec<&String> = filenames
        .iter()
        .filter(|f| {
            let low = f.to_ascii_lowercase();
            low.ends_with(".gguf") && low.contains("mmproj")
        })
        .collect();
    for needle in ["bf16", "f16", "q8_0", "f32"] {
        if let Some(found) = projs.iter().find(|f| f.to_ascii_lowercase().contains(needle)) {
            return Some((*found).clone());
        }
    }
    projs.first().map(|f| (*f).clone())
}

async fn fetch_hf_repo_gguf_siblings(client: &Client, repo: &str) -> Result<Vec<String>> {
    let api_url = format!("https://huggingface.co/api/models/{repo}");
    let resp: serde_json::Value = client
        .get(&api_url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .with_context(|| format!("Failed to inspect Hugging Face repo {repo}"))?
        .error_for_status()
        .with_context(|| format!("Hugging Face API rejected repo {repo}"))?
        .json()
        .await?;
    let files = resp["siblings"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item["rfilename"].as_str().map(ToString::to_string))
                .filter(|f| f.to_ascii_lowercase().ends_with(".gguf"))
                .collect()
        })
        .unwrap_or_default();
    Ok(files)
}

async fn resolve_custom_hf_targets(
    client: &Client,
    cfg: &mut AppConfig,
    models_dir: &Path,
) -> Result<()> {
    let raw = cfg.custom_gguf_url.trim().to_string();
    if raw.is_empty() {
        return Ok(());
    }
    let norm = AppConfig::normalize_hf_url(&raw);
    cfg.custom_gguf_url = norm.clone();

    if cfg.selected_preset_id != "custom-url" {
        return Ok(());
    }

    let mut cached_siblings: Option<Vec<String>> = None;
    let resolved_gguf_url = if is_direct_gguf_url(&norm) {
        norm.clone()
    } else if let Some(repo) = AppConfig::parse_hf_repo_from_url(&norm) {
        let siblings = fetch_hf_repo_gguf_siblings(client, &repo).await?;
        let chosen = pick_best_gguf_sibling(&siblings).with_context(|| {
            format!("No .gguf model files found in Hugging Face repo '{repo}'")
        })?;
        cached_siblings = Some(siblings);
        let url = format!("https://huggingface.co/{repo}/resolve/main/{chosen}");
        cfg.custom_gguf_url = url.clone();
        url
    } else {
        anyhow::bail!(
            "Custom URL does not end in .gguf and is not a recognized Hugging Face repo: {norm}"
        );
    };

    let gguf_fname = AppConfig::filename_from_url(&resolved_gguf_url, "custom-model.gguf");
    cfg.active_gguf_path = models_dir.join(&gguf_fname).to_string_lossy().into_owned();

    // Auto-discover mmproj if user left Custom mmproj URL empty and repo contains mmproj-*.gguf
    if !cfg.custom_mmproj_url.trim().is_empty() {
        let norm_mm = AppConfig::normalize_hf_url(&cfg.custom_mmproj_url);
        cfg.custom_mmproj_url = norm_mm.clone();
        let mm_fname = AppConfig::filename_from_url(&norm_mm, "mmproj.gguf");
        cfg.active_mmproj_path = models_dir.join(&mm_fname).to_string_lossy().into_owned();
    } else if let Some(repo) = AppConfig::parse_hf_repo_from_url(&resolved_gguf_url) {
        let siblings = match cached_siblings {
            Some(s) => Ok(s),
            None => fetch_hf_repo_gguf_siblings(client, &repo).await,
        };
        if let Ok(files) = siblings
            && let Some(mm_rel) = pick_best_mmproj_sibling(&files)
        {
            let mm_url = format!("https://huggingface.co/{repo}/resolve/main/{mm_rel}");
            let mm_fname = AppConfig::filename_from_url(&mm_url, "mmproj.gguf");
            cfg.custom_mmproj_url = mm_url;
            cfg.active_mmproj_path = models_dir.join(&mm_fname).to_string_lossy().into_owned();
        } else {
            cfg.active_mmproj_path.clear();
        }
    } else {
        cfg.active_mmproj_path.clear();
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_best_gguf_and_mmproj_from_hf_siblings() {
        let files = vec![
            "README.md".to_string(),
            "mmproj-LFM3-Omni-2B-Abliter8-F16.gguf".to_string(),
            "mmproj-LFM3-Omni-2B-Abliter8-BF16.gguf".to_string(),
            "LFM3-Omni-2B-Abliter8-Q8_0.gguf".to_string(),
            "LFM3-Omni-2B-Abliter8-Q4_K_M.gguf".to_string(),
        ];
        assert_eq!(
            pick_best_gguf_sibling(&files).as_deref(),
            Some("LFM3-Omni-2B-Abliter8-Q4_K_M.gguf")
        );
        assert_eq!(
            pick_best_mmproj_sibling(&files).as_deref(),
            Some("mmproj-LFM3-Omni-2B-Abliter8-BF16.gguf")
        );
    }

    #[test]
    fn direct_gguf_url_detection_ignores_query_params() {
        assert!(is_direct_gguf_url(
            "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf?download=true"
        ));
        assert!(!is_direct_gguf_url(
            "https://huggingface.co/abliter8-ai/lfm3-2b-omni-abliter8-gguf"
        ));
    }
}
