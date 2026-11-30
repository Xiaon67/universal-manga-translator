use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum TranslatorBackend {
    ManagedLlamaServer,
    LmStudio,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum GpuProfile {
    AllGpuUnder2Gb,
    EcoCpuOcrGpuLlm,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPreset {
    pub id: String,
    pub name: String,
    pub description: String,
    pub gguf_url: String,
    pub gguf_filename: String,
    #[serde(default)]
    pub mmproj_url: Option<String>,
    #[serde(default)]
    pub mmproj_filename: Option<String>,
    #[serde(default)]
    pub supports_vision: bool,
    pub approx_size_mb: u64,
    pub est_vram_mb: u64,
    pub uncensored: bool,
    pub is_lm_studio: bool,
}

pub fn curated_presets() -> Vec<ModelPreset> {
    vec![
        ModelPreset {
            id: "hy-mt-1.8b-abliterated".into(),
            name: "HY-MT1.5 1.8B Abliterated (Default - Uncensored 18+)".into(),
            description: "Best quality CJK/33-lang translation, abliterated for 18+ manga, ~1.35 GB LLM VRAM".into(),
            gguf_url: "https://huggingface.co/mradermacher/Huihui-HY-MT1.5-1.8B-abliterated-GGUF/resolve/main/Huihui-HY-MT1.5-1.8B-abliterated.Q4_K_M.gguf".into(),
            gguf_filename: "Huihui-HY-MT1.5-1.8B-abliterated.Q4_K_M.gguf".into(),
            mmproj_url: None,
            mmproj_filename: None,
            supports_vision: false,
            approx_size_mb: 1081,
            est_vram_mb: 1400,
            uncensored: true,
            is_lm_studio: false,
        },
        ModelPreset {
            id: "hy-mt-1.8b-iq4".into(),
            name: "HY-MT1.5 1.8B Abliterated IQ4_XS (Ultra-Low VRAM)".into(),
            description: "Smaller 4-bit quant (~993 MB), leaves extra VRAM headroom for All-GPU OCR".into(),
            gguf_url: "https://huggingface.co/mradermacher/Huihui-HY-MT1.5-1.8B-abliterated-GGUF/resolve/main/Huihui-HY-MT1.5-1.8B-abliterated.IQ4_XS.gguf".into(),
            gguf_filename: "Huihui-HY-MT1.5-1.8B-abliterated.IQ4_XS.gguf".into(),
            mmproj_url: None,
            mmproj_filename: None,
            supports_vision: false,
            approx_size_mb: 993,
            est_vram_mb: 1280,
            uncensored: true,
            is_lm_studio: false,
        },
        ModelPreset {
            id: "hy-mt3-1.8b-official".into(),
            name: "Tencent Hy-MT3 1.8B Q4_K_M (Newest v3 • 102 Languages)".into(),
            description: "Latest Tencent Hunyuan MT3 1.8B with improved OCR-cascaded game/comic localization (~1.29 GB)".into(),
            gguf_url: "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf".into(),
            gguf_filename: "Hy-MT3-1.8B-Q4_K_M.gguf".into(),
            mmproj_url: None,
            mmproj_filename: None,
            supports_vision: false,
            approx_size_mb: 1286,
            est_vram_mb: 1620,
            uncensored: false,
            is_lm_studio: false,
        },
        ModelPreset {
            id: "lfm3-omni-2b-abliterated-managed".into(),
            name: "LFM3-Omni 2B Abliterated Vision (Standalone llama.cpp • Uncensored 18+)".into(),
            description: "Runs natively inside managed llama-server with --mmproj vision projector (no LM Studio needed, enables Whole-Page Vision & Crop Rescue)".into(),
            gguf_url: "https://huggingface.co/abliter8-ai/lfm3-2b-omni-abliter8-gguf/resolve/main/LFM3-Omni-2B-Abliter8-Q4_K_M.gguf".into(),
            gguf_filename: "LFM3-Omni-2B-Abliter8-Q4_K_M.gguf".into(),
            mmproj_url: Some("https://huggingface.co/abliter8-ai/lfm3-2b-omni-abliter8-gguf/resolve/main/mmproj-LFM3-Omni-2B-Abliter8-BF16.gguf".into()),
            mmproj_filename: Some("mmproj-LFM3-Omni-2B-Abliter8-BF16.gguf".into()),
            supports_vision: true,
            approx_size_mb: 1955,
            est_vram_mb: 2450,
            uncensored: true,
            is_lm_studio: false,
        },
        ModelPreset {
            id: "hy-mt-1.8b-official".into(),
            name: "Tencent HY-MT1.5 1.8B Official Q4_K_M".into(),
            description: "Official Tencent 33-language translation GGUF (~1.08 GB)".into(),
            gguf_url: "https://huggingface.co/tencent/HY-MT1.5-1.8B-GGUF/resolve/main/HY-MT1.5-1.8B-Q4_K_M.gguf".into(),
            gguf_filename: "HY-MT1.5-1.8B-Q4_K_M.gguf".into(),
            mmproj_url: None,
            mmproj_filename: None,
            supports_vision: false,
            approx_size_mb: 1081,
            est_vram_mb: 1400,
            uncensored: false,
            is_lm_studio: false,
        },
        ModelPreset {
            id: "qwen3-0.6b-q8".into(),
            name: "Qwen3 0.6B Q8_0 (Ultra-Fast <1GB Total VRAM)".into(),
            description: "Tiny 640 MB model for ultra-fast translation on <2GB GPUs".into(),
            gguf_url: "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf".into(),
            gguf_filename: "Qwen3-0.6B-Q8_0.gguf".into(),
            mmproj_url: None,
            mmproj_filename: None,
            supports_vision: false,
            approx_size_mb: 640,
            est_vram_mb: 850,
            uncensored: false,
            is_lm_studio: false,
        },
        ModelPreset {
            id: "lm-studio-lfm3".into(),
            name: "External LM Studio Server (Optional)".into(),
            description: "Connect to external LM Studio at http://127.0.0.1:1234 if you prefer managing models outside the app".into(),
            gguf_url: String::new(),
            gguf_filename: "lfm3-omni-2b".into(),
            mmproj_url: None,
            mmproj_filename: None,
            supports_vision: true,
            approx_size_mb: 0,
            est_vram_mb: 1950,
            uncensored: true,
            is_lm_studio: true,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionAsset {
    pub id: String,
    pub filename: String,
    pub url: String,
    pub approx_size_mb: u64,
    pub required: bool,
}

pub fn vision_assets() -> Vec<VisionAsset> {
    vec![
        VisionAsset {
            id: "comic-detector".into(),
            filename: "comic-text-detector.onnx".into(),
            url: "https://huggingface.co/mayocream/comic-text-detector-onnx/resolve/main/comic-text-detector.onnx".into(),
            approx_size_mb: 90,
            required: true,
        },
        VisionAsset {
            id: "ppocr-v3-det".into(),
            filename: "ppocr_v3_det.onnx".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/detection/v3/det.onnx".into(),
            approx_size_mb: 3,
            required: true,
        },
        VisionAsset {
            id: "ppocr-det".into(),
            filename: "ppocr_v5_det.onnx".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/detection/v5/det.onnx".into(),
            approx_size_mb: 84,
            required: false,
        },
        VisionAsset {
            id: "ppocr-zh-ja-rec".into(),
            filename: "ppocr_v5_zh_rec.onnx".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/rec.onnx".into(),
            approx_size_mb: 81,
            required: true,
        },
        VisionAsset {
            id: "ppocr-zh-ja-dict".into(),
            filename: "ppocr_v5_zh_dict.txt".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/dict.txt".into(),
            approx_size_mb: 1,
            required: true,
        },
        VisionAsset {
            id: "ppocr-ko-rec".into(),
            filename: "ppocr_v5_ko_rec.onnx".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/rec.onnx".into(),
            approx_size_mb: 13,
            required: true,
        },
        VisionAsset {
            id: "ppocr-ko-dict".into(),
            filename: "ppocr_v5_ko_dict.txt".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/dict.txt".into(),
            approx_size_mb: 1,
            required: true,
        },
        VisionAsset {
            id: "ppocr-en-rec".into(),
            filename: "ppocr_v5_en_rec.onnx".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx".into(),
            approx_size_mb: 8,
            required: false,
        },
        VisionAsset {
            id: "ppocr-en-dict".into(),
            filename: "ppocr_v5_en_dict.txt".into(),
            url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt".into(),
            approx_size_mb: 1,
            required: false,
        },
        VisionAsset {
            id: "manga-ocr-enc".into(),
            filename: "manga_ocr_encoder_int8.onnx".into(),
            url: "https://huggingface.co/onnx-community/manga-ocr-base-ONNX/resolve/main/onnx/encoder_model_int8.onnx".into(),
            approx_size_mb: 83,
            required: false,
        },
        VisionAsset {
            id: "manga-ocr-dec".into(),
            filename: "manga_ocr_decoder_int8.onnx".into(),
            url: "https://huggingface.co/onnx-community/manga-ocr-base-ONNX/resolve/main/onnx/decoder_model_int8.onnx".into(),
            approx_size_mb: 28,
            required: false,
        },
        VisionAsset {
            id: "manga-ocr-vocab".into(),
            filename: "manga_ocr_vocab.txt".into(),
            url: "https://huggingface.co/kha-white/manga-ocr-base/resolve/main/vocab.txt".into(),
            approx_size_mb: 1,
            required: false,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub first_run_completed: bool,
    pub server_host: String,
    pub server_port: u16,
    pub llama_port: u16,
    pub backend: TranslatorBackend,
    pub gpu_profile: GpuProfile,
    pub selected_preset_id: String,
    pub custom_gguf_url: String,
    #[serde(default)]
    pub custom_mmproj_url: String,
    pub active_gguf_path: String,
    #[serde(default)]
    pub active_mmproj_path: String,
    pub lm_studio_endpoint: String,
    pub lm_studio_model: String,
    pub enable_vlm_crop_rescue: bool,
    pub default_source_lang: String,
    pub default_reading_mode: String,
    pub ctx_size: u32,
    pub n_gpu_layers: i32,
    pub kv_cache_type: String,
    pub allow_nsfw_translation: bool,
    pub translator_enabled: bool,
    pub whole_page_vlm_mode: bool,
    pub models_dir: String,
    pub bin_dir: String,
    pub extension_dir: String,
}

impl AppConfig {
    pub fn resolve_base_dir() -> PathBuf {
        if let Ok(exe) = std::env::current_exe()
            && let Some(parent) = exe.parent()
        {
            // If running from project root or portable folder with models/ alongside exe
            if parent.join("models").exists() || parent.join("Cargo.toml").exists() {
                return parent.to_path_buf();
            }
            // If running from target/release or target/debug inside project
            if let Some(p2) = parent.parent().and_then(|p| p.parent())
                && p2.join("Cargo.toml").exists()
            {
                return p2.to_path_buf();
            }
        }
        if let Ok(cwd) = std::env::current_dir()
            && cwd.join("Cargo.toml").exists()
        {
            return cwd;
        }
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("UniversalMangaTranslator")
    }

    #[allow(dead_code)]
    pub fn config_file_path() -> PathBuf {
        Self::resolve_base_dir().join("config.json")
    }

    pub fn default_with_base(base: &Path) -> Self {
        let models_dir = base.join("models");
        let bin_dir = base.join("bin");
        let extension_dir = base.join("extension_dist");
        let default_preset = &curated_presets()[0];
        Self {
            first_run_completed: false,
            server_host: "127.0.0.1".into(),
            server_port: 8765,
            llama_port: 8766,
            backend: TranslatorBackend::ManagedLlamaServer,
            gpu_profile: GpuProfile::AllGpuUnder2Gb,
            selected_preset_id: default_preset.id.clone(),
            custom_gguf_url: String::new(),
            custom_mmproj_url: String::new(),
            active_gguf_path: models_dir.join(&default_preset.gguf_filename).to_string_lossy().into_owned(),
            active_mmproj_path: String::new(),
            lm_studio_endpoint: "http://127.0.0.1:1234/v1/chat/completions".into(),
            lm_studio_model: "lfm3-omni-2b".into(),
            enable_vlm_crop_rescue: false,
            default_source_lang: "auto".into(),
            default_reading_mode: "auto".into(),
            ctx_size: 1536,
            n_gpu_layers: 99,
            kv_cache_type: "q8_0".into(),
            allow_nsfw_translation: true,
            translator_enabled: true,
            whole_page_vlm_mode: false,
            models_dir: models_dir.to_string_lossy().into_owned(),
            bin_dir: bin_dir.to_string_lossy().into_owned(),
            extension_dir: extension_dir.to_string_lossy().into_owned(),
        }
    }

    pub fn load_or_default() -> Self {
        let base = Self::resolve_base_dir();
        let cfg_path = base.join("config.json");
        if let Ok(raw) = std::fs::read_to_string(&cfg_path)
            && let Ok(parsed) = serde_json::from_str::<Self>(raw.trim_start_matches('\u{feff}'))
        {
            return parsed;
        }
        Self::default_with_base(&base)
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let base = Self::resolve_base_dir();
        std::fs::create_dir_all(&base)?;
        std::fs::create_dir_all(&self.models_dir)?;
        std::fs::create_dir_all(&self.bin_dir)?;
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(base.join("config.json"), json)?;
        Ok(())
    }

    pub fn normalize_hf_url(raw: &str) -> String {
        let mut s = raw.trim().to_string();
        if s.contains("huggingface.co/") && s.contains("/blob/") {
            s = s.replacen("/blob/", "/resolve/", 1);
        }
        s
    }

    pub fn filename_from_url(url: &str, fallback: &str) -> String {
        let without_query = url.split('?').next().unwrap_or(url).trim_end_matches('/');
        let candidate = without_query
            .rsplit('/')
            .next()
            .unwrap_or(fallback)
            .trim();
        let clean: String = candidate
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
            .collect();
        if clean.is_empty() || !clean.to_lowercase().ends_with(".gguf") {
            fallback.to_string()
        } else {
            clean
        }
    }

    /// Extracts `org/repo` from a Hugging Face model URL (e.g. `https://huggingface.co/org/repo/resolve/main/file.gguf`).
    pub fn parse_hf_repo_from_url(url: &str) -> Option<String> {
        let idx = url.find("huggingface.co/")?;
        let rest = &url[idx + "huggingface.co/".len()..];
        let mut parts = rest.split('/').filter(|p| !p.is_empty());
        let org = parts.next()?;
        let repo = parts.next()?;
        if matches!(org, "spaces" | "datasets" | "api" | "docs") {
            return None;
        }
        Some(format!("{org}/{repo}"))
    }

    pub fn is_managed_vision_ready(&self) -> bool {
        self.backend == TranslatorBackend::ManagedLlamaServer
            && !self.active_mmproj_path.trim().is_empty()
            && Path::new(&self.active_mmproj_path).exists()
    }

    pub fn preset_mmproj_required(&self) -> bool {
        if !self.active_mmproj_path.trim().is_empty() {
            return true;
        }
        curated_presets()
            .into_iter()
            .find(|p| p.id == self.selected_preset_id)
            .is_some_and(|p| p.mmproj_url.is_some())
    }

    pub fn models_ready(&self) -> bool {
        let mdir = Path::new(&self.models_dir);
        let vision_ok = vision_assets()
            .into_iter()
            .filter(|a| a.required)
            .all(|a| mdir.join(&a.filename).exists());
        let llm_ok = match self.backend {
            TranslatorBackend::LmStudio => true,
            TranslatorBackend::ManagedLlamaServer => {
                let gguf_ok = Path::new(&self.active_gguf_path).exists();
                let mmproj_ok = if self.preset_mmproj_required() {
                    !self.active_mmproj_path.trim().is_empty()
                        && Path::new(&self.active_mmproj_path).exists()
                } else {
                    true
                };
                gguf_ok && mmproj_ok
            }
        };
        vision_ok && llm_ok
    }

    pub fn find_llama_server(&self) -> Option<PathBuf> {
        let local_bin = Path::new(&self.bin_dir).join("llama-server.exe");
        if local_bin.exists() {
            return Some(local_bin);
        }
        // Check LM Studio bundled CUDA13 / Vulkan backends on the user's PC
        if let Some(home) = dirs::home_dir() {
            let backends = home.join(".lmstudio").join("extensions").join("backends");
            if let Ok(entries) = std::fs::read_dir(&backends) {
                let mut candidates: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path().join("llama-server.exe"))
                    .filter(|p| p.exists())
                    .collect();
                // Prefer nvidia-cuda13 > nvidia-cuda12 > vulkan > avx2, and newest version within tier
                candidates.sort_by(|a, b| {
                    let tier = |p: &PathBuf| {
                        let s = p.to_string_lossy().to_lowercase();
                        if s.contains("cuda13") {
                            0
                        } else if s.contains("cuda12") {
                            1
                        } else if s.contains("cuda") {
                            2
                        } else if s.contains("vulkan") {
                            3
                        } else {
                            4
                        }
                    };
                    tier(a).cmp(&tier(b)).then_with(|| b.cmp(a))
                });
                if let Some(best) = candidates.into_iter().next() {
                    return Some(best);
                }
            }
        }
        None
    }

    pub fn llama_vendor_dirs(bin_path: &Path) -> Vec<PathBuf> {
        let mut dirs_out = Vec::new();
        let Some(parent) = bin_path.parent() else {
            return dirs_out;
        };
        dirs_out.push(parent.to_path_buf());
        let manifest = parent.join("backend-manifest.json");
        if let Ok(raw) = std::fs::read_to_string(&manifest)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(pkgs) = val["vendor_lib_package_names"].as_array()
            && let Some(backends_root) = parent.parent()
        {
            for pkg in pkgs {
                if let Some(name) = pkg.as_str() {
                    let p = backends_root.join("vendor").join(name);
                    if p.exists() {
                        dirs_out.push(p);
                    }
                }
            }
        }
        dirs_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_url_normalization_rewrites_blob_and_trims() {
        let blob = "  https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/blob/main/Hy-MT3-1.8B-Q4_K_M.gguf?download=true  ";
        let resolved = AppConfig::normalize_hf_url(blob);
        assert_eq!(
            resolved,
            "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf?download=true"
        );
        assert_eq!(
            AppConfig::normalize_hf_url("https://example.com/blob/model.gguf"),
            "https://example.com/blob/model.gguf"
        );
    }

    #[test]
    fn filename_and_repo_parsing_work_for_hf_urls() {
        let url = "https://huggingface.co/abliter8-ai/lfm3-2b-omni-abliter8-gguf/resolve/main/LFM3-Omni-2B-Abliter8-Q4_K_M.gguf?download=true#top";
        assert_eq!(
            AppConfig::filename_from_url(url, "fallback.gguf"),
            "LFM3-Omni-2B-Abliter8-Q4_K_M.gguf"
        );
        assert_eq!(
            AppConfig::parse_hf_repo_from_url(url).as_deref(),
            Some("abliter8-ai/lfm3-2b-omni-abliter8-gguf")
        );
        assert_eq!(
            AppConfig::filename_from_url("https://example.com/", "model.gguf"),
            "model.gguf"
        );
        assert_eq!(AppConfig::parse_hf_repo_from_url("https://example.com/a/b/c.gguf"), None);
    }

    #[test]
    fn curated_presets_include_only_uncensored_lfm_and_hy_mt3() {
        let presets = curated_presets();
        let lfm = presets
            .iter()
            .find(|p| p.id == "lfm3-omni-2b-abliterated-managed")
            .expect("missing uncensored managed LFM preset");
        assert!(lfm.supports_vision);
        assert!(lfm.mmproj_url.as_deref().is_some_and(|s| !s.is_empty()));
        assert!(lfm.mmproj_filename.as_deref().is_some_and(|s| !s.is_empty()));
        assert!(!presets.iter().any(|p| p.gguf_url.contains("LiquidAI/LFM3-VL-2B")));
        assert!(presets.iter().any(|p| p.id == "hy-mt3-1.8b-official"));
    }

    #[test]
    fn app_config_deserializes_legacy_json_and_checks_vision_readiness() {
        let dir = std::env::temp_dir().join(format!("umt_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base_cfg = AppConfig::default_with_base(&dir);
        let mut legacy_val = serde_json::to_value(&base_cfg).unwrap();
        legacy_val.as_object_mut().unwrap().remove("custom_mmproj_url");
        legacy_val.as_object_mut().unwrap().remove("active_mmproj_path");
        let parsed: AppConfig =
            serde_json::from_value(legacy_val).expect("legacy JSON without mmproj fields should parse");
        assert_eq!(parsed.custom_mmproj_url, "");
        assert_eq!(parsed.active_mmproj_path, "");

        let mut cfg = base_cfg;
        cfg.backend = TranslatorBackend::ManagedLlamaServer;
        cfg.selected_preset_id = "lfm3-omni-2b-abliterated-managed".into();
        let gguf = dir.join("model.gguf");
        let mmproj = dir.join("mmproj.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        std::fs::write(&mmproj, b"GGUF").unwrap();
        cfg.active_gguf_path = gguf.to_string_lossy().into_owned();
        cfg.active_mmproj_path = mmproj.to_string_lossy().into_owned();
        assert!(cfg.preset_mmproj_required());
        assert!(cfg.is_managed_vision_ready());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
