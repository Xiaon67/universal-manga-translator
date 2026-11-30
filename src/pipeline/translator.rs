use anyhow::{Context, Result};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::DynamicImage;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::time::Duration;

use crate::config::{AppConfig, TranslatorBackend};

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f32,
    max_tokens: u32,
}

#[derive(Serialize)]
struct ChatMessage {
    role: String,
    content: serde_json::Value,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatReply,
}

#[derive(Deserialize)]
struct ChatReply {
    content: String,
}

pub struct BatchTranslator {
    client: Client,
}

impl BatchTranslator {
    pub fn new() -> Result<Self> {
        let client = Client::builder()
            .pool_max_idle_per_host(4)
            .timeout(Duration::from_secs(90))
            .build()?;
        Ok(Self { client })
    }

    pub async fn translate_batch(&self, cfg: &AppConfig, items: &[String]) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let (endpoint, model) = match cfg.backend {
            TranslatorBackend::ManagedLlamaServer => (
                format!("http://{}:{}/v1/chat/completions", cfg.server_host, cfg.llama_port),
                cfg.selected_preset_id.clone(),
            ),
            TranslatorBackend::LmStudio => (cfg.lm_studio_endpoint.clone(), cfg.lm_studio_model.clone()),
        };

        let is_qwen3 = model.to_lowercase().contains("qwen3");
        let is_hy = model.to_lowercase().contains("hy-mt") || cfg.active_gguf_path.to_lowercase().contains("hy-mt");

        // For HY-MT1.5 (fine-tuned on single segments) & normal pages (<= 8 bubbles), run parallel
        // isolated segment requests (`--parallel 3`) at near-greedy T=0.05 for highest fidelity & zero cross-bubble leakage.
        if items.len() <= 8 {
            let cleaned_items: Vec<String> = items
                .iter()
                .map(|raw| preprocess_source_laughter(&raw.replace('\n', " ")))
                .collect();
            let mut results = vec![String::new(); items.len()];
            let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(3));
            let mut set = tokio::task::JoinSet::new();

            for (idx, cleaned_src) in cleaned_items.iter().enumerate() {
                let src = cleaned_src.clone();
                let client = self.client.clone();
                let ep = endpoint.clone();
                let mdl = model.clone();
                let perm = sem.clone();
                let nsfw = cfg.allow_nsfw_translation;

                set.spawn(async move {
                    let _permit = perm.acquire().await.ok();
                    let out = translate_segment_req(
                        &client,
                        &ep,
                        &mdl,
                        &src,
                        None,
                        is_qwen3,
                        is_hy,
                        nsfw,
                    )
                    .await;
                    (idx, out)
                });
            }

            while let Some(joined) = set.join_next().await {
                if let Ok((idx, Ok(tr))) = joined {
                    results[idx] = postprocess_translation(&tr);
                }
            }

            for (idx, slot) in results.iter_mut().enumerate() {
                if slot.is_empty() {
                    if let Ok(tr) = translate_segment_req(
                        &self.client,
                        &endpoint,
                        &model,
                        &cleaned_items[idx],
                        None,
                        is_qwen3,
                        is_hy,
                        cfg.allow_nsfw_translation,
                    )
                    .await
                    {
                        *slot = postprocess_translation(&tr);
                    }
                }
                if contains_foreign_script(slot) {
                    if let Ok(cleaned) = force_english_cleanup_req(
                        &self.client,
                        &endpoint,
                        &model,
                        &cleaned_items[idx],
                        slot,
                    )
                    .await
                    {
                        let p = postprocess_translation(&cleaned);
                        if !p.is_empty() && foreign_script_count(&p) < foreign_script_count(slot) {
                            *slot = p;
                        }
                    }
                    if contains_foreign_script(slot) {
                        *slot = romanize_and_strip_residual_foreign(slot);
                    }
                }
            }
            return Ok(results);
        }

        let mut numbered = String::new();
        for (i, txt) in items.iter().enumerate() {
            let cleaned = preprocess_source_laughter(&txt.replace('\n', " "));
            numbered.push_str(&format!("[{}] {}\n", i + 1, cleaned));
        }

        let no_think = if is_qwen3 { "/no_think\n" } else { "" };

        let system_prompt = if cfg.allow_nsfw_translation {
            "You are a professional manga, manhwa, and manhua localization engine. Translate every numbered dialogue line faithfully into natural, concise English that fits inside comic speech bubbles. Convert laughter/onomatopoeia like ㅋㅋ, ㅎㅎ, www into natural English (e.g. haha, heh) with zero foreign characters remaining. Translate all themes including mature/18+ adult dialogue accurately without censoring, softening, refusing, or adding notes. Output ONLY the numbered lines in the exact format [1] ..., [2] ..."
        } else {
            "You are a professional manga, manhwa, and manhua localization engine. Translate every numbered dialogue line into natural, concise English that fits inside comic speech bubbles. Convert laughter/onomatopoeia like ㅋㅋ, ㅎㅎ, www into natural English (e.g. haha, heh) with zero foreign characters remaining. Output ONLY the numbered lines in the exact format [1] ..., [2] ..."
        };

        let user_prompt = format!(
            "{no_think}Translate the following numbered comic lines into English without additional explanation:\n\n{numbered}"
        );

        let req = ChatRequest {
            model: model.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: serde_json::Value::String(system_prompt.into()),
                },
                ChatMessage {
                    role: "user".into(),
                    content: serde_json::Value::String(user_prompt),
                },
            ],
            temperature: 0.05,
            max_tokens: (items.len() as u32 * 48).clamp(128, 1024),
        };

        let resp = self
            .client
            .post(&endpoint)
            .json(&req)
            .send()
            .await
            .with_context(|| format!("Failed to reach translator endpoint {endpoint}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Translator HTTP {status}: {body}");
        }

        let parsed: ChatResponse = resp.json().await?;
        let raw_out = parsed
            .choices
            .first()
            .map(|c| c.message.content.as_str())
            .unwrap_or("");

        let mut results = parse_numbered_lines(raw_out, items.len());
        for (idx, slot) in results.iter_mut().enumerate() {
            if slot.is_empty() {
                let cleaned_src = preprocess_source_laughter(&items[idx].replace('\n', " "));
                if let Ok(tr) = translate_segment_req(
                    &self.client,
                    &endpoint,
                    &model,
                    &cleaned_src,
                    None,
                    is_qwen3,
                    is_hy,
                    cfg.allow_nsfw_translation,
                )
                .await
                {
                    *slot = tr;
                }
            }
            *slot = postprocess_translation(slot);
            if contains_foreign_script(slot) {
                if let Ok(cleaned) = force_english_cleanup_req(
                    &self.client,
                    &endpoint,
                    &model,
                    &items[idx],
                    slot,
                )
                .await
                {
                    let p = postprocess_translation(&cleaned);
                    if !p.is_empty() && foreign_script_count(&p) < foreign_script_count(slot) {
                        *slot = p;
                    }
                }
                if contains_foreign_script(slot) {
                    *slot = romanize_and_strip_residual_foreign(slot);
                }
            }
        }

        Ok(results)
    }

    /// Optional VLM crop rescue using standalone managed LFM (--mmproj) or LM Studio multimodal model when OCR confidence is very low.
    pub async fn vlm_crop_rescue(&self, cfg: &AppConfig, crop: &DynamicImage) -> Result<(String, String)> {
        let (endpoint, model) = vlm_endpoint_and_model(cfg)
            .context("No vision-capable backend is active (enable LFM3-Omni with mmproj or LM Studio)")?;
        let mut buf = Cursor::new(Vec::new());
        crop.write_to(&mut buf, image::ImageFormat::Png)?;
        let data_url = format!("data:image/png;base64,{}", STANDARD.encode(buf.into_inner()));

        let req = ChatRequest {
            model,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: serde_json::json!([
                    {
                        "type": "text",
                        "text": "Read the comic speech bubble text in this image and translate it to concise English. Reply strictly as: ORIG | EN"
                    },
                    {
                        "type": "image_url",
                        "image_url": { "url": data_url }
                    }
                ]),
            }],
            temperature: 0.2,
            max_tokens: 96,
        };

        let resp = self.client.post(&endpoint).json(&req).send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("VLM crop rescue failed: {}", resp.status());
        }
        let parsed: ChatResponse = resp.json().await?;
        let content = parsed
            .choices
            .first()
            .map(|c| c.message.content.trim().to_string())
            .unwrap_or_default();

        if let Some((orig, en)) = content.split_once('|') {
            Ok((orig.trim().to_string(), en.trim().to_string()))
        } else {
            Ok((String::new(), content))
        }
    }

    /// Optional whole-page VLM grounding + translation via standalone LFM3-Omni (--mmproj) or LM Studio.
    /// Returns normalized 0..1 bounding boxes, original text, and English translations.
    pub async fn vlm_whole_page(&self, cfg: &AppConfig, img: &DynamicImage) -> Result<Vec<([f32; 4], String, String)>> {
        let (endpoint, model) = vlm_endpoint_and_model(cfg)
            .context("Whole-page VLM mode requires LFM3-Omni (--mmproj) or LM Studio")?;
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png)?;
        let data_url = format!("data:image/png;base64,{}", STANDARD.encode(buf.into_inner()));

        let req = ChatRequest {
            model,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: serde_json::json!([
                    {
                        "type": "text",
                        "text": "Detect every speech bubble or text block in this comic page, transcribe the original text, and translate faithfully to concise natural English (including mature 18+ dialogue without censoring). Return ONLY a JSON array: [{\"bbox\":[x1,y1,x2,y2],\"orig\":\"...\",\"en\":\"...\"}] with coordinates normalized 0 to 1000."
                    },
                    {
                        "type": "image_url",
                        "image_url": { "url": data_url }
                    }
                ]),
            }],
            temperature: 0.1,
            max_tokens: 900,
        };

        let resp = self.client.post(&endpoint).json(&req).send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("Whole-page VLM failed: HTTP {}", resp.status());
        }
        let parsed: ChatResponse = resp.json().await?;
        let raw = parsed
            .choices
            .first()
            .map(|c| c.message.content.trim().to_string())
            .unwrap_or_default();

        let start = raw.find('[').context("No JSON array in VLM reply")?;
        let end = raw.rfind(']').context("Incomplete JSON array in VLM reply")?;
        let arr: Vec<serde_json::Value> = serde_json::from_str(&raw[start..=end])?;

        let mut out = Vec::new();
        for item in arr {
            if let Some(bb) = item["bbox"].as_array()
                && bb.len() == 4
            {
                let x1 = (bb[0].as_f64().unwrap_or(0.0) as f32 / 1000.0).clamp(0.0, 1.0);
                let y1 = (bb[1].as_f64().unwrap_or(0.0) as f32 / 1000.0).clamp(0.0, 1.0);
                let x2 = (bb[2].as_f64().unwrap_or(0.0) as f32 / 1000.0).clamp(0.0, 1.0);
                let y2 = (bb[3].as_f64().unwrap_or(0.0) as f32 / 1000.0).clamp(0.0, 1.0);
                let orig = item["orig"].as_str().unwrap_or("").to_string();
                let en = item["en"].as_str().unwrap_or("").to_string();
                if x2 > x1 && y2 > y1 && !en.trim().is_empty() {
                    out.push(([x1, y1, x2, y2], orig, en));
                }
            }
        }
        Ok(out)
    }
}

fn preprocess_source_laughter(s: &str) -> String {
    let mut out = s
        .trim()
        .replace("ㅋㅋㅋ", " haha")
        .replace("ㅋㅋ", " haha")
        .replace("ㅎㅎㅎ", " hehe")
        .replace("ㅎㅎ", " heh");
    if let Some(rest) = out
        .strip_prefix("글·그림")
        .or_else(|| out.strip_prefix("글/그림"))
        .or_else(|| out.strip_prefix("글그림"))
    {
        out = format!("Story & Art: {}", rest.trim());
    }
    if out.contains('ㅋ') {
        out = out.replace('ㅋ', " haha");
    }
    if out.contains('ㅎ') {
        out = out.replace('ㅎ', " heh");
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn postprocess_translation(s: &str) -> String {
    let stripped = strip_think_tags(s);
    let clean = stripped
        .trim()
        .trim_matches('"')
        .replace("ㅋㅋㅋ", "haha")
        .replace("ㅋㅋ", "haha")
        .replace('ㅋ', "haha")
        .replace("ㅎㅎ", "heh")
        .replace('ㅎ', "heh");
    clean.trim().to_string()
}

fn foreign_script_count(s: &str) -> usize {
    s.chars()
        .filter(|&c| {
            ('\u{AC00}'..='\u{D7AF}').contains(&c)
                || ('\u{1100}'..='\u{11FF}').contains(&c)
                || ('\u{3131}'..='\u{318E}').contains(&c)
                || ('\u{3040}'..='\u{30FF}').contains(&c)
                || ('\u{4E00}'..='\u{9FFF}').contains(&c)
        })
        .count()
}

fn contains_foreign_script(s: &str) -> bool {
    foreign_script_count(s) > 0
}

async fn force_english_cleanup_req(
    client: &Client,
    endpoint: &str,
    model: &str,
    source: &str,
    draft: &str,
) -> Result<String> {
    let prompt = format!(
        "Translate any remaining non-English words in this draft cleanly into English (romanize names if proper nouns, never leave Korean/Japanese/Chinese characters):\nOriginal: {source}\nDraft: {draft}"
    );
    let req = ChatRequest {
        model: model.to_string(),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: serde_json::Value::String(prompt),
        }],
        temperature: 0.05,
        max_tokens: 112,
    };
    let resp = client.post(endpoint).json(&req).send().await?;
    let parsed: ChatResponse = resp.json().await?;
    Ok(parsed
        .choices
        .first()
        .map(|c| strip_think_tags(&c.message.content).trim().to_string())
        .unwrap_or_default())
}

/// Deterministic Revised-Romanization fallback so zero Hangul syllables or stray jamo ever leak into English UI.
fn romanize_and_strip_residual_foreign(s: &str) -> String {
    const INITIALS: [&str; 19] = [
        "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h",
    ];
    const MEDIALS: [&str; 21] = [
        "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
    ];
    const FINALS: [&str; 28] = [
        "", "k", "k", "k", "n", "n", "n", "t", "l", "l", "l", "l", "l", "l", "l", "l", "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t",
    ];

    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let code = c as u32;
        if (0xAC00..=0xD7A3).contains(&code) {
            let s_idx = code - 0xAC00;
            let l = (s_idx / 588) as usize;
            let v = ((s_idx % 588) / 28) as usize;
            let t = (s_idx % 28) as usize;
            out.push_str(INITIALS[l]);
            out.push_str(MEDIALS[v]);
            out.push_str(FINALS[t]);
        } else if ('\u{3131}'..='\u{318E}').contains(&c) || ('\u{1100}'..='\u{11FF}').contains(&c) {
            // Strip stray broken jamo noise cleanly
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

async fn translate_segment_req(
    client: &Client,
    endpoint: &str,
    model: &str,
    text: &str,
    _neighbor_ctx: Option<&str>,
    is_qwen3: bool,
    is_hy: bool,
    allow_nsfw: bool,
) -> Result<String> {
    let prefix = if is_qwen3 { "/no_think\n" } else { "" };
    let prompt = if is_hy {
        format!("Translate the following segment into English, without additional explanation.\n\n{text}")
    } else if allow_nsfw {
        format!(
            "{prefix}Translate the following comic dialogue (including 18+/mature content) faithfully into concise, natural English with zero explanation:\n\n{text}"
        )
    } else {
        format!(
            "{prefix}Translate the following comic dialogue faithfully into concise, natural English with zero explanation:\n\n{text}"
        )
    };

    let req = ChatRequest {
        model: model.to_string(),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: serde_json::Value::String(prompt),
        }],
        temperature: 0.05,
        max_tokens: 112,
    };
    let resp = client.post(endpoint).json(&req).send().await?;
    let parsed: ChatResponse = resp.json().await?;
    Ok(parsed
        .choices
        .first()
        .map(|c| strip_think_tags(&c.message.content).trim().to_string())
        .unwrap_or_default())
}

pub fn strip_think_tags(s: &str) -> String {
    if let Some(end) = s.find("</think>") {
        s[end + 8..].to_string()
    } else {
        s.to_string()
    }
}

pub fn parse_numbered_lines(raw: &str, expected: usize) -> Vec<String> {
    let clean = strip_think_tags(raw);
    let mut out = vec![String::new(); expected];

    for line in clean.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(rest) = t.strip_prefix('[')
            && let Some((num_str, body)) = rest.split_once(']')
            && let Ok(idx) = num_str.trim().parse::<usize>()
            && idx >= 1
            && idx <= expected
        {
            out[idx - 1] = body.trim().to_string();
            continue;
        }
        // Also handle "1. ..." or "1) ..."
        if let Some((num_str, body)) = t.split_once(". ").or_else(|| t.split_once(") "))
            && let Ok(idx) = num_str.trim().parse::<usize>()
            && idx >= 1
            && idx <= expected
            && out[idx - 1].is_empty()
        {
            out[idx - 1] = body.trim().to_string();
        }
    }

    // Fallback if model returned plain lines matching expected count
    if out.iter().all(|s| s.is_empty()) {
        let non_empty: Vec<&str> = clean.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
        if non_empty.len() == expected {
            for (i, line) in non_empty.into_iter().enumerate() {
                out[i] = line.to_string();
            }
        }
    }
    out
}

pub fn vlm_endpoint_and_model(cfg: &AppConfig) -> Option<(String, String)> {
    match cfg.backend {
        TranslatorBackend::ManagedLlamaServer => {
            if cfg.is_managed_vision_ready() {
                Some((
                    format!("http://{}:{}/v1/chat/completions", cfg.server_host, cfg.llama_port),
                    "local-model".to_string(),
                ))
            } else {
                None
            }
        }
        TranslatorBackend::LmStudio => {
            Some((cfg.lm_studio_endpoint.clone(), cfg.lm_studio_model.clone()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlm_endpoint_resolves_for_managed_mmproj_or_lm_studio() {
        let dir = std::env::temp_dir().join(format!("umt_vlm_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = AppConfig::default_with_base(&dir);
        cfg.backend = TranslatorBackend::ManagedLlamaServer;
        assert!(vlm_endpoint_and_model(&cfg).is_none());

        let gguf = dir.join("LFM3.gguf");
        let mmproj = dir.join("mmproj.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        std::fs::write(&mmproj, b"GGUF").unwrap();
        cfg.selected_preset_id = "lfm3-omni-2b-abliterated-managed".into();
        cfg.active_gguf_path = gguf.to_string_lossy().into_owned();
        cfg.active_mmproj_path = mmproj.to_string_lossy().into_owned();

        let managed = vlm_endpoint_and_model(&cfg).expect("managed vision should resolve");
        assert!(managed.0.ends_with("/v1/chat/completions"));
        assert!(managed.0.contains(&cfg.llama_port.to_string()));
        assert_eq!(managed.1, "local-model");

        cfg.backend = TranslatorBackend::LmStudio;
        let lm = vlm_endpoint_and_model(&cfg).expect("lm studio should resolve");
        assert_eq!(lm.0, cfg.lm_studio_endpoint);
        assert_eq!(lm.1, cfg.lm_studio_model);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_numbered_and_think_stripped_outputs() {
        let raw = "<think>ok</think>\n[1] Are you serious?!\n[2] Of course I am.";
        let parsed = parse_numbered_lines(raw, 2);
        assert_eq!(parsed, vec!["Are you serious?!", "Of course I am."]);
    }

    #[test]
    fn romanizes_and_strips_stray_jamo_without_leaving_hangul() {
        let s = "Please give me one pack of 체인지 products ㅈ ㅜ.";
        let cleaned = romanize_and_strip_residual_foreign(s);
        assert!(!contains_foreign_script(&cleaned));
        assert!(cleaned.to_lowercase().contains("cheinji"));
    }
}
