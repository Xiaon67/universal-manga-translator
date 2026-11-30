mod app;
mod browser_installer;
mod config;
mod downloader;
mod pipeline;
mod server;
mod telemetry;
mod theme_m3;

use anyhow::Result;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn")))
        .init();

    let args: Vec<String> = std::env::args().collect();
    let rt = Arc::new(tokio::runtime::Runtime::new()?);

    if args.iter().any(|a| a == "--download-default") {
        let mut cfg = config::AppConfig::load_or_default();
        println!("Downloading default uncensored HY-MT1.5-1.8B + ONNX vision/OCR models...");
        rt.block_on(async {
            downloader::download_missing_assets(&mut cfg, true, |p| {
                if p.bytes_total > 0 {
                    let pct = (p.bytes_done as f64 / p.bytes_total as f64) * 100.0;
                    print!(
                        "\r[{}/{}] {} - {:.1}% ({:.1} MB/s)   ",
                        p.files_done + 1,
                        p.files_total,
                        p.current_file,
                        pct,
                        p.speed_mb_s
                    );
                }
            })
            .await
        })?;
        println!("\nDownload complete.");
        cfg.first_run_completed = true;
        cfg.save()?;
        return Ok(());
    }

    if args.iter().any(|a| a == "--extract-extension") {
        let cfg = config::AppConfig::load_or_default();
        let (chrom, ff) = browser_installer::extract_extensions(std::path::Path::new(&cfg.extension_dir))?;
        println!("Chromium extension: {}", chrom.display());
        println!("Firefox extension:  {}", ff.display());
        return Ok(());
    }

    if args.iter().any(|a| a == "--headless") {
        let cfg = config::AppConfig::load_or_default();
        let (_tx, rx) = tokio::sync::watch::channel(false);
        rt.block_on(server::run_http_server(cfg, rx))?;
        return Ok(());
    }

    if let Some(pos) = args.iter().position(|a| a == "--test-image")
        && let Some(img_path) = args.get(pos + 1)
    {
        let cfg = config::AppConfig::load_or_default();
        let bytes = std::fs::read(img_path)?;
        let res = rt.block_on(async {
            let (_tx, mut rx) = tokio::sync::watch::channel(false);
            let mut llama = server::start_managed_llama_if_needed(&cfg, &mut rx).await?;
            let pipe = pipeline::TranslationPipeline::load(&cfg)?;
            let out = pipe.translate_image_bytes(&cfg, &bytes, "auto", "auto").await?;
            if let Some(mut managed) = llama.take() {
                let _ = managed.child.kill();
                let _ = managed.child.wait();
            }
            Ok::<_, anyhow::Error>(out)
        })?;
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    app::run_rune_app(rt);
    Ok(())
}
