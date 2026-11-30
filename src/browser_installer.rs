use anyhow::{Context, Result};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use include_dir::{Dir, include_dir};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

static EMBEDDED_EXT: Dir<'_> = include_dir!("$CARGO_MANIFEST_DIR/extension");

#[derive(Debug, Clone)]
pub struct DetectedBrowsers {
    pub edge: Option<PathBuf>,
    pub chrome: Option<PathBuf>,
    pub firefox: Option<PathBuf>,
}

pub fn detect_installed_browsers() -> DetectedBrowsers {
    let find_first = |candidates: &[PathBuf]| -> Option<PathBuf> {
        candidates.iter().find(|p| p.exists()).cloned()
    };

    let local_app = dirs::data_local_dir().unwrap_or_default();
    let pf = PathBuf::from(std::env::var("ProgramFiles").unwrap_or_else(|_| r"C:\Program Files".into()));
    let pf86 = PathBuf::from(std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into()));

    DetectedBrowsers {
        edge: find_first(&[
            pf86.join(r"Microsoft\Edge\Application\msedge.exe"),
            pf.join(r"Microsoft\Edge\Application\msedge.exe"),
        ]),
        chrome: find_first(&[
            pf.join(r"Google\Chrome\Application\chrome.exe"),
            pf86.join(r"Google\Chrome\Application\chrome.exe"),
            local_app.join(r"Google\Chrome\Application\chrome.exe"),
        ]),
        firefox: find_first(&[
            pf.join(r"Mozilla Firefox\firefox.exe"),
            pf86.join(r"Mozilla Firefox\firefox.exe"),
        ]),
    }
}

/// Extracts the embedded WebExtension (including `fonts/` and icons) for both Chromium MV3 and Firefox MV3.
pub fn extract_extensions(target_base: &Path) -> Result<(PathBuf, PathBuf)> {
    let chromium_dir = target_base.join("chromium");
    let firefox_dir = target_base.join("firefox");
    std::fs::create_dir_all(&chromium_dir)?;
    std::fs::create_dir_all(&firefox_dir)?;

    fn copy_dir_recursive(dir: &Dir<'_>, chromium_dir: &Path, firefox_dir: &Path) -> Result<()> {
        for file in dir.files() {
            let rel = file.path();
            let name = rel.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "manifest.firefox.json" {
                std::fs::write(firefox_dir.join("manifest.json"), file.contents())?;
            } else if name == "manifest.json" {
                std::fs::write(chromium_dir.join("manifest.json"), file.contents())?;
            } else {
                let c_dst = chromium_dir.join(rel);
                let f_dst = firefox_dir.join(rel);
                if let Some(p) = c_dst.parent() {
                    std::fs::create_dir_all(p)?;
                }
                if let Some(p) = f_dst.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(c_dst, file.contents())?;
                std::fs::write(f_dst, file.contents())?;
            }
        }
        for sub in dir.dirs() {
            copy_dir_recursive(sub, chromium_dir, firefox_dir)?;
        }
        Ok(())
    }

    copy_dir_recursive(&EMBEDDED_EXT, &chromium_dir, &firefox_dir)?;
    Ok((chromium_dir, firefox_dir))
}

/// Pure-Rust minimal RFC6455 text frame sender over localhost TCP (zero external runtime dependencies).
fn send_cdp_ws_command(ws_url: &str, json_cmd: &str) -> Result<String> {
    let rest = ws_url
        .strip_prefix("ws://")
        .context("Only local ws:// CDP URLs are supported")?;
    let (host_port, path) = rest.split_once('/').unwrap_or((rest, ""));
    let mut stream = TcpStream::connect(host_port)?;
    stream.set_read_timeout(Some(Duration::from_secs(6)))?;
    stream.set_write_timeout(Some(Duration::from_secs(6)))?;

    let key = STANDARD.encode(b"umt-cdp-ws-key!!");
    let req = format!(
        "GET /{path} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    stream.write_all(req.as_bytes())?;

    let mut hdr_buf = Vec::with_capacity(1024);
    let mut byte = [0u8; 1];
    while !hdr_buf.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte)? == 0 {
            anyhow::bail!("WebSocket handshake closed");
        }
        hdr_buf.push(byte[0]);
    }

    // Build masked client WebSocket text frame
    let payload = json_cmd.as_bytes();
    let mut frame = Vec::with_capacity(payload.len() + 14);
    frame.push(0x81); // FIN + text opcode
    let mask = [0x37u8, 0xA5, 0x19, 0xC3];
    if payload.len() < 126 {
        frame.push(0x80 | (payload.len() as u8));
    } else if payload.len() <= 65535 {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        frame.push(0x80 | 127);
        frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    frame.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        frame.push(b ^ mask[i % 4]);
    }
    stream.write_all(&frame)?;

    // Read server response frame
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr)?;
    let len_byte = hdr[1] & 0x7F;
    let payload_len: usize = if len_byte == 126 {
        let mut ext = [0u8; 2];
        stream.read_exact(&mut ext)?;
        u16::from_be_bytes(ext) as usize
    } else if len_byte == 127 {
        let mut ext = [0u8; 8];
        stream.read_exact(&mut ext)?;
        u64::from_be_bytes(ext) as usize
    } else {
        len_byte as usize
    };
    let mut reply = vec![0u8; payload_len.min(65536)];
    stream.read_exact(&mut reply)?;
    Ok(String::from_utf8_lossy(&reply).into_owned())
}

/// Launches Edge/Chrome with CDP debugging and automatically injects the unpacked extension via `Extensions.loadUnpacked`.
pub fn inject_chromium_extension(browser_exe: &Path, chromium_ext_dir: &Path, label: &str) -> Result<String> {
    let profile_dir = chromium_ext_dir
        .parent()
        .unwrap_or(chromium_ext_dir)
        .join(format!("{}_profile", label.to_lowercase()));
    std::fs::create_dir_all(&profile_dir)?;

    let cdp_port = 9235u16;
    Command::new(browser_exe)
        .args([
            "--enable-unsafe-extension-debugging",
            &format!("--remote-debugging-port={cdp_port}"),
            &format!("--user-data-dir={}", profile_dir.display()),
            "--no-first-run",
            "--no-default-browser-check",
        ])
        .spawn()
        .with_context(|| format!("Failed to launch {}", browser_exe.display()))?;

    let mut ws_url = None;
    for _ in 0..40 {
        std::thread::sleep(Duration::from_millis(250));
        if let Ok(mut tcp) = TcpStream::connect(("127.0.0.1", cdp_port)) {
            let _ = tcp.set_read_timeout(Some(Duration::from_secs(2)));
            let req = format!(
                "GET /json/version HTTP/1.1\r\nHost: 127.0.0.1:{cdp_port}\r\nConnection: close\r\n\r\n"
            );
            if tcp.write_all(req.as_bytes()).is_ok() {
                let mut raw = String::new();
                let _ = tcp.read_to_string(&mut raw);
                if let Some((_, body)) = raw.split_once("\r\n\r\n")
                    && let Ok(v) = serde_json::from_str::<serde_json::Value>(body.trim())
                    && let Some(u) = v["webSocketDebuggerUrl"].as_str()
                {
                    ws_url = Some(u.to_string());
                    break;
                }
            }
        }
    }

    let ws = ws_url.context("Browser CDP endpoint did not open in time; close existing browser instances using this profile and retry.")?;
    let cmd = serde_json::json!({
        "id": 1,
        "method": "Extensions.loadUnpacked",
        "params": { "path": chromium_ext_dir.to_string_lossy() }
    })
    .to_string();

    let reply = send_cdp_ws_command(&ws, &cmd)?;
    if reply.contains("\"error\"") {
        anyhow::bail!("CDP Extensions.loadUnpacked error: {reply}");
    }
    let _ = create_desktop_browser_shortcut(browser_exe, chromium_ext_dir, label);
    Ok(format!("Injected extension into {label} automatically! ({reply})"))
}

fn send_marionette_cmd(stream: &mut TcpStream, msg_id: u64, cmd: &str, params: serde_json::Value) -> Result<String> {
    let payload = serde_json::json!([0, msg_id, cmd, params]).to_string();
    let framed = format!("{}:{}", payload.len(), payload);
    stream.write_all(framed.as_bytes())?;
    read_marionette_packet(stream)
}

fn read_marionette_packet(stream: &mut TcpStream) -> Result<String> {
    let mut len_buf = Vec::with_capacity(16);
    let mut b = [0u8; 1];
    loop {
        if stream.read(&mut b)? == 0 {
            anyhow::bail!("Marionette socket closed");
        }
        if b[0] == b':' {
            break;
        }
        len_buf.push(b[0]);
    }
    let len: usize = std::str::from_utf8(&len_buf)?.trim().parse()?;
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body)?;
    Ok(String::from_utf8_lossy(&body).into_owned())
}

/// Launches Firefox with `-marionette` and automatically installs the extension via Mozilla's Marionette `Addon:Install`.
pub fn inject_firefox_extension(firefox_exe: &Path, firefox_ext_dir: &Path) -> Result<String> {
    let profile_dir = firefox_ext_dir
        .parent()
        .unwrap_or(firefox_ext_dir)
        .join("firefox_profile");
    std::fs::create_dir_all(&profile_dir)?;

    Command::new(firefox_exe)
        .args([
            "-marionette",
            "-no-remote",
            "-profile",
            &profile_dir.to_string_lossy(),
        ])
        .spawn()
        .with_context(|| format!("Failed to launch {}", firefox_exe.display()))?;

    let mut sock = None;
    for _ in 0..45 {
        std::thread::sleep(Duration::from_millis(250));
        if let Ok(s) = TcpStream::connect("127.0.0.1:2828") {
            s.set_read_timeout(Some(Duration::from_secs(12)))?;
            s.set_write_timeout(Some(Duration::from_secs(12)))?;
            sock = Some(s);
            break;
        }
    }

    let mut stream = sock.context("Firefox Marionette port 2828 did not open; close other Firefox Marionette sessions and retry.")?;
    let _greeting = read_marionette_packet(&mut stream)?;
    let _sess = send_marionette_cmd(&mut stream, 1, "WebDriver:NewSession", serde_json::json!({}))?;
    let res = send_marionette_cmd(
        &mut stream,
        2,
        "Addon:Install",
        serde_json::json!({
            "path": firefox_ext_dir.to_string_lossy(),
            "temporary": true
        }),
    )?;

    Ok(format!("Injected extension into Firefox automatically! ({res})"))
}

/// Creates a user-approved Desktop shortcut launching Edge/Chrome with extension debugging enabled.
pub fn create_desktop_browser_shortcut(browser_exe: &Path, chromium_ext_dir: &Path, label: &str) -> Result<PathBuf> {
    let desktop = dirs::desktop_dir().unwrap_or_else(|| PathBuf::from("."));
    let lnk_path = desktop.join(format!("Manga Reader ({label}).lnk"));
    let profile_dir = chromium_ext_dir
        .parent()
        .unwrap_or(chromium_ext_dir)
        .join(format!("{}_profile", label.to_lowercase()));

    let ps = format!(
        "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut('{lnk}'); $s.TargetPath = '{exe}'; $s.Arguments = '--enable-unsafe-extension-debugging --remote-debugging-port=9235 --user-data-dir=\"{prof}\" --no-first-run'; $s.Save()",
        lnk = lnk_path.display().to_string().replace('\'', "''"),
        exe = browser_exe.display().to_string().replace('\'', "''"),
        prof = profile_dir.display().to_string().replace('\'', "''"),
    );

    Command::new("powershell")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &ps])
        .output()?;

    Ok(lnk_path)
}
