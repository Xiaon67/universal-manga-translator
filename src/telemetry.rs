use serde::Serialize;
use std::process::Command;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuTelemetry {
    pub gpu_name: String,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub gpu_util_pct: u64,
    pub available: bool,
}

pub fn query_gpu_telemetry() -> GpuTelemetry {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

    let Ok(out) = cmd.output() else {
        return GpuTelemetry::default();
    };
    if !out.status.success() {
        return GpuTelemetry::default();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().next() else {
        return GpuTelemetry::default();
    };
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 4 {
        return GpuTelemetry::default();
    }
    GpuTelemetry {
        gpu_name: parts[0].to_string(),
        vram_used_mb: parts[1].parse().unwrap_or(0),
        vram_total_mb: parts[2].parse().unwrap_or(0),
        gpu_util_pct: parts[3].parse().unwrap_or(0),
        available: true,
    }
}
