use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=assets/app.rc");
    println!("cargo:rerun-if-changed=assets/icon.png");

    #[cfg(target_os = "windows")]
    {
        let out_dir = std::env::var("OUT_DIR").unwrap();
        let res_obj = format!("{out_dir}/app_icon.o");
        let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

        if target_env == "gnu" {
            // Works with x86_64-pc-windows-gnullvm windres
            if let Ok(status) = Command::new("windres")
                .args(["assets/app.rc", "-O", "coff", "-o", &res_obj])
                .status()
                && status.success()
            {
                println!("cargo:rustc-link-arg={res_obj}");
            }
        } else {
            let res_file = format!("{out_dir}/app_icon.res");
            if let Ok(status) = Command::new("llvm-rc")
                .args(["/FO", &res_file, "assets/app.rc"])
                .status()
                && status.success()
            {
                println!("cargo:rustc-link-arg={res_file}");
            }
        }
    }
}
