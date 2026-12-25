use std::env;
#[cfg(target_os = "macos")]
use std::process::Command;

fn main() {
  if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64") {
    return;
  }

  if host_supports_sme() {
    println!("cargo::rustc-cfg=has_sme");
  }
}

fn host_supports_sme() -> bool {
  #[cfg(target_os = "macos")]
  {
    Command::new("sysctl")
      .args(["-n", "hw.optional.arm.FEAT_SME"])
      .output()
      .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "1")
      .unwrap_or(false)
  }
  #[cfg(not(target_os = "macos"))]
  false
}
