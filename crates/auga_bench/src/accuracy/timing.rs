//! Bench-only timing hooks and device/environment labels.
//!
//! These helpers measure latency and associate results with the
//! caller-provided device and environment. Durations do not affect
//! fused results or their expected hashes.

use core::fmt;
use std::time::{Duration, Instant};

/// The device/environment label every reported number carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvLabel {
    /// The device/code-path the number comes from, stated by the caller
    /// (e.g. `"CPU tier-1 (hand-written CpuIntegrator)"` — never
    /// guessed).
    pub device: String,
    /// CPU model read from `/proc/cpuinfo` on Linux, or `unknown`.
    pub cpu_model: String,
    /// Compile-target operating system (`std::env::consts::OS`).
    pub os: &'static str,
    /// Compile-target architecture (`std::env::consts::ARCH`).
    pub arch: &'static str,
}

impl EnvLabel {
    /// A label for this build's target with a caller-stated device.
    #[must_use]
    pub fn host(device: impl Into<String>) -> Self {
        Self {
            device: device.into(),
            cpu_model: cpu_model(),
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        }
    }
}

impl fmt::Display for EnvLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "device={}, cpu={}, host={}/{}",
            self.device, self.cpu_model, self.os, self.arch
        )
    }
}

fn cpu_model() -> String {
    #[cfg(target_os = "linux")]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in info.lines() {
                if let Some((key, value)) = line.split_once(':')
                    && matches!(key.trim(), "model name" | "Hardware")
                {
                    let value = value.trim();
                    if !value.is_empty() {
                        return value.to_owned();
                    }
                }
            }
        }
    }
    "unknown".to_owned()
}

/// Times one call — the harness's latency hook. Returns the closure's
/// value and the measured wall-clock duration (a site the wall-clock allowlist
/// names; module docs).
pub fn time<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let value = f();
    (value, start.elapsed())
}

/// A running wall-clock stopwatch for multi-stage measurements (a site the
/// wall-clock allowlist names; module docs).
#[derive(Debug)]
pub struct Stopwatch {
    start: Instant,
}

impl Stopwatch {
    /// Starts the stopwatch.
    #[must_use]
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// Wall-clock time since start.
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_returns_the_value_and_a_duration() {
        let ((), d) = time(|| ());
        // Zero is legal (coarse clocks); negativity is unrepresentable.
        // `from_mins(1)` is the same value as the `from_secs(60)` this line
        // used to construct -- checked, not assumed -- and is stable at the
        // workspace's declared MSRV (1.92), so the bound is unchanged and the
        // repair does not depend on the workspace lint policy staying as it
        // is.
        assert!(d <= Duration::from_mins(1), "sanity: not absurd");
    }

    #[test]
    fn env_label_names_device_and_host() {
        let label = EnvLabel::host("CPU tier-1 test");
        let text = label.to_string();
        assert!(text.contains("CPU tier-1 test"));
        assert!(text.contains(std::env::consts::ARCH));
        assert!(text.contains("cpu="));
        assert!(!label.cpu_model.is_empty());
    }
}
