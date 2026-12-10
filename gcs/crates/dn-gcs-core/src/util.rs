//! Small helpers: wall-clock time, bounded logs.

use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// Unix time in seconds (wall clock; used for logs, recordings and display only).
pub fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Unix time in microseconds (tlog timestamps).
pub fn unix_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0)
}

/// Severity of a GCS-side log line (colour coding in the UI).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, serde::Deserialize, Default,
)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    #[default]
    Info,
    Ok,
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogLine {
    pub t: f64,
    pub level: Level,
    pub text: String,
}

/// Ring buffer of log lines with a monotonically increasing counter (so the UI can detect news).
#[derive(Debug, Clone, Serialize)]
pub struct Log {
    pub lines: VecDeque<LogLine>,
    pub cap: usize,
    pub total: u64,
}

impl Log {
    pub fn new(cap: usize) -> Self {
        Self {
            lines: VecDeque::with_capacity(cap),
            cap,
            total: 0,
        }
    }
    pub fn push(&mut self, level: Level, text: impl Into<String>) {
        if self.lines.len() >= self.cap {
            self.lines.pop_front();
        }
        self.lines.push_back(LogLine {
            t: unix_now(),
            level,
            text: text.into(),
        });
        self.total += 1;
    }
}

impl Default for Log {
    fn default() -> Self {
        Self::new(200)
    }
}

/// Expand a leading `~/` with $HOME.
pub fn expand_home(p: &str) -> std::path::PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Some(h) = std::env::var_os("HOME") {
            return std::path::Path::new(&h).join(rest);
        }
    }
    std::path::PathBuf::from(p)
}

/// Wrap an angle to (-pi, pi].
pub fn wrap_pi(a: f64) -> f64 {
    let mut x =
        (a + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI;
    if x <= -std::f64::consts::PI {
        x += 2.0 * std::f64::consts::PI;
    }
    x
}
