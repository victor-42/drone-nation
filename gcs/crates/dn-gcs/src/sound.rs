//! Optional warning sounds (no audio crate: plays a freedesktop sound with paplay/aplay if present).

use std::process::{Command, Stdio};
use std::time::Instant;

pub struct Sound {
    pub enabled: bool,
    last: Option<Instant>,
    player: Option<(&'static str, &'static str)>,
}

const CANDIDATES: &[(&str, &str)] = &[
    (
        "paplay",
        "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga",
    ),
    ("aplay", "/usr/share/sounds/alsa/Front_Center.wav"),
];

impl Sound {
    pub fn new(enabled: bool) -> Self {
        let player = CANDIDATES.iter().copied().find(|(bin, file)| {
            std::path::Path::new(file).exists()
                && Command::new("sh")
                    .arg("-c")
                    .arg(format!("command -v {bin}"))
                    .stdout(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
        });
        Self {
            enabled,
            last: None,
            player,
        }
    }

    pub fn available(&self) -> bool {
        self.player.is_some()
    }

    /// Play the warning sound (rate limited to one per 2 s).
    pub fn warn(&mut self) {
        if !self.enabled || self.last.is_some_and(|t| t.elapsed().as_secs_f64() < 2.0) {
            return;
        }
        if let Some((bin, file)) = self.player {
            self.last = Some(Instant::now());
            let _ = Command::new(bin)
                .arg(file)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
        }
    }
}
