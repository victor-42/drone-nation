//! Colours and small widgets (pills, status dots).

use dn_gcs_core::health::Who;
use dn_gcs_core::util::Level;
use egui::{Color32, RichText, Ui};

pub const OK: Color32 = Color32::from_rgb(63, 185, 80);
pub const WARN: Color32 = Color32::from_rgb(222, 165, 40);
pub const ERR: Color32 = Color32::from_rgb(248, 81, 73);
pub const INFO: Color32 = Color32::from_rgb(140, 150, 165);
pub const PILOT: Color32 = Color32::from_rgb(78, 161, 255);
pub const AUTO: Color32 = Color32::from_rgb(181, 131, 255);
pub const MUTED: Color32 = Color32::from_rgb(120, 128, 140);

pub fn level_color(l: Level) -> Color32 {
    match l {
        Level::Ok => OK,
        Level::Warn => WARN,
        Level::Error => ERR,
        Level::Info => INFO,
    }
}

pub fn who_color(w: Who) -> Color32 {
    match w {
        Who::NoLink => ERR,
        Who::Disarmed => Color32::from_rgb(95, 104, 118),
        Who::Pilot => PILOT,
        Who::Px4Auto => WARN,
        Who::Autonomy => AUTO,
    }
}

/// PX4 STATUSTEXT severity -> colour.
pub fn severity_color(sev: u8) -> Color32 {
    match sev {
        0..=3 => ERR,
        4 => WARN,
        5 => Color32::from_rgb(120, 190, 255),
        _ => Color32::from_rgb(200, 205, 212),
    }
}

pub fn pill(ui: &mut Ui, text: impl Into<String>, color: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.22))
        .stroke(egui::Stroke::new(1.0, color))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text.into()).color(color).strong())
        })
        .response
}

pub fn dot(ui: &mut Ui, color: Color32) {
    let (r, p) = ui.allocate_painter(egui::vec2(10.0, 10.0), egui::Sense::hover());
    p.circle_filled(r.rect.center(), 4.0, color);
}

pub fn fmt_opt(v: Option<f64>, d: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.d$}"),
        _ => "--".into(),
    }
}

pub fn fmt_vec(v: &Option<Vec<f64>>, d: usize) -> String {
    match v {
        Some(x) => x
            .iter()
            .map(|a| format!("{a:.d$}"))
            .collect::<Vec<_>>()
            .join(", "),
        None => "--".into(),
    }
}

pub fn ago(t_unix: Option<f64>) -> String {
    match t_unix {
        Some(t) => {
            let s = (dn_gcs_core::util::unix_now() - t).max(0.0);
            if s < 90.0 {
                format!("{s:.0} s ago")
            } else if s < 5400.0 {
                format!("{:.0} min ago", s / 60.0)
            } else {
                format!("{:.1} h ago", s / 3600.0)
            }
        }
        None => "--".into(),
    }
}

pub fn clock(t_unix: f64) -> String {
    let s = (t_unix as i64).rem_euclid(86400);
    // local time is not known without a tz crate; show UTC clearly marked
    format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}
