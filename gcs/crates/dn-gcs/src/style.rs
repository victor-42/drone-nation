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

/// A rounded status chip with a small glyph dot ahead of the text, so state reads at a glance
/// instead of by colour alone.
pub fn pill(ui: &mut Ui, text: impl Into<String>, color: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.22))
        .stroke(egui::Stroke::new(1.0, color))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                dot(ui, color);
                ui.label(RichText::new(text.into()).color(color).strong())
            })
            .inner
        })
        .response
}

pub fn dot(ui: &mut Ui, color: Color32) {
    let (r, p) = ui.allocate_painter(egui::vec2(10.0, 10.0), egui::Sense::hover());
    p.circle_filled(r.rect.center(), 4.0, color);
}

/// Small vector glyphs drawn with the painter (no icon font / external asset): a consistent,
/// crisp symbol set for panel headers, tabs and status rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Drone,
    Joystick,
    Shield,
    Signal,
    Brain,
    Play,
    Square,
    Check,
    Cross,
    Pin,
    List,
    Chat,
    Search,
    Help,
    Rec,
    Camera,
}

/// Paint one glyph in a `size`x`size` cell and return the response (hoverable, takes layout space).
pub fn icon_sized(ui: &mut Ui, kind: Icon, color: Color32, size: f32) -> egui::Response {
    let (resp, p) = ui.allocate_painter(egui::vec2(size, size), egui::Sense::hover());
    let r = resp.rect;
    let c = r.center();
    let s = r.width();
    let stroke = egui::Stroke::new((s * 0.09).max(1.0), color);
    match kind {
        Icon::Drone => {
            let arm = s * 0.34;
            for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let rotor = c + egui::vec2(dx * arm, dy * arm);
                p.line_segment([c, rotor], stroke);
                p.circle_stroke(rotor, s * 0.13, stroke);
            }
            p.circle_filled(c, s * 0.08, color);
        }
        Icon::Joystick => {
            p.rect_stroke(
                r.shrink(s * 0.12),
                s * 0.1,
                stroke,
                egui::StrokeKind::Middle,
            );
            p.line_segment([c, c - egui::vec2(0.0, s * 0.22)], stroke);
            p.circle_filled(c - egui::vec2(0.0, s * 0.22), s * 0.12, color);
        }
        Icon::Shield => {
            let top = egui::pos2(c.x, r.top() + s * 0.08);
            let l = egui::pos2(r.left() + s * 0.1, c.y - s * 0.05);
            let rt = egui::pos2(r.right() - s * 0.1, c.y - s * 0.05);
            let bot = egui::pos2(c.x, r.bottom() - s * 0.08);
            p.line_segment([top, l], stroke);
            p.line_segment([top, rt], stroke);
            p.line_segment([l, bot], stroke);
            p.line_segment([rt, bot], stroke);
            p.line_segment(
                [
                    egui::pos2(c.x - s * 0.14, c.y - s * 0.02),
                    egui::pos2(c.x - s * 0.02, c.y + s * 0.14),
                ],
                stroke,
            );
            p.line_segment(
                [
                    egui::pos2(c.x - s * 0.02, c.y + s * 0.14),
                    egui::pos2(c.x + s * 0.2, c.y - s * 0.12),
                ],
                stroke,
            );
        }
        Icon::Signal => {
            for (i, h) in [0.3_f32, 0.55, 0.8].into_iter().enumerate() {
                let x = r.left() + s * (0.22 + i as f32 * 0.28);
                let bar = egui::Rect::from_min_max(
                    egui::pos2(x, r.bottom() - s * (0.12 + h)),
                    egui::pos2(x + s * 0.16, r.bottom() - s * 0.12),
                );
                p.rect_filled(bar, s * 0.03, color);
            }
        }
        Icon::Brain => {
            p.circle_stroke(c, s * 0.33, stroke);
            p.circle_stroke(c, s * 0.14, stroke);
            for ang in [0.0_f32, 90.0, 180.0, 270.0] {
                let rad = ang.to_radians();
                let dir = egui::vec2(rad.cos(), rad.sin());
                p.line_segment([c + dir * s * 0.14, c + dir * s * 0.33], stroke);
            }
        }
        Icon::Play => {
            let pts = vec![
                egui::pos2(r.left() + s * 0.28, r.top() + s * 0.18),
                egui::pos2(r.left() + s * 0.28, r.bottom() - s * 0.18),
                egui::pos2(r.right() - s * 0.2, c.y),
            ];
            p.add(egui::Shape::convex_polygon(pts, color, egui::Stroke::NONE));
        }
        Icon::Square => {
            p.rect_filled(r.shrink(s * 0.26), s * 0.04, color);
        }
        Icon::Check => {
            p.line_segment(
                [
                    egui::pos2(r.left() + s * 0.2, c.y),
                    egui::pos2(c.x - s * 0.05, r.bottom() - s * 0.2),
                ],
                stroke,
            );
            p.line_segment(
                [
                    egui::pos2(c.x - s * 0.05, r.bottom() - s * 0.2),
                    egui::pos2(r.right() - s * 0.18, r.top() + s * 0.2),
                ],
                stroke,
            );
        }
        Icon::Cross => {
            p.line_segment(
                [
                    egui::pos2(r.left() + s * 0.22, r.top() + s * 0.22),
                    egui::pos2(r.right() - s * 0.22, r.bottom() - s * 0.22),
                ],
                stroke,
            );
            p.line_segment(
                [
                    egui::pos2(r.right() - s * 0.22, r.top() + s * 0.22),
                    egui::pos2(r.left() + s * 0.22, r.bottom() - s * 0.22),
                ],
                stroke,
            );
        }
        Icon::Pin => {
            p.circle_stroke(
                egui::pos2(c.x, c.y - s * 0.08),
                s * 0.22,
                stroke,
            );
            p.line_segment(
                [
                    egui::pos2(c.x, c.y + s * 0.1),
                    egui::pos2(c.x, r.bottom() - s * 0.08),
                ],
                stroke,
            );
        }
        Icon::List => {
            for i in 0..3 {
                let y = r.top() + s * (0.26 + i as f32 * 0.26);
                p.circle_filled(egui::pos2(r.left() + s * 0.16, y), s * 0.045, color);
                p.line_segment(
                    [
                        egui::pos2(r.left() + s * 0.28, y),
                        egui::pos2(r.right() - s * 0.14, y),
                    ],
                    stroke,
                );
            }
        }
        Icon::Chat => {
            p.rect_stroke(
                egui::Rect::from_min_max(
                    r.left_top() + egui::vec2(s * 0.12, s * 0.14),
                    r.right_bottom() - egui::vec2(s * 0.12, s * 0.3),
                ),
                s * 0.08,
                stroke,
                egui::StrokeKind::Middle,
            );
            let tail = vec![
                egui::pos2(c.x - s * 0.1, r.bottom() - s * 0.3),
                egui::pos2(c.x + s * 0.08, r.bottom() - s * 0.3),
                egui::pos2(c.x - s * 0.04, r.bottom() - s * 0.08),
            ];
            p.add(egui::Shape::convex_polygon(tail, color, egui::Stroke::NONE));
        }
        Icon::Search => {
            let gc = c - egui::vec2(s * 0.06, s * 0.06);
            p.circle_stroke(gc, s * 0.24, stroke);
            let dir = egui::vec2(0.72, 0.72).normalized();
            p.line_segment(
                [gc + dir * s * 0.24, gc + dir * s * 0.46],
                egui::Stroke::new(stroke.width * 1.3, color),
            );
        }
        Icon::Help => {
            p.circle_stroke(c, s * 0.38, stroke);
            p.text(
                c,
                egui::Align2::CENTER_CENTER,
                "?",
                egui::FontId::proportional(s * 0.5),
                color,
            );
        }
        Icon::Rec => {
            p.circle_filled(c, s * 0.3, color);
        }
        Icon::Camera => {
            p.rect_stroke(
                r.shrink(s * 0.16),
                s * 0.06,
                stroke,
                egui::StrokeKind::Middle,
            );
            p.circle_stroke(c, s * 0.16, stroke);
        }
    }
    resp
}

/// `icon_sized` at the default 15 px cell used inline with text.
pub fn icon(ui: &mut Ui, kind: Icon, color: Color32) -> egui::Response {
    icon_sized(ui, kind, color, 15.0)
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
