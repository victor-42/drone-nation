//! Navball / attitude sphere widget (custom egui painter). All math (rotation, projection, marker
//! directions, frame conversions) lives in `dn_gcs_core::navball` and is unit-tested there; this
//! file only paints.
//!
//! The sphere is seen from behind the aircraft looking forward: the yellow aircraft symbol in the
//! centre is fixed, sky/ground rotate opposite to the vehicle (pitch up -> horizon moves down, roll
//! right -> horizon rotates counter-clockwise). The horizon mark under the centre is the compass
//! heading.

use dn_gcs_core::navball::{azel_to_ned, Attitude};
use egui::{epaint::Mesh, pos2, vec2, Align2, Color32, FontId, Painter, Pos2, Stroke, Ui};

pub const SKY_HORIZON: Color32 = Color32::from_rgb(92, 160, 222);
pub const SKY_ZENITH: Color32 = Color32::from_rgb(34, 86, 160);
pub const GROUND_HORIZON: Color32 = Color32::from_rgb(150, 100, 58);
pub const GROUND_NADIR: Color32 = Color32::from_rgb(84, 52, 28);
pub const AIRCRAFT: Color32 = Color32::from_rgb(255, 214, 10);
pub const PROGRADE: Color32 = Color32::from_rgb(70, 220, 90);
pub const GOAL: Color32 = Color32::from_rgb(235, 60, 220);

/// What to draw. Directions are world NED unit vectors (see `dn_gcs_core::navball`).
#[derive(Debug, Clone, Default)]
pub struct NavballData {
    pub attitude: Option<Attitude>,
    pub prograde: Option<[f64; 3]>,
    pub goal: Option<[f64; 3]>,
    /// draw dimmed (link lost / old data)
    pub stale: bool,
}

struct Ball {
    c: Pos2,
    r: f32,
    att: Attitude,
}

impl Ball {
    fn screen(&self, x: f64, y: f64) -> Pos2 {
        pos2(self.c.x + x as f32 * self.r, self.c.y - y as f32 * self.r)
    }

    /// Screen position of a world direction if it is on the visible hemisphere.
    fn vis(&self, d: [f64; 3]) -> Option<Pos2> {
        let p = self.att.project_ned(d);
        p.visible().then(|| self.screen(p.x, p.y))
    }

    /// Polyline through world directions; segments with a hidden end are skipped.
    fn poly(&self, p: &Painter, pts: impl Iterator<Item = [f64; 3]>, stroke: Stroke) {
        let mut prev: Option<Pos2> = None;
        for d in pts {
            let cur = self.vis(d);
            if let (Some(a), Some(b)) = (prev, cur) {
                p.line_segment([a, b], stroke);
            }
            prev = cur;
        }
    }
}

fn lerp(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
}

fn shade(c: Color32, k: f32) -> Color32 {
    let m = |x: u8| (x as f32 * k).clamp(0.0, 255.0) as u8;
    Color32::from_rgb(m(c.r()), m(c.g()), m(c.b()))
}

/// Paint the navball (square of side `size`) plus the numeric readout below it.
pub fn navball(ui: &mut Ui, size: f32, data: &NavballData) -> egui::Response {
    let (resp, painter) = ui.allocate_painter(vec2(size, size), egui::Sense::hover());
    let rect = resp.rect;
    let c = rect.center();
    let r = size * 0.5 - 3.0;
    let p = painter.with_clip_rect(rect.expand(2.0));

    let Some(att) = data.attitude else {
        p.circle_filled(c, r, Color32::from_rgb(38, 42, 48));
        p.circle_stroke(c, r, Stroke::new(2.0, Color32::from_gray(90)));
        p.text(
            c,
            Align2::CENTER_CENTER,
            "no attitude",
            FontId::proportional(14.0),
            Color32::from_gray(160),
        );
        aircraft(&p, c, r);
        return resp.on_hover_text("no MAVLink ATTITUDE received yet");
    };
    let ball = Ball { c, r, att };

    // --- sky / ground fill: polar screen grid, each vertex coloured by the world direction under it
    const RINGS: usize = 28;
    const SEGS: usize = 112;
    let mut mesh = Mesh::default();
    for i in 0..=RINGS {
        let rr = i as f64 / RINGS as f64;
        for j in 0..SEGS {
            let th = j as f64 / SEGS as f64 * std::f64::consts::TAU;
            let (x, y) = (rr * th.cos(), rr * th.sin());
            let d = att.unproject(x, y);
            let down = d[2] as f32; // NED: < 0 above the horizon
                                    // sharp-ish edge: blend over a tiny band around the horizon
            let sky_w = (0.5 - down * 40.0).clamp(0.0, 1.0);
            let sky = lerp(SKY_HORIZON, SKY_ZENITH, -down);
            let ground = lerp(GROUND_HORIZON, GROUND_NADIR, down);
            let col = lerp(ground, sky, sky_w);
            let depth = (1.0 - rr * rr).max(0.0).sqrt() as f32;
            mesh.colored_vertex(ball.screen(x, y), shade(col, 0.62 + 0.38 * depth));
        }
    }
    for i in 0..RINGS {
        for j in 0..SEGS {
            let a = (i * SEGS + j) as u32;
            let b = (i * SEGS + (j + 1) % SEGS) as u32;
            let a2 = a + SEGS as u32;
            let b2 = b + SEGS as u32;
            mesh.add_triangle(a, b, b2);
            mesh.add_triangle(a, b2, a2);
        }
    }
    p.add(egui::Shape::mesh(mesh));

    let faint = Stroke::new(1.0, Color32::from_white_alpha(55));
    let deg = |d: f64| d.to_radians();
    // latitude circles every 10 deg, meridians every 30 deg
    for el in (-80..=80).step_by(10).filter(|e| *e != 0) {
        let el = deg(el as f64);
        ball.poly(
            &p,
            (0..=120).map(|k| azel_to_ned(deg(k as f64 * 3.0), el)),
            faint,
        );
    }
    for az in (0..360).step_by(30) {
        let az = deg(az as f64);
        ball.poly(
            &p,
            (-88..=88)
                .step_by(4)
                .map(|e| azel_to_ned(az, deg(e as f64))),
            faint,
        );
    }
    // horizon
    ball.poly(
        &p,
        (0..=180).map(|k| azel_to_ned(deg(k as f64 * 2.0), 0.0)),
        Stroke::new(2.0, Color32::WHITE),
    );

    // pitch ladder at the current heading: bars every 10 deg, labels at +-30/+-60
    let hdg = att.yaw;
    let ladder = Stroke::new(1.5, Color32::from_white_alpha(220));
    for e in (-80..=80).step_by(10).filter(|e| *e != 0) {
        let el = deg(e as f64);
        let w = deg(if e % 30 == 0 { 9.0 } else { 5.0 }) / el.cos();
        ball.poly(
            &p,
            (0..=8).map(|k| azel_to_ned(hdg - w + 2.0 * w * k as f64 / 8.0, el)),
            ladder,
        );
        if e % 30 == 0 {
            for side in [-1.0, 1.0] {
                let d = azel_to_ned(hdg + side * (w + deg(5.0) / el.cos()), el);
                if let Some(pos) = ball.vis(d) {
                    p.text(
                        pos,
                        Align2::CENTER_CENTER,
                        format!("{e}"),
                        FontId::proportional(10.0),
                        Color32::WHITE,
                    );
                }
            }
        }
    }

    // heading ticks on the horizon every 10 deg, labels N/E/S/W + numbers every 30 deg
    for a in (0..360).step_by(10) {
        let az = deg(a as f64);
        let h = deg(if a % 30 == 0 { 3.0 } else { 1.5 });
        ball.poly(
            &p,
            [azel_to_ned(az, -h), azel_to_ned(az, h)].into_iter(),
            Stroke::new(1.5, Color32::WHITE),
        );
        if a % 30 == 0 {
            let d = azel_to_ned(az, deg(7.0));
            let pr = att.project_ned(d);
            if pr.depth > 0.25 {
                let (txt, font, col) = match a {
                    0 => ("N".to_string(), 14.0, Color32::from_rgb(255, 90, 80)),
                    90 => ("E".to_string(), 13.0, Color32::WHITE),
                    180 => ("S".to_string(), 13.0, Color32::WHITE),
                    270 => ("W".to_string(), 13.0, Color32::WHITE),
                    _ => (format!("{a}"), 10.0, Color32::from_white_alpha(230)),
                };
                p.text(
                    ball.screen(pr.x, pr.y),
                    Align2::CENTER_CENTER,
                    txt,
                    FontId::proportional(font),
                    col,
                );
            }
        }
    }

    // bezel
    p.circle_stroke(c, r, Stroke::new(2.5, Color32::from_gray(25)));
    p.circle_stroke(c, r + 1.5, Stroke::new(1.0, Color32::from_gray(120)));
    // heading index at the top of the bezel
    p.add(egui::Shape::convex_polygon(
        vec![
            pos2(c.x, c.y - r + 7.0),
            pos2(c.x - 5.0, c.y - r - 1.0),
            pos2(c.x + 5.0, c.y - r - 1.0),
        ],
        AIRCRAFT,
        Stroke::NONE,
    ));

    // markers
    if let Some(d) = data.prograde {
        let (x, y, vis) = att.project_ned(d).marker();
        prograde(&p, ball.screen(x, y), vis);
    }
    if let Some(d) = data.goal {
        let (x, y, vis) = att.project_ned(d).marker();
        goal(&p, ball.screen(x, y), vis);
    }
    aircraft(&p, c, r);

    if data.stale {
        p.circle_filled(c, r, Color32::from_black_alpha(130));
        p.text(
            c + vec2(0.0, r * 0.45),
            Align2::CENTER_CENTER,
            "stale",
            FontId::proportional(13.0),
            Color32::from_gray(220),
        );
    }
    resp
}

/// Fixed aircraft reference symbol (yellow "W" wings + centre dot).
fn aircraft(p: &Painter, c: Pos2, r: f32) {
    let s = r;
    let pts = [
        (-0.42, 0.0),
        (-0.18, 0.0),
        (-0.09, 0.09),
        (0.0, 0.0),
        (0.09, 0.09),
        (0.18, 0.0),
        (0.42, 0.0),
    ]
    .map(|(x, y)| pos2(c.x + x * s, c.y + y * s));
    let outline = Stroke::new(5.0, Color32::from_black_alpha(160));
    let st = Stroke::new(3.0, AIRCRAFT);
    for w in pts.windows(2) {
        p.line_segment([w[0], w[1]], outline);
    }
    for w in pts.windows(2) {
        p.line_segment([w[0], w[1]], st);
    }
    p.circle_filled(c, 2.5, AIRCRAFT);
}

/// Prograde marker: circle with three ticks (left, right, up); dimmed when on the rim (behind).
fn prograde(p: &Painter, pos: Pos2, visible: bool) {
    let col = if visible {
        PROGRADE
    } else {
        PROGRADE.gamma_multiply(0.45)
    };
    let st = Stroke::new(2.0, col);
    let rad = 7.0;
    p.circle_stroke(
        pos,
        rad + 0.5,
        Stroke::new(4.0, Color32::from_black_alpha(110)),
    );
    p.circle_stroke(pos, rad, st);
    p.line_segment([pos + vec2(-rad, 0.0), pos + vec2(-rad - 6.0, 0.0)], st);
    p.line_segment([pos + vec2(rad, 0.0), pos + vec2(rad + 6.0, 0.0)], st);
    p.line_segment([pos + vec2(0.0, -rad), pos + vec2(0.0, -rad - 6.0)], st);
    p.circle_filled(pos, 1.5, col);
}

/// Goal marker: magenta diamond; hollow + dimmed when on the rim (behind).
fn goal(p: &Painter, pos: Pos2, visible: bool) {
    let s = 8.0;
    let pts = vec![
        pos + vec2(0.0, -s),
        pos + vec2(s, 0.0),
        pos + vec2(0.0, s),
        pos + vec2(-s, 0.0),
    ];
    if visible {
        p.add(egui::Shape::convex_polygon(
            pts,
            GOAL.gamma_multiply(0.35),
            Stroke::new(2.0, GOAL),
        ));
    } else {
        p.add(egui::Shape::closed_line(
            pts,
            Stroke::new(2.0, GOAL.gamma_multiply(0.45)),
        ));
    }
}

/// Small legend + numeric attitude readout (below the ball).
pub fn readout(ui: &mut Ui, data: &NavballData) {
    let txt = match data.attitude {
        Some(a) => format!(
            "roll {:+.1}°   pitch {:+.1}°   hdg {:03.0}°",
            a.roll.to_degrees(),
            a.pitch.to_degrees(),
            a.heading_deg()
        ),
        None => "roll --   pitch --   hdg --".into(),
    };
    ui.label(egui::RichText::new(txt).monospace());
    ui.horizontal(|ui| {
        let (r, p) = ui.allocate_painter(vec2(22.0, 16.0), egui::Sense::hover());
        prograde(&p, r.rect.center(), data.prograde.is_some());
        ui.label(egui::RichText::new("prograde").small());
        let (r, p) = ui.allocate_painter(vec2(20.0, 16.0), egui::Sense::hover());
        goal(&p, r.rect.center(), data.goal.is_some());
        ui.label(egui::RichText::new("goal").small());
    });
}
