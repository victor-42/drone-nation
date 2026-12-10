//! The layered 2D map (PX4 local frame, ENU): pan (drag), zoom (wheel), click-to-go-to.

use dn_gcs_core::map::{FloorPlan, Trail, View};
use dn_gcs_core::ros::cdr::Grid;
use dn_gcs_core::ros::interface::{cmd, ObjectHypothesis};
use dn_gcs_core::session::Session;
use dn_gcs_core::util::unix_now;
use dn_gcs_core::waypoints::{MissionState, WaypointMission};
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, TextureHandle};

use crate::app::{Action, Snap};
use crate::style;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ClickMode {
    Goto,
    Waypoint,
    None,
}

/// Map layer of the simulator's true bear positions (scene file). Operator display only.
pub const GT_BEARS_LABEL: &str = "bears: SIM GROUND TRUTH (not known to the drone)";
const GT_BEAR_COLOR: Color32 = Color32::from_rgb(230, 80, 200);
const FOUND_BEAR_COLOR: Color32 = Color32::from_rgb(90, 220, 110);
/// Front-camera cone a bear must be in, ground truth only, to count as "found" in the operator view -
/// the real detector only looks out of the front of the airframe (`dn_sim.sensors.detector.DetectorConfig`:
/// hfov_deg 69, max_range 5 m). This is a flat 2D heading/range gate (no vertical FOV, no occlusion, no
/// detection probability), so the GCS can show search progress without the search-v2 detector/belief
/// pipeline being wired into the live demo yet.
const FOUND_HALF_FOV_RAD: f64 = 69.0 * std::f64::consts::PI / 180.0 / 2.0;
const FOUND_RANGE_M: f64 = 5.0;
/// How close a confirmed belief hypothesis must be to a ground-truth bear to count as "that bear, as
/// registered/written down by the drone" in `bear_rows` (operator comparison only).
const MATCH_RADIUS_M: f64 = 1.0;

/// One ground-truth bear, operator-only: whether it should have been seen (`found_bears`, this session)
/// and, if so, the nearest confirmed belief hypothesis the autonomy itself actually wrote down for it
/// (`None` = the autonomy has not registered it, even though the GCS's privileged view says it was in
/// the front camera's cone). See `MapView::bear_rows`.
#[derive(Debug, Clone)]
pub struct BearRow {
    pub index: usize,
    pub position: [f64; 2],
    pub should_have_seen: bool,
    pub registered: Option<ObjectHypothesis>,
}

pub struct Layers {
    pub floorplan: bool,
    pub gt_objects: bool,
    pub occupancy: bool,
    pub coverage: bool,
    pub hypotheses: bool,
    pub trail: bool,
    pub plan: bool,
    pub candidates: bool,
    pub true_pose: bool,
    pub grid: bool,
}

pub struct MapView {
    pub view: View,
    pub trail: Trail,
    pub layers: Layers,
    pub click: ClickMode,
    pub follow: bool,
    pub fit_pending: bool,
    /// waypoint sequence (core; ticked every frame by the app)
    pub mission: WaypointMission,
    mission_events_seen: usize,
    occ_tex: Option<(u64, TextureHandle, Grid)>,
    cov_tex: Option<(u64, TextureHandle, Grid)>,
    last_click: Option<[f64; 2]>,
    scene_key: String,
    /// ground-truth "found" bears (index into the floor plan's `objects`), reset on a new sim session
    found_bears: std::collections::BTreeSet<usize>,
    found_session: String,
    last_n_objects: usize,
}

fn grid_image(g: &Grid, occupancy: bool) -> egui::ColorImage {
    let (w, h) = (g.width as usize, g.height as usize);
    let mut rgba = vec![0u8; w * h * 4];
    for iy in 0..h {
        for ix in 0..w {
            let v = g.data[iy * w + ix];
            // image row 0 = top = highest y
            let i = ((h - 1 - iy) * w + ix) * 4;
            let c: [u8; 4] = if occupancy {
                if v >= 50 {
                    [255, 90, 70, 210]
                } else if v >= 0 {
                    [80, 200, 120, 60]
                } else {
                    [0, 0, 0, 0]
                }
            } else if v >= 50 {
                [90, 170, 255, 95]
            } else if v >= 0 {
                [255, 200, 60, 45]
            } else {
                [0, 0, 0, 0]
            };
            rgba[i..i + 4].copy_from_slice(&c);
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba)
}

impl MapView {
    pub fn new() -> Self {
        Self {
            view: View::default(),
            trail: Trail::new(20000),
            layers: Layers {
                floorplan: true,
                // simulator ground truth: on by default for the demo (never fed to the autonomy; the
                // drone only knows the "bear hypotheses" from /dn/autonomy/objects) - the operator can
                // still hide it with the checkbox below
                gt_objects: true,
                occupancy: true,
                coverage: false,
                hypotheses: true,
                trail: true,
                plan: true,
                candidates: true,
                true_pose: true,
                grid: true,
            },
            click: ClickMode::Goto,
            follow: false,
            fit_pending: true,
            mission: WaypointMission::default(),
            mission_events_seen: 0,
            occ_tex: None,
            cov_tex: None,
            last_click: None,
            scene_key: String::new(),
            found_bears: std::collections::BTreeSet::new(),
            found_session: String::new(),
            last_n_objects: 0,
        }
    }

    /// (found, total) ground-truth bears for the current sim session - for the top-bar pill.
    pub fn found_count(&self) -> (usize, usize) {
        (self.found_bears.len(), self.last_n_objects)
    }

    /// Every ground-truth bear, with whether the drone should have seen it (this session) and, if so,
    /// the belief hypothesis the autonomy itself confirmed for it, if any - the "should have seen" vs
    /// "actually registered and written down" comparison for the autonomy panel. Operator-only: reads
    /// the GCS's own privileged scene/ground-truth view and the autonomy's public `/dn/autonomy/objects`,
    /// never the other way around.
    pub fn bear_rows(&self, sn: &Snap, s: &Session) -> Vec<BearRow> {
        let shift = dn_gcs_core::map::home_shift(sn.v.home_enu);
        let floorplan: Option<FloorPlan> = sn
            .sim
            .as_ref()
            .and_then(|x| x.scene.as_ref().map(|f| f.shifted(shift)))
            .or_else(|| s.floorplan.clone());
        let Some(fp) = floorplan else { return Vec::new() };
        let hyps = sn.objects.as_ref().map(|o| o.objects.as_slice()).unwrap_or(&[]);
        fp.objects
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let p = fp.to_local.apply([o.x, o.y]);
                let registered = hyps
                    .iter()
                    .filter(|h| h.confirmed && h.position.len() >= 2)
                    .map(|h| (h, ((h.position[0] - p[0]).powi(2) + (h.position[1] - p[1]).powi(2)).sqrt()))
                    .filter(|(_, d)| *d <= MATCH_RADIUS_M)
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                    .map(|(h, _)| h.clone());
                BearRow { index: i, position: p, should_have_seen: self.found_bears.contains(&i), registered }
            })
            .collect()
    }

    /// Ground-truth "found" tracking (operator display only, see `FOUND_HALF_FOV_RAD`/`FOUND_RANGE_M`):
    /// a bear counts as found once it has been inside the front camera's cone - ahead of the vehicle's
    /// true heading, within range - not merely close to the drone (it has no side/rear/belly sensor).
    /// Resets whenever the sim session changes (new `tools/demo.sh` run or scene restart), not on a GCS
    /// reconnect.
    fn update_found(&mut self, sn: &Snap, floorplan: &Option<FloorPlan>, shift: [f64; 2]) {
        let session = sn
            .sim
            .as_ref()
            .and_then(|s| s.state.as_ref())
            .and_then(|v| v["session"]["session"].as_str())
            .unwrap_or("")
            .to_string();
        if session != self.found_session {
            self.found_session = session;
            self.found_bears.clear();
        }
        let Some(fp) = floorplan else {
            self.last_n_objects = 0;
            return;
        };
        self.last_n_objects = fp.objects.len();
        let sim = sn.sim.as_ref();
        let (Some(gt), Some(yaw)) = (
            sim.and_then(|s| s.gt_local()),
            sim.and_then(|s| s.gt_yaw()),
        ) else {
            return;
        };
        let gt = [gt[0] + shift[0], gt[1] + shift[1]];
        for (i, o) in fp.objects.iter().enumerate() {
            if self.found_bears.contains(&i) {
                continue;
            }
            let p = fp.to_local.apply([o.x, o.y]);
            let (dx, dy) = (p[0] - gt[0], p[1] - gt[1]);
            let dist = dx.hypot(dy);
            let bearing = dy.atan2(dx);
            let off_axis = (bearing - yaw + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
                - std::f64::consts::PI;
            if dist <= FOUND_RANGE_M && off_axis.abs() <= FOUND_HALF_FOV_RAD {
                self.found_bears.insert(i);
            }
        }
    }

    fn update_textures(&mut self, ctx: &egui::Context, s: &Session) {
        let st = s.ros_state.lock().unwrap();
        if let Some(m) = &st.map {
            if self.occ_tex.as_ref().map(|t| t.0) != Some(m.version) {
                let img = grid_image(&m.value, true);
                let tex = ctx.load_texture("occupancy", img, egui::TextureOptions::NEAREST);
                self.occ_tex = Some((m.version, tex, m.value.clone()));
            }
        }
        if let Some(m) = &st.coverage {
            if self.cov_tex.as_ref().map(|t| t.0) != Some(m.version) {
                let img = grid_image(&m.value, false);
                let tex = ctx.load_texture("coverage", img, egui::TextureOptions::NEAREST);
                self.cov_tex = Some((m.version, tex, m.value.clone()));
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, sn: &Snap, s: &Session, actions: &mut Vec<Action>) {
        self.update_textures(ui.ctx(), s);
        // sim scene: placed with the measured take-off spot (HOME_POSITION), see map::home_shift
        let shift = dn_gcs_core::map::home_shift(sn.v.home_enu);
        let floorplan: Option<FloorPlan> = sn
            .sim
            .as_ref()
            .and_then(|x| x.scene.as_ref().map(|f| f.shifted(shift)))
            .or_else(|| s.floorplan.clone());
        self.update_found(sn, &floorplan, shift);
        // toolbar
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Map").strong());
            ui.label(
                egui::RichText::new("PX4 local frame (ENU, origin = take-off)")
                    .color(style::MUTED)
                    .small(),
            );
            let l = &mut self.layers;
            ui.checkbox(&mut l.floorplan, "floor plan");
            ui.checkbox(&mut l.gt_objects, GT_BEARS_LABEL)
                .on_hover_text(
                "Teddy-bear positions from the simulator scene file (/simctl/v1/scene). SIM ONLY, \
                     operator display: the drone does not know them and they are never sent to the \
                     autonomy. What the drone believes is the 'bear hypotheses' layer.",
            );
            ui.checkbox(&mut l.occupancy, "occupancy");
            ui.checkbox(&mut l.coverage, "coverage");
            ui.checkbox(&mut l.hypotheses, "bear hypotheses")
                .on_hover_text(
                "Object belief of the autonomy (/dn/autonomy/objects): orange ring = hypothesis \
                     (radius ~ confidence), green = confirmed.",
            );
            ui.checkbox(&mut l.trail, "trajectory");
            ui.checkbox(&mut l.plan, "path/goal");
            ui.checkbox(&mut l.candidates, "candidates");
            ui.checkbox(&mut l.true_pose, "true pose");
            ui.checkbox(&mut l.grid, "1 m grid");
            ui.separator();
            ui.label("click:");
            ui.selectable_value(&mut self.click, ClickMode::Goto, "autonomy go-to")
                .on_hover_text(
                    "click = one autonomy go-to (flies in Offboard); shift-click = add waypoint",
                );
            ui.selectable_value(&mut self.click, ClickMode::Waypoint, "add waypoint")
                .on_hover_text("click = append a waypoint (also: shift-click in any mode)");
            ui.selectable_value(&mut self.click, ClickMode::None, "nothing");
            ui.checkbox(&mut self.follow, "follow vehicle");
            if ui.button("fit").clicked() {
                self.fit_pending = true;
            }
            if ui.button("clear trail").clicked() {
                actions.push(Action::ClearTrail);
            }
        });
        // waypoint mission bar
        ui.horizontal_wrapped(|ui| {
            let m = &mut self.mission;
            ui.label(egui::RichText::new("Waypoints").strong());
            let col = match m.state {
                MissionState::Running => style::AUTO,
                MissionState::Failed(_) => style::ERR,
                MissionState::Done => style::OK,
                _ => style::MUTED,
            };
            ui.label(egui::RichText::new(m.summary()).color(col));
            let now = unix_now();
            if ui
                .add_enabled(
                    !m.points.is_empty() && !m.is_running(),
                    egui::Button::new("▶ start"),
                )
                .on_hover_text(
                    "send the waypoints one by one as autonomy go-to goals (advance on arrival); \
                     the autonomy flies only in Offboard",
                )
                .clicked()
            {
                for c in m.start(now) {
                    actions.push(Action::Ros(c));
                }
            }
            if ui
                .add_enabled(m.is_running(), egui::Button::new("■ stop"))
                .clicked()
            {
                for c in m.stop(now) {
                    actions.push(Action::Ros(c));
                }
            }
            if ui
                .add_enabled(
                    !m.points.is_empty() && !m.is_running(),
                    egui::Button::new("undo last"),
                )
                .clicked()
            {
                m.points.pop();
            }
            if ui
                .add_enabled(!m.points.is_empty(), egui::Button::new("clear"))
                .clicked()
            {
                for c in m.clear(now) {
                    actions.push(Action::Ros(c));
                }
            }
            for (i, p) in m.points.iter().enumerate() {
                ui.label(
                    egui::RichText::new(format!("{}: {:.1},{:.1}", i + 1, p[0], p[1]))
                        .small()
                        .color(style::MUTED),
                );
            }
        });
        if self.layers.gt_objects {
            let bears = self.bear_rows(sn, s);
            if !bears.is_empty() {
                egui::CollapsingHeader::new(format!(
                    "Bears: should have seen {}/{}, registered by the drone {}/{}",
                    bears.iter().filter(|b| b.should_have_seen).count(),
                    bears.len(),
                    bears.iter().filter(|b| b.registered.is_some()).count(),
                    bears.len()
                ))
                .default_open(false)
                .show(ui, |ui| {
                    for b in &bears {
                        let (status, color) = match (&b.registered, b.should_have_seen) {
                            (Some(_), _) => ("REGISTERED", FOUND_BEAR_COLOR),
                            (None, true) => ("should have seen, NOT registered", style::WARN),
                            (None, false) => ("not yet in view", style::MUTED),
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "GT #{} ({:.1},{:.1})",
                                    b.index, b.position[0], b.position[1]
                                ))
                                .monospace(),
                            );
                            ui.label(egui::RichText::new(status).color(color).strong());
                            if let Some(h) = &b.registered {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "id {} · {:.0}% · n_det {} · n_close {} · closest {} m · pos ({:.2},{:.2},{:.2})",
                                        h.id,
                                        100.0 * h.confidence,
                                        h.n_detections,
                                        h.n_close,
                                        h.closest_view_m.map(|v| format!("{v:.2}")).unwrap_or("--".into()),
                                        h.position.first().copied().unwrap_or(0.0),
                                        h.position.get(1).copied().unwrap_or(0.0),
                                        h.position.get(2).copied().unwrap_or(0.0)
                                    ))
                                    .small()
                                    .color(style::MUTED),
                                );
                            }
                        });
                    }
                });
            }
        }
        let avail = ui.available_size();
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        let size = [rect.width() as f64, rect.height() as f64];
        let origin = [rect.min.x as f64, rect.min.y as f64];
        painter.rect_filled(rect, 0.0, Color32::from_rgb(14, 16, 20));
        // fit on new scene
        let key = floorplan
            .as_ref()
            .map(|f| f.name.clone())
            .unwrap_or_default();
        if key != self.scene_key {
            self.scene_key = key;
            self.fit_pending = true;
        }
        if self.fit_pending && size[0] > 50.0 {
            let b = floorplan
                .as_ref()
                .and_then(|f| f.local_bounds())
                .unwrap_or([-8.0, -8.0, 8.0, 8.0]);
            self.view.fit(b, size, 1.0);
            self.fit_pending = false;
        }
        // interaction
        if resp.dragged() {
            let d = resp.drag_delta();
            self.view.pan_px([d.x as f64, d.y as f64]);
            self.follow = false;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                if let Some(hp) = resp.hover_pos() {
                    self.view.zoom_at(
                        (scroll as f64 / 200.0).exp(),
                        [hp.x as f64, hp.y as f64],
                        size,
                        origin,
                    );
                }
            }
        }
        if self.follow {
            if let Some(p) = sn.v.position_enu {
                self.view.center = [p[0] as f64, p[1] as f64];
            }
        }
        let v = self.view;
        let to = |p: [f64; 2]| -> Pos2 {
            let q = v.to_screen(p, size, origin);
            pos2(q[0] as f32, q[1] as f32)
        };
        let painter = painter.with_clip_rect(rect);
        // ------------------------------------------------ floor plan
        if let (Some(fp), true) = (&floorplan, self.layers.floorplan) {
            let tl = fp.to_local;
            let poly = |r: &dn_gcs_core::map::Rect| -> Vec<Pos2> {
                [[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1]]
                    .iter()
                    .map(|p| to(tl.apply(*p)))
                    .collect()
            };
            if let Some(e) = fp.extent {
                let r = dn_gcs_core::map::Rect {
                    x0: e[0],
                    y0: e[1],
                    x1: e[2],
                    y1: e[3],
                    z1: None,
                    kind: None,
                };
                painter.add(Shape::convex_polygon(
                    poly(&r),
                    Color32::from_rgb(27, 31, 38),
                    Stroke::NONE,
                ));
            }
            for f in &fp.furniture {
                let low = f.z1.unwrap_or(2.0) < 0.95;
                let c = if low {
                    Color32::from_rgba_unmultiplied(120, 140, 170, 70)
                } else {
                    Color32::from_rgba_unmultiplied(150, 160, 190, 170)
                };
                painter.add(Shape::convex_polygon(poly(f), c, Stroke::NONE));
            }
            for w in &fp.walls {
                painter.add(Shape::convex_polygon(
                    poly(w),
                    Color32::from_rgb(98, 106, 120),
                    Stroke::new(1.0, Color32::from_rgb(98, 106, 120)),
                ));
            }
        }
        // ------------------------------------------------ grids
        let draw_grid = |tex: &Option<(u64, TextureHandle, Grid)>| {
            if let Some((_, t, g)) = tex {
                let x0 = g.origin[0];
                let y0 = g.origin[1];
                let w = g.width as f64 * g.resolution as f64;
                let h = g.height as f64 * g.resolution as f64;
                let r = Rect::from_two_pos(to([x0, y0 + h]), to([x0 + w, y0]));
                painter.image(
                    t.id(),
                    r,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        };
        if self.layers.coverage {
            draw_grid(&self.cov_tex);
        }
        if self.layers.occupancy {
            draw_grid(&self.occ_tex);
        }
        if self.layers.grid {
            let b = v.bounds(size);
            let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 10));
            if v.scale > 6.0 {
                for x in (b[0].floor() as i64)..=(b[2].ceil() as i64) {
                    painter.line_segment([to([x as f64, b[1]]), to([x as f64, b[3]])], stroke);
                }
                for y in (b[1].floor() as i64)..=(b[3].ceil() as i64) {
                    painter.line_segment([to([b[0], y as f64]), to([b[2], y as f64])], stroke);
                }
            }
            // axes at the local origin
            painter.line_segment(
                [to([0.0, 0.0]), to([1.0, 0.0])],
                Stroke::new(2.0, Color32::from_rgb(200, 80, 80)),
            );
            painter.line_segment(
                [to([0.0, 0.0]), to([0.0, 1.0])],
                Stroke::new(2.0, Color32::from_rgb(80, 200, 80)),
            );
        }
        // sim ground-truth bears (operator display only, drawn as diamonds tagged "GT"/"FOUND" so they
        // cannot be confused with the autonomy's hypotheses); found ones (within FOUND_RADIUS_M of the
        // true vehicle position at some point this session) turn green with a check mark
        if let (Some(fp), true) = (&floorplan, self.layers.gt_objects) {
            for (i, o) in fp.objects.iter().enumerate() {
                let found = self.found_bears.contains(&i);
                let color = if found { FOUND_BEAR_COLOR } else { GT_BEAR_COLOR };
                let p = to(fp.to_local.apply([o.x, o.y]));
                let d = 6.0;
                painter.add(Shape::convex_polygon(
                    vec![
                        p + vec2(0.0, -d),
                        p + vec2(d, 0.0),
                        p + vec2(0.0, d),
                        p + vec2(-d, 0.0),
                    ],
                    color,
                    Stroke::new(1.0, Color32::WHITE),
                ));
                if found {
                    painter.text(
                        p,
                        Align2::CENTER_CENTER,
                        "✓",
                        FontId::proportional(9.0),
                        Color32::BLACK,
                    );
                }
                painter.text(
                    p + vec2(8.0, 8.0),
                    Align2::LEFT_TOP,
                    if found { "FOUND" } else { "GT" },
                    FontId::proportional(10.0),
                    color,
                );
            }
            if !fp.objects.is_empty() {
                painter.text(
                    rect.center_bottom() + vec2(0.0, -26.0),
                    Align2::CENTER_BOTTOM,
                    format!(
                        "GT: {}/{} bears found this session (SIM GROUND TRUTH, not known to the drone)",
                        self.found_bears.len(),
                        fp.objects.len()
                    ),
                    FontId::proportional(12.0),
                    GT_BEAR_COLOR,
                );
            }
        }
        // trajectory
        if self.layers.trail && self.trail.points.len() > 1 {
            let pts: Vec<Pos2> = self.trail.points.iter().map(|p| to([p[0], p[1]])).collect();
            painter.add(Shape::line(
                pts,
                Stroke::new(1.5, Color32::from_rgba_unmultiplied(78, 161, 255, 150)),
            ));
        }
        // home
        if let Some(h) = sn.v.home_enu {
            let p = to([h[0] as f64, h[1] as f64]);
            painter.text(
                p,
                Align2::CENTER_CENTER,
                "H",
                FontId::proportional(14.0),
                Color32::from_rgb(120, 220, 120),
            );
        }
        // autonomy overlays (already in the local frame)
        if let Some(au) = &sn.autonomy {
            if self.layers.candidates {
                for c in &au.candidates {
                    let p = to([c.x, c.y]);
                    let col = if c.selected {
                        Color32::from_rgb(255, 230, 90)
                    } else {
                        Color32::from_rgba_unmultiplied(255, 230, 90, 110)
                    };
                    painter.circle_stroke(
                        p,
                        if c.selected { 6.0 } else { 3.5 },
                        Stroke::new(1.5, col),
                    );
                    if let Some(y) = c.yaw {
                        let q = to([c.x + 0.35 * y.cos(), c.y + 0.35 * y.sin()]);
                        painter.line_segment([p, q], Stroke::new(1.0, col));
                    }
                }
            }
            if self.layers.plan {
                if let Some(path) = &au.path {
                    let pts: Vec<Pos2> = path
                        .iter()
                        .filter(|p| p.len() >= 2)
                        .map(|p| to([p[0], p[1]]))
                        .collect();
                    if pts.len() > 1 {
                        painter.extend(Shape::dashed_line(
                            &pts,
                            Stroke::new(2.0, style::AUTO),
                            6.0,
                            4.0,
                        ));
                    }
                }
                if let Some(sg) = &au.subgoal {
                    painter.circle_filled(
                        to([sg[0], sg[1]]),
                        4.0,
                        Color32::from_rgb(126, 224, 255),
                    );
                }
                if let Some(g) = &au.goal {
                    let p = to([g[0], g[1]]);
                    let s = Stroke::new(2.5, Color32::from_rgb(255, 92, 225));
                    painter.line_segment([p + vec2(-7.0, -7.0), p + vec2(7.0, 7.0)], s);
                    painter.line_segment([p + vec2(7.0, -7.0), p + vec2(-7.0, 7.0)], s);
                }
                if au.behaviour == "hold" {
                    if let Some(h) = &au.hold_point {
                        let p = to([h[0], h[1]]);
                        painter.rect_stroke(
                            Rect::from_center_size(p, vec2(10.0, 10.0)),
                            0.0,
                            Stroke::new(1.5, Color32::from_rgb(126, 224, 255)),
                            egui::StrokeKind::Middle,
                        );
                    }
                }
            }
        }
        if self.layers.hypotheses {
            if let Some(o) = &sn.objects {
                for h in &o.objects {
                    if h.position.len() < 2 {
                        continue;
                    }
                    let p = to([h.position[0], h.position[1]]);
                    let c = if h.confirmed {
                        style::OK
                    } else {
                        Color32::from_rgb(255, 140, 60)
                    };
                    painter.circle_stroke(p, 5.0 + 10.0 * h.confidence as f32, Stroke::new(2.0, c));
                    painter.text(
                        p + vec2(10.0, -10.0),
                        Align2::LEFT_BOTTOM,
                        format!("{} {:.0}%", h.class_name, 100.0 * h.confidence),
                        FontId::proportional(11.0),
                        c,
                    );
                }
            }
        }
        if let Some(c) = self.last_click {
            painter.circle_stroke(
                to(c),
                9.0,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 92, 225, 160)),
            );
        }
        // waypoints: numbered, connected, the current one filled
        if !self.mission.points.is_empty() {
            let wcol = Color32::from_rgb(255, 196, 64);
            let pts: Vec<Pos2> = self.mission.points.iter().map(|p| to(*p)).collect();
            if pts.len() > 1 {
                painter.extend(Shape::dashed_line(&pts, Stroke::new(1.5, wcol), 4.0, 4.0));
            }
            let running = self.mission.is_running();
            for (i, p) in pts.iter().enumerate() {
                if running && self.mission.index == i {
                    painter.circle_filled(*p, 8.0, wcol);
                } else {
                    painter.circle_stroke(*p, 8.0, Stroke::new(2.0, wcol));
                }
                painter.text(
                    *p + vec2(10.0, -10.0),
                    Align2::LEFT_BOTTOM,
                    format!("{}", i + 1),
                    FontId::proportional(13.0),
                    wcol,
                );
            }
        }
        // sim ground truth
        if self.layers.true_pose {
            if let Some(gt) = sn.sim.as_ref().and_then(|s| s.gt_local()) {
                let gt = [gt[0] + shift[0], gt[1] + shift[1]];
                painter.circle_stroke(to([gt[0], gt[1]]), 10.0, Stroke::new(1.5, Color32::WHITE));
            }
        }
        // vehicle
        if let Some(p) = sn.v.position_enu {
            let c = to([p[0] as f64, p[1] as f64]);
            let yaw = sn.v.yaw_enu;
            let r = 13.0;
            let pt = |a: f32, rr: f32| c + vec2(rr * a.cos(), -rr * a.sin());
            let col = style::who_color(sn.auth.who);
            let col = if sn.auth.who == dn_gcs_core::health::Who::Disarmed {
                style::PILOT
            } else {
                col
            };
            painter.add(Shape::convex_polygon(
                vec![
                    pt(yaw, r),
                    pt(yaw + 2.5, r),
                    pt(yaw + std::f32::consts::PI, r * 0.35),
                    pt(yaw - 2.5, r),
                ],
                col,
                Stroke::new(1.0, Color32::WHITE),
            ));
        }
        // scale bar + info
        let bar_m = [0.5, 1.0, 2.0, 5.0, 10.0]
            .into_iter()
            .find(|m| m * v.scale > 60.0)
            .unwrap_or(10.0);
        let a = rect.left_bottom() + vec2(12.0, -14.0);
        painter.line_segment(
            [a, a + vec2((bar_m * v.scale) as f32, 0.0)],
            Stroke::new(2.0, Color32::WHITE),
        );
        painter.text(
            a + vec2(0.0, -4.0),
            Align2::LEFT_BOTTOM,
            format!("{bar_m} m"),
            FontId::proportional(12.0),
            Color32::WHITE,
        );
        let mut info = String::new();
        if let Some(p) = sn.v.position_enu {
            info += &format!(
                "vehicle {:.2}, {:.2}, {:.2} m · hdg {:.0}°",
                p[0], p[1], p[2], sn.v.heading_deg
            );
        }
        if let Some(hp) = resp.hover_pos() {
            let w = v.to_world([hp.x as f64, hp.y as f64], size, origin);
            info += &format!("   cursor {:.2}, {:.2}", w[0], w[1]);
        }
        if let Some(fp) = &floorplan {
            info += &format!("   · {}", fp.name);
        }
        painter.text(
            rect.right_bottom() + vec2(-10.0, -8.0),
            Align2::RIGHT_BOTTOM,
            info,
            FontId::monospace(12.0),
            Color32::from_rgb(200, 205, 212),
        );
        let legend = "▲ vehicle (blue pilot / purple autonomy)  ○ white: sim truth  ✕ goal  - - path  ○ yellow: candidates  ○ orange/green: bear hypotheses (drone)  ◆ magenta GT: bears SIM GROUND TRUTH (not known to the drone)  ◆ green ✓: found this session";
        painter.text(
            rect.left_top() + vec2(8.0, 6.0),
            Align2::LEFT_TOP,
            legend,
            FontId::proportional(11.0),
            style::MUTED,
        );
        // click -> go-to, shift-click (or waypoint mode) -> add waypoint
        if resp.clicked() && self.click != ClickMode::None {
            if let Some(pp) = resp.interact_pointer_pos() {
                let w = v.to_world([pp.x as f64, pp.y as f64], size, origin);
                let shift = ui.input(|i| i.modifiers.shift);
                if shift || self.click == ClickMode::Waypoint {
                    self.mission.add(w);
                } else {
                    self.last_click = Some(w);
                    actions.push(Action::Ros(cmd::goto(w[0], w[1], None)));
                }
            }
        }
    }

    /// Advance the waypoint mission (called every frame); returns the autonomy commands to send. New
    /// mission events go to the GCS message log.
    pub fn tick_mission(&mut self, sn: &Snap, s: &Session) -> Vec<Action> {
        let pos = sn.v.position_enu.map(|p| [p[0] as f64, p[1] as f64]);
        let out = self
            .mission
            .tick(unix_now(), pos, sn.autonomy.as_ref())
            .into_iter()
            .map(Action::Ros)
            .collect();
        let ev = &self.mission.events;
        if self.mission_events_seen > ev.len() {
            self.mission_events_seen = 0;
        }
        for (_, text) in &ev[self.mission_events_seen..] {
            s.mav.event(
                dn_gcs_core::util::Level::Info,
                &format!("waypoints: {text}"),
            );
        }
        self.mission_events_seen = ev.len();
        out
    }
}
