//! The application: gathers one snapshot of all links per frame, draws the panels, executes the
//! actions the panels requested (with confirmation where needed).

use std::collections::{BTreeMap, BTreeSet};

use dn_gcs_core::health::{self, Authority, Check, Who};
use dn_gcs_core::mav::{LinkCmd, VehicleState};
use dn_gcs_core::ros::interface::{AutonomyStatus, ExecutiveStatus, ObjectsMsg};
use dn_gcs_core::ros::state::TopicStat;
use dn_gcs_core::session::Session;
use dn_gcs_core::simctl::SimState;
use dn_gcs_core::util::{unix_now, Level, LogLine};
use egui::{Color32, RichText};

use crate::input::Input;
use crate::map_view::MapView;
use crate::sound::Sound;
use crate::style::{self, level_color, pill, who_color};

/// Everything the panels need for one frame (copied out of the link threads).
pub struct Snap {
    pub v: VehicleState,
    pub ros_now: f64,
    pub ros_configured: bool,
    pub ros_open: bool,
    pub ros_err: Option<String>,
    pub ros_up: bool,
    pub ros_rtt: Option<f64>,
    pub ros_compat: Option<String>,
    pub ros_topics: BTreeMap<String, TopicStat>,
    pub ros_log: Vec<LogLine>,
    pub autonomy: Option<AutonomyStatus>,
    pub exec: Option<ExecutiveStatus>,
    pub objects: Option<ObjectsMsg>,
    pub sim: Option<SimState>,
    pub auth: Authority,
    pub checks: Vec<Check>,
    pub replay: bool,
}

#[derive(Debug, Clone)]
pub enum SimAction {
    Scene(Option<i64>, Option<String>),
    Camera(String),
    Restart(String),
    Shutdown,
    FetchLog(String),
    FetchRuns,
    FetchRun(String, String),
}

#[derive(Debug, Clone)]
pub enum Action {
    Mav(LinkCmd),
    Ros(String),
    Sim(SimAction),
    ClearTrail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Messages,
    Inspector,
    Params,
    Training,
    Scene,
    Recording,
    Help,
}

/// UI-only state of the panels.
pub struct UiState {
    pub takeoff_alt: f32,
    pub tab: Tab,
    pub param_filter: String,
    pub param_edit: BTreeMap<String, String>,
    pub insp_filter: String,
    pub selected_module: Option<String>,
    pub scene_seed: String,
    pub scene_split: String,
    pub log_name: String,
    pub run_metrics: BTreeSet<String>,
    pub run_key: String,
    pub run_task_filter: String,
    pub confirm: Option<(String, Action)>,
    pub sound_enabled: bool,
}

pub struct GcsApp {
    pub s: Session,
    cfg_src: String,
    input: Input,
    sound: Sound,
    map: MapView,
    ui: UiState,
    actions: Vec<Action>,
    last_status_total: u64,
    last_who: Option<Who>,
    last_events_total: u64,
    pub alerts: Vec<(Level, String)>,
}

impl GcsApp {
    pub fn new(cc: &eframe::CreationContext<'_>, s: Session, cfg_src: String) -> Self {
        let mut vis = egui::Visuals::dark();
        vis.panel_fill = Color32::from_rgb(22, 25, 31);
        vis.extreme_bg_color = Color32::from_rgb(14, 16, 20);
        vis.faint_bg_color = Color32::from_rgb(28, 32, 39);
        vis.code_bg_color = Color32::from_rgb(28, 32, 39);
        vis.selection.bg_fill = style::PILOT.gamma_multiply(0.45);
        vis.selection.stroke = egui::Stroke::new(1.0, style::PILOT);
        vis.hyperlink_color = style::PILOT;
        cc.egui_ctx.set_visuals(vis);
        cc.egui_ctx.style_mut(|st| {
            st.spacing.item_spacing = egui::vec2(8.0, 6.0);
            st.spacing.button_padding = egui::vec2(8.0, 4.0);
        });
        let tko = s.cfg.gcs.takeoff_alt;
        let sound = Sound::new(s.cfg.gcs.sound);
        let sound_enabled = s.cfg.gcs.sound;
        Self {
            s,
            cfg_src,
            input: Input::new(),
            sound,
            map: MapView::new(),
            ui: UiState {
                takeoff_alt: tko,
                tab: Tab::Messages,
                param_filter: String::new(),
                param_edit: BTreeMap::new(),
                insp_filter: String::new(),
                selected_module: None,
                scene_seed: String::new(),
                scene_split: String::new(),
                log_name: "sim".into(),
                run_metrics: BTreeSet::new(),
                run_key: String::new(),
                run_task_filter: String::new(),
                confirm: None,
                sound_enabled,
            },
            actions: Vec::new(),
            last_status_total: 0,
            last_who: None,
            last_events_total: 0,
            alerts: Vec::new(),
        }
    }

    fn snap(&self) -> Snap {
        let v = self.s.mav.snapshot();
        let now = self.s.mav.now();
        let ros_now = self.s.ros_now();
        let (
            ros_open,
            ros_err,
            ros_up,
            ros_rtt,
            ros_compat,
            ros_topics,
            ros_log,
            autonomy,
            exec,
            objects,
        ) = {
            let r = self.s.ros_state.lock().unwrap();
            (
                r.session_open,
                r.session_error.clone(),
                r.link_up(ros_now),
                r.rtt_ms.filter(|_| ros_now - r.last_pong_t < 6.0),
                r.compat_warning.clone(),
                r.topics.clone(),
                r.log.lines.iter().rev().take(40).cloned().collect(),
                r.autonomy_fresh(ros_now).cloned(),
                r.executive_fresh(ros_now).cloned(),
                r.objects.as_ref().map(|o| o.value.clone()),
            )
        };
        let sim = self.s.sim.as_ref().map(|c| c.state.lock().unwrap().clone());
        let auth = health::authority(&v, exec.as_ref(), autonomy.as_ref());
        let checks = health::preflight(&v, now, unix_now());
        Snap {
            ros_configured: !self.s.profile.zenoh.is_empty() || self.s.is_replay(),
            v,
            ros_now,
            ros_open,
            ros_err,
            ros_up,
            ros_rtt,
            ros_compat,
            ros_topics,
            ros_log,
            autonomy,
            exec,
            objects,
            sim,
            auth,
            checks,
            replay: self.s.is_replay(),
        }
    }

    fn compute_alerts(&mut self, sn: &Snap) {
        let mut a: Vec<(Level, String)> = Vec::new();
        if sn.auth.level >= Level::Warn && sn.auth.who == Who::Autonomy {
            a.push((
                sn.auth.level,
                format!("{} - {}", sn.auth.label, sn.auth.detail),
            ));
        }
        if !sn.v.connected {
            a.push((
                Level::Error,
                format!("No MAVLink link to PX4 ({})", sn.v.link.endpoint),
            ));
        }
        for c in &sn.checks {
            if c.level >= Level::Warn && c.name != "MAVLink link" {
                a.push((c.level, format!("{}: {}", c.name, c.detail)));
            }
        }
        if sn.ros_configured && !sn.ros_up && !sn.replay {
            a.push((
                Level::Warn,
                "ROS link down: autonomy info unavailable (flight control via MAVLink unaffected)"
                    .into(),
            ));
        }
        if let Some(w) = &sn.ros_compat {
            a.push((Level::Warn, w.clone()));
        }
        if let Some(au) = &sn.autonomy {
            if let Some(e) = &au.avoidance_error {
                a.push((Level::Warn, format!("avoidance layer: {e}")));
            }
        }
        if let Some(sim) = &sn.sim {
            if sim.available {
                if let Some(st) = sim.launcher_state() {
                    if st.contains("crash") {
                        a.push((Level::Error, format!("simulator: {st}")));
                    }
                }
            }
        }
        a.sort_by(|x, y| y.0.cmp(&x.0));
        // sound on new error-level PX4 messages, link loss, authority changes to autonomy/unknown
        let mut beep = false;
        let new_texts =
            sn.v.status_text_total
                .saturating_sub(self.last_status_total);
        if new_texts > 0
            && sn
                .v
                .status_text
                .iter()
                .rev()
                .take(new_texts as usize)
                .any(|t| t.severity <= 3)
        {
            beep = true;
        }
        self.last_status_total = sn.v.status_text_total;
        let new_ev = sn.v.events.total.saturating_sub(self.last_events_total);
        if new_ev > 0
            && sn
                .v
                .events
                .lines
                .iter()
                .rev()
                .take(new_ev as usize)
                .any(|l| l.level == Level::Error)
        {
            beep = true;
        }
        self.last_events_total = sn.v.events.total;
        if self.last_who.is_some() && self.last_who != Some(sn.auth.who) {
            self.s.mav.event(
                Level::Info,
                &format!("control: {} ({})", sn.auth.label, sn.auth.detail),
            );
            if matches!(sn.auth.who, Who::Autonomy | Who::NoLink) {
                beep = true;
            }
        }
        self.last_who = Some(sn.auth.who);
        self.sound.enabled = self.ui.sound_enabled;
        if beep {
            self.sound.warn();
        }
        self.alerts = a;
    }

    fn execute(&mut self, a: Action) {
        let replay = self.s.is_replay();
        match a {
            Action::Mav(c) => {
                if replay {
                    self.s
                        .mav
                        .event(Level::Warn, "replay: commands are disabled");
                } else {
                    self.s.mav.send(c);
                }
            }
            Action::Ros(j) => {
                if replay || !self.s.ros_command(&j) {
                    self.s
                        .mav
                        .event(Level::Warn, "autonomy command not sent (no ROS link)");
                }
            }
            Action::Sim(sa) => {
                let Some(c) = &self.s.sim else { return };
                match sa {
                    SimAction::Scene(seed, split) => {
                        c.change_scene(seed, split);
                        self.map.trail.clear();
                        self.map.fit_pending = true;
                    }
                    SimAction::Camera(m) => c.camera(&m),
                    SimAction::Restart(n) => c.restart_proc(&n),
                    SimAction::Shutdown => c.shutdown(),
                    SimAction::FetchLog(n) => c.fetch_log(&n),
                    SimAction::FetchRuns => c.fetch_runs(),
                    SimAction::FetchRun(t, i) => c.fetch_run(&t, &i),
                }
            }
            Action::ClearTrail => self.map.trail.clear(),
        }
    }

    fn top_bar(&mut self, ctx: &egui::Context, sn: &Snap) {
        egui::TopBottomPanel::top("top")
            .exact_height(44.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    style::icon_sized(ui, style::Icon::Drone, style::PILOT, 20.0);
                    ui.label(RichText::new("DroneNation").size(18.0).strong());
                    ui.label(RichText::new(&self.s.profile_name).color(style::MUTED));
                    ui.separator();
                    // who is in control (prominent)
                    let c = who_color(sn.auth.who);
                    let who_icon = match sn.auth.who {
                        Who::NoLink => style::Icon::Cross,
                        Who::Disarmed => style::Icon::Square,
                        Who::Pilot => style::Icon::Joystick,
                        Who::Px4Auto => style::Icon::Shield,
                        Who::Autonomy => style::Icon::Brain,
                    };
                    egui::Frame::new()
                        .fill(c.gamma_multiply(0.35))
                        .stroke(egui::Stroke::new(2.0, c))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(12, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                style::icon_sized(ui, who_icon, Color32::WHITE, 18.0);
                                ui.label(
                                    RichText::new(format!("IN CONTROL: {}", sn.auth.label))
                                        .size(17.0)
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .on_hover_text(&sn.auth.detail);
                            });
                        });
                    ui.separator();
                    let v = &sn.v;
                    let l = &v.link;
                    let mav_col = if !v.connected {
                        style::ERR
                    } else if l.loss_pct > 10.0 {
                        style::WARN
                    } else {
                        style::OK
                    };
                    let mav_txt = if v.connected {
                        format!(
                            "MAVLink {:.0} Hz · RTT {} ms · loss {:.0}%",
                            l.rate_hz,
                            style::fmt_opt(l.rtt_ms, 0),
                            l.loss_pct
                        )
                    } else {
                        "MAVLink: no link".into()
                    };
                    pill(ui, mav_txt, mav_col).on_hover_text(&l.endpoint);
                    if sn.ros_configured {
                        let (t, c) = if sn.ros_up {
                            (
                                format!("ROS/Zenoh · RTT {} ms", style::fmt_opt(sn.ros_rtt, 0)),
                                style::OK,
                            )
                        } else if sn.ros_open {
                            ("ROS/Zenoh: no data".to_string(), style::WARN)
                        } else {
                            ("ROS/Zenoh: connecting".to_string(), style::WARN)
                        };
                        pill(ui, t, c).on_hover_text(self.s.profile.zenoh.join(", "));
                    } else {
                        pill(ui, "ROS link off", style::MUTED);
                    }
                    pill(
                        ui,
                        if v.armed { "ARMED" } else { "disarmed" },
                        if v.armed { style::WARN } else { style::INFO },
                    );
                    pill(
                        ui,
                        &v.mode,
                        if v.mode == "Offboard" {
                            style::AUTO
                        } else {
                            style::INFO
                        },
                    );
                    if !v.landed_state.is_empty() {
                        pill(ui, &v.landed_state, style::INFO);
                    }
                    let bc = match v.battery_pct {
                        Some(p) if p < 20.0 => style::ERR,
                        Some(p) if p < 35.0 => style::WARN,
                        Some(_) => style::OK,
                        None => style::INFO,
                    };
                    pill(
                        ui,
                        format!(
                            "bat {}%",
                            style::fmt_opt(v.battery_pct.map(|x| x as f64), 0)
                        ),
                        bc,
                    );
                    if let Some(sim) = &sn.sim {
                        if sim.available {
                            let st = sim.launcher_state().unwrap_or("?").to_string();
                            let name = sim
                                .scene
                                .as_ref()
                                .map(|f| f.name.clone())
                                .unwrap_or_default();
                            pill(
                                ui,
                                format!("SIM {st} · {name}"),
                                if st == "running" {
                                    style::OK
                                } else {
                                    style::WARN
                                },
                            );
                        } else {
                            pill(ui, "SIM control: unreachable", style::MUTED);
                        }
                    }
                    let (found, total) = self.map.found_count();
                    if total > 0 {
                        pill(
                            ui,
                            format!("bears {found}/{total} found"),
                            if found == total { style::OK } else { style::INFO },
                        )
                        .on_hover_text(
                            "Ground-truth bears found this sim session (the bear was ahead of the \
                             drone's true heading, inside the front camera's cone). Operator display \
                             only, not known to the drone.",
                        );
                    }
                    if sn.replay {
                        pill(ui, "REPLAY", style::AUTO);
                    } else if let Some(r) = &self.s.recorder {
                        pill(ui, "REC", style::ERR).on_hover_text(r.dir.display().to_string());
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.checkbox(&mut self.ui.sound_enabled, "sound")
                            .on_hover_text(if self.sound.available() {
                                "beep on new errors (PX4 errors, link loss, autonomy takes control)"
                            } else {
                                "no paplay/aplay + sound file found"
                            });
                    });
                });
            });
    }

    fn alert_strip(&self, ctx: &egui::Context) {
        if self.alerts.is_empty() {
            return;
        }
        egui::TopBottomPanel::top("alerts").show(ctx, |ui| {
            for (lvl, text) in self.alerts.iter().take(3) {
                ui.horizontal(|ui| {
                    style::dot(ui, level_color(*lvl));
                    ui.label(RichText::new(text).color(level_color(*lvl)));
                });
            }
            if self.alerts.len() > 3 {
                ui.label(
                    RichText::new(format!(
                        "+{} more (pre-flight panel)",
                        self.alerts.len() - 3
                    ))
                    .color(style::MUTED)
                    .small(),
                );
            }
        });
    }
}

impl eframe::App for GcsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // sticks first (sent from the link thread at 20 Hz while fresh)
        if let Some(s) = self.input.poll(ctx) {
            if !self.s.is_replay() {
                self.s.mav.set_sticks(s[0], s[1], s[2], s[3]);
            }
        }
        if let Some(note) = self.input.watchdog_note.take() {
            self.s.mav.event(Level::Warn, &note);
        }
        let sn = self.snap();
        self.compute_alerts(&sn);
        if let Some(p) = sn.v.position_enu {
            self.map.trail.push([p[0] as f64, p[1] as f64, p[2] as f64]);
        }
        self.top_bar(ctx, &sn);
        self.alert_strip(ctx);
        let mut actions = std::mem::take(&mut self.actions);
        if !self.s.is_replay() {
            actions.extend(self.map.tick_mission(&sn, &self.s));
        }
        egui::SidePanel::left("pilot")
            .resizable(true)
            .default_width(330.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    crate::panels::pilot(ui, &sn, &mut self.ui, &mut self.input, &mut actions);
                });
            });
        egui::SidePanel::right("autonomy")
            .resizable(true)
            .default_width(370.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    crate::panels::autonomy(ui, &sn, &mut self.ui, &mut actions);
                });
            });
        egui::TopBottomPanel::bottom("tabs")
            .resizable(true)
            .default_height(290.0)
            .show(ctx, |ui| {
                crate::panels::tabs(ui, &sn, &mut self.ui, &self.s, &self.cfg_src, &mut actions);
            });
        egui::CentralPanel::default().show(ctx, |ui| {
            self.map.show(ui, &sn, &self.s, &mut actions);
        });
        // confirmation dialog
        if let Some((text, act)) = self.ui.confirm.clone() {
            let mut close = false;
            egui::Window::new("Confirm")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(RichText::new(text).size(16.0));
                    ui.horizontal(|ui| {
                        if ui.button(RichText::new("Yes").strong()).clicked() {
                            actions.push(act.clone());
                            close = true;
                        }
                        if ui.button("Cancel").clicked() {
                            close = true;
                        }
                    });
                });
            if close {
                self.ui.confirm = None;
            }
        }
        for a in actions {
            self.execute(a);
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.s.close();
    }
}
