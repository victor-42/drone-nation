//! Side panels (pilot / autonomy) and the bottom tabs.

use dn_gcs_core::mav::LinkCmd;
use dn_gcs_core::px4;
use dn_gcs_core::ros::interface::cmd;
use dn_gcs_core::session::Session;
use dn_gcs_core::util::Level;
use egui::{Color32, RichText, Ui};
use serde_json::Value;

use crate::app::{Action, SimAction, Snap, Tab, UiState};
use crate::input::{Input, Source};
use crate::style::{self, dot, fmt_opt, fmt_vec, level_color};

fn section(ui: &mut Ui, title: &str, sub: &str) {
    let icon = match title {
        "Pilot" => style::Icon::Drone,
        "Manual control" => style::Icon::Joystick,
        "Pre-flight / health" => style::Icon::Shield,
        "Telemetry" => style::Icon::Signal,
        "Autonomy" => style::Icon::Brain,
        _ => style::Icon::List,
    };
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        egui::Frame::new()
            .fill(style::PILOT.gamma_multiply(0.16))
            .stroke(egui::Stroke::new(1.0, style::PILOT.gamma_multiply(0.55)))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(8, 3))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    style::icon(ui, icon, style::PILOT);
                    ui.label(RichText::new(title).size(14.0).strong().color(style::PILOT));
                });
            });
        if !sub.is_empty() {
            ui.label(RichText::new(sub).small().color(style::MUTED));
        }
    });
    ui.add_space(4.0);
    ui.separator();
    ui.add_space(2.0);
}

fn kv(ui: &mut Ui, id: &str, rows: &[(&str, String)]) {
    egui::Grid::new(id)
        .num_columns(2)
        .striped(true)
        .spacing([10.0, 2.0])
        .show(ui, |ui| {
            for (k, v) in rows {
                ui.label(RichText::new(*k).color(style::MUTED));
                ui.label(v);
                ui.end_row();
            }
        });
}

fn stick_widget(ui: &mut Ui, x: f32, y: f32, label: &str, active: bool) {
    let (r, p) = ui.allocate_painter(egui::vec2(96.0, 96.0), egui::Sense::hover());
    let rect = r.rect.shrink(6.0);
    p.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(1.0, Color32::from_rgb(58, 66, 80)),
        egui::StrokeKind::Middle,
    );
    let c = rect.center();
    p.line_segment(
        [egui::pos2(c.x, rect.top()), egui::pos2(c.x, rect.bottom())],
        egui::Stroke::new(1.0, Color32::from_rgb(58, 66, 80)),
    );
    p.line_segment(
        [egui::pos2(rect.left(), c.y), egui::pos2(rect.right(), c.y)],
        egui::Stroke::new(1.0, Color32::from_rgb(58, 66, 80)),
    );
    let pos = c + egui::vec2(x * rect.width() / 2.0, -y * rect.height() / 2.0);
    p.circle_filled(
        pos,
        7.0,
        if active {
            style::PILOT
        } else {
            Color32::from_rgb(85, 85, 85)
        },
    );
    p.text(
        rect.left_bottom() + egui::vec2(2.0, -2.0),
        egui::Align2::LEFT_BOTTOM,
        label,
        egui::FontId::proportional(10.0),
        style::MUTED,
    );
}

// ============================================================================ pilot (left)
/// Navball (attitude sphere) at the top of the pilot panel: attitude from MAVLink ATTITUDE,
/// prograde from LOCAL_POSITION_NED velocity, goal marker from the autonomy status (if fresh).
fn attitude_ball(ui: &mut Ui, sn: &Snap) {
    use dn_gcs_core::navball;
    let v = &sn.v;
    let pos = v.position_enu.map(|p| p.map(|x| x as f64)).or_else(|| {
        sn.autonomy
            .as_ref()
            .and_then(|a| a.position.as_ref())
            .filter(|p| p.len() >= 3)
            .map(|p| [p[0], p[1], p[2]])
    });
    let goal = match (pos, sn.autonomy.as_ref().and_then(|a| a.goal.as_ref())) {
        (Some(p), Some(g)) => navball::goal_direction_enu(p, g),
        _ => None,
    };
    let data = crate::navball::NavballData {
        attitude: v.attitude(),
        prograde: v
            .velocity_enu
            .and_then(|w| navball::prograde_from_enu_velocity(w.map(|x| x as f64))),
        goal,
        stale: v.attitude_t.is_some() && !v.connected,
    };
    ui.vertical_centered(|ui| {
        let size = ui.available_width().clamp(150.0, 240.0);
        crate::navball::navball(ui, size, &data);
        crate::navball::readout(ui, &data);
    });
}

pub fn pilot(ui: &mut Ui, sn: &Snap, st: &mut UiState, input: &mut Input, act: &mut Vec<Action>) {
    let v = &sn.v;
    let enabled = !sn.replay;
    section(ui, "Pilot", "MAVLink → PX4 (no ROS)");
    attitude_ball(ui, sn);
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.button(RichText::new("Arm").color(style::WARN)).clicked() {
                act.push(Action::Mav(LinkCmd::Arm));
            }
            if ui.button("Disarm").clicked() {
                act.push(Action::Mav(LinkCmd::Disarm { force: false }));
            }
            if ui
                .button("Disarm after touchdown")
                .on_hover_text(
                    "force disarm, only if resting on the ground (the sim X500 never auto-disarms)",
                )
                .clicked()
            {
                act.push(Action::Mav(LinkCmd::TouchdownDisarm));
            }
            if ui
                .button(RichText::new("Force disarm").color(style::ERR))
                .clicked()
            {
                st.confirm = Some((
                    "Force disarm? The drone falls if airborne.".into(),
                    Action::Mav(LinkCmd::Disarm { force: true }),
                ));
            }
        });
        ui.horizontal(|ui| {
            ui.label("alt");
            ui.add(
                egui::DragValue::new(&mut st.takeoff_alt)
                    .speed(0.05)
                    .range(0.5..=2.2)
                    .suffix(" m"),
            );
            if ui.button("Take off").clicked() {
                act.push(Action::Mav(LinkCmd::Takeoff(Some(st.takeoff_alt))));
            }
            if ui
                .button(RichText::new("Arm + take off").color(style::WARN))
                .clicked()
            {
                act.push(Action::Mav(LinkCmd::ArmTakeoff(Some(st.takeoff_alt))));
            }
        });
        ui.horizontal(|ui| {
            if ui.button(RichText::new("Land").strong()).clicked() {
                act.push(Action::Mav(LinkCmd::Land));
            }
            if ui
                .button("Return")
                .on_hover_text("PX4 v1.14 Return climbs and flies straight home - not indoor-safe")
                .clicked()
            {
                act.push(Action::Mav(LinkCmd::Return));
            }
            if ui.button("Hold").clicked() {
                act.push(Action::Mav(LinkCmd::Hold));
            }
        });
        ui.label(RichText::new("Flight mode").small().color(style::MUTED));
        ui.horizontal_wrapped(|ui| {
            for m in px4::PILOT_MODES {
                let active = v.mode == *m;
                let mut txt = RichText::new(*m);
                if *m == "Offboard" {
                    txt = txt.color(style::AUTO);
                }
                if active {
                    txt = txt.strong().underline();
                }
                if ui.selectable_label(active, txt).clicked() {
                    act.push(Action::Mav(LinkCmd::SetMode(m.to_string())));
                }
            }
        });
        if ui
            .button("Apply indoor parameter profile")
            .on_hover_text("MIS_TAKEOFF_ALT, RTL_RETURN_ALT, manual speeds, NAV_MC_ALT_RAD ...")
            .clicked()
        {
            act.push(Action::Mav(LinkCmd::ApplyParams(
                px4::INDOOR_PROFILE
                    .iter()
                    .map(|(k, v)| (k.to_string(), *v))
                    .collect(),
            )));
        }
    });

    section(ui, "Manual control", "virtual RC, MANUAL_CONTROL 20 Hz");
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal_wrapped(|ui| {
            let mut on = v.sticks_enabled;
            if ui.checkbox(&mut on, "send sticks").on_hover_text("stream MANUAL_CONTROL (PX4 SITL uses it as its RC)").changed() {
                act.push(Action::Mav(LinkCmd::SticksEnabled(on)));
            }
            ui.checkbox(&mut input.keyboard, RichText::new("Keyboard sticks").strong());
            ui.checkbox(&mut input.gamepad, "Gamepad");
        });
        let gp = match (&input.gamepad_name, &input.gamepad_error) {
            (Some(n), _) => format!("gamepad: {n}"),
            (None, Some(e)) => e.clone(),
            _ => "no gamepad connected".into(),
        };
        ui.label(RichText::new(gp).small().color(style::MUTED));
        ui.horizontal(|ui| {
            let s = v.sticks;
            let active = v.sticks_active;
            stick_widget(ui, s[3], (s[2] - 0.5) * 2.0, "thr / yaw", active);
            stick_widget(ui, s[1], s[0], "pitch / roll", active);
            let src = match input.source {
                Source::Keyboard => "keyboard",
                Source::Gamepad => "gamepad",
                Source::None => "none",
            };
            ui.vertical(|ui| {
                ui.label(format!("source: {src}"));
                ui.label(format!("x {:+.2}  y {:+.2}", s[0], s[1]));
                ui.label(format!("z {:.2}  r {:+.2}", s[2], s[3]));
                if input.kb.watchdog_trips > 0 {
                    ui.label(
                        RichText::new(format!("key watchdog: {}", input.kb.watchdog_trips))
                            .small()
                            .color(style::WARN),
                    )
                    .on_hover_text("a stick key was still down without key events (lost key-up?) - sticks were set to neutral");
                }
            });
        });
        ui.label(
            RichText::new("Keys: W/S fwd/back, A/D left/right, Q/E yaw, R/F (↑/↓) up/down, Shift = full stick. Fly in Position. Neutral on key release, focus loss, or no key event for 0.6 s (needs key auto-repeat).")
                .small()
                .color(style::MUTED),
        );
    });

    section(ui, "Pre-flight / health", "");
    for c in &sn.checks {
        ui.horizontal(|ui| {
            dot(ui, level_color(c.level));
            ui.label(RichText::new(c.name).strong());
            ui.label(RichText::new(&c.detail).color(if c.level >= Level::Warn {
                level_color(c.level)
            } else {
                Color32::from_rgb(200, 205, 212)
            }));
        });
    }

    section(ui, "Telemetry", "");
    let p = v.position_enu;
    let vel = v.velocity_enu;
    kv(
        ui,
        "tel",
        &[
            ("mode / status", format!("{} / {}", v.mode, v.system_status)),
            (
                "position (ENU)",
                p.map(|p| format!("{:.2}, {:.2}, {:.2} m", p[0], p[1], p[2]))
                    .unwrap_or("--".into()),
            ),
            (
                "height above home",
                fmt_opt(v.height().map(|x| x as f64), 2) + " m",
            ),
            (
                "velocity",
                vel.map(|w| {
                    format!(
                        "{:.2}, {:.2}, {:.2} m/s (|v| {:.2})",
                        w[0],
                        w[1],
                        w[2],
                        (w[0] * w[0] + w[1] * w[1]).sqrt()
                    )
                })
                .unwrap_or("--".into()),
            ),
            (
                "roll / pitch",
                format!("{:.1}° / {:.1}°", v.roll.to_degrees(), v.pitch.to_degrees()),
            ),
            ("heading", format!("{:.0}°", v.heading_deg)),
            (
                "alt rel / AMSL",
                format!(
                    "{} / {} m",
                    fmt_opt(v.alt_rel.map(|x| x as f64), 2),
                    fmt_opt(v.alt_amsl.map(|x| x as f64), 1)
                ),
            ),
            (
                "battery",
                format!(
                    "{} V, {} %",
                    fmt_opt(v.battery_v.map(|x| x as f64), 2),
                    fmt_opt(v.battery_pct.map(|x| x as f64), 0)
                ),
            ),
            (
                "GPS",
                format!(
                    "fix {:?}, {:?} sats",
                    v.gps_fix.unwrap_or(0),
                    v.satellites.unwrap_or(0)
                ),
            ),
            (
                "link",
                format!(
                    "{} · {} rx / {} tx · {} crc err",
                    v.link.endpoint, v.link.frames_rx, v.link.frames_tx, v.link.crc_errors
                ),
            ),
        ],
    );
}

// ============================================================================ autonomy (right)
pub fn autonomy(ui: &mut Ui, sn: &Snap, st: &mut UiState, act: &mut Vec<Action>) {
    section(ui, "Autonomy", "ROS 2 via Zenoh (never flight-critical)");
    if !sn.ros_configured {
        ui.label(
            RichText::new(
                "No ROS link configured for this profile (zenoh = []). Flying with MAVLink only.",
            )
            .color(style::MUTED),
        );
        return;
    }
    let link = if sn.ros_up {
        (
            format!("link up · RTT {} ms", fmt_opt(sn.ros_rtt, 0)),
            style::OK,
        )
    } else if let Some(e) = &sn.ros_err {
        (format!("no Zenoh session: {e}"), style::ERR)
    } else if sn.ros_open {
        (
            "Zenoh session open, no autonomy data (bridge / nodes down?)".to_string(),
            style::WARN,
        )
    } else {
        ("connecting ...".to_string(), style::WARN)
    };
    ui.horizontal_wrapped(|ui| {
        dot(ui, link.1);
        ui.label(RichText::new(link.0).color(link.1));
    });
    if let Some(w) = &sn.ros_compat {
        ui.label(RichText::new(w).color(style::WARN).small());
    }
    let enabled = sn.ros_up && !sn.replay;
    // ---------------------------------------------------- executive
    ui.label(RichText::new("Executive (bridge node)").strong());
    match &sn.exec {
        Some(e) => {
            let c = if dn_gcs_core::health::exec_commanding(&e.mode) {
                style::AUTO
            } else {
                style::OK
            };
            kv(
                ui,
                "exec",
                &[
                    (
                        "mode",
                        format!(
                            "{}{}",
                            e.mode,
                            e.mode_since
                                .map(|t| format!(" (since {})", style::ago(Some(t))))
                                .unwrap_or_default()
                        ),
                    ),
                    ("in control", e.in_control.clone().unwrap_or("--".into())),
                    (
                        "engaged / streaming",
                        format!("{} / {}", e.engaged, e.streaming),
                    ),
                    ("PX4 nav state", e.nav_state.clone()),
                    (
                        "estimate / setpoint age",
                        format!(
                            "{} / {} s",
                            fmt_opt(e.estimate_age, 2),
                            fmt_opt(e.setpoint_age, 2)
                        ),
                    ),
                ],
            );
            ui.colored_label(
                c,
                if c == style::AUTO {
                    "autonomy is commanding PX4"
                } else {
                    "autonomy not commanding"
                },
            );
        }
        None => {
            ui.label(RichText::new("no executive status").color(style::MUTED));
        }
    }
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Engage (offer offboard)").clicked() {
                act.push(Action::Ros(cmd::simple(cmd::ENGAGE)));
            }
            if ui.button("Disengage").clicked() {
                act.push(Action::Ros(cmd::simple(cmd::DISENGAGE)));
            }
            if ui.button(RichText::new("Autonomous take-off").color(style::WARN)).clicked() {
                st.confirm = Some(("Let the bridge request offboard, ARM and take off by itself?".into(), Action::Ros(cmd::simple(cmd::START))));
            }
        });
        ui.label(RichText::new("Hand over: Engage, then select Offboard in the pilot panel. Take back: select any other mode.").small().color(style::MUTED));
    });
    // ---------------------------------------------------- behaviour
    let au = sn.autonomy.as_ref();
    ui.add_space(4.0);
    ui.label(RichText::new("Behaviour").strong());
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal_wrapped(|ui| {
            let names: Vec<String> = au
                .filter(|a| !a.behaviours.is_empty())
                .map(|a| a.behaviours.clone())
                .unwrap_or(vec!["hold".into(), "goto".into(), "search".into()]);
            for n in names {
                let active = au.map(|a| a.behaviour == n).unwrap_or(false);
                let label = match n.as_str() {
                    "goto" => "Go to goal",
                    "search" => "Search (classical)",
                    "hold" => "Hold",
                    o => o,
                };
                if ui.selectable_label(active, label).clicked() {
                    act.push(Action::Ros(cmd::set_behaviour(&n)));
                }
            }
            if ui.button("Reset world model").clicked() {
                st.confirm = Some((
                    "Reset the autonomy's world model (occupancy + coverage)?".into(),
                    Action::Ros(cmd::simple(cmd::RESET_MAP)),
                ));
            }
        });
    });
    if let Some(a) = au {
        ui.label(format!(
            "active: {}{} · since {}",
            a.behaviour,
            a.candidate_kind
                .as_ref()
                .map(|k| format!(" ({k})"))
                .unwrap_or_default(),
            style::ago(a.behaviour_since)
        ));
    }
    // ---------------------------------------------------- avoidance
    ui.add_space(4.0);
    ui.label(RichText::new("Local avoidance layer").strong());
    if let Some(a) = au {
        ui.horizontal_wrapped(|ui| {
            ui.label("active:");
            ui.label(RichText::new(&a.avoidance).strong().color(style::AUTO));
            ui.label(
                RichText::new(format!("since {}", style::ago(a.avoidance_since)))
                    .color(style::MUTED),
            );
        });
        if let Some(p) = &a.avoidance_path {
            ui.label(RichText::new(p).small().color(style::MUTED));
        }
        if let Some(l) = &a.loading {
            ui.label(RichText::new(format!("loading {l} ...")).color(style::WARN));
        }
        if let Some(e) = &a.avoidance_error {
            ui.label(RichText::new(e).color(style::ERR));
        }
        egui::ScrollArea::vertical()
            .id_salt("modules")
            .max_height(190.0)
            .show(ui, |ui| {
                for m in &a.modules {
                    let label = if m.kind == "policy" && m.run.is_some() {
                        format!("[{}] {}", m.run_state.clone().unwrap_or_default(), m.label)
                    } else {
                        m.label.clone()
                    };
                    let is_active = m.id == a.avoidance;
                    let sel = st.selected_module.as_deref() == Some(m.id.as_str());
                    let mut t = RichText::new(label);
                    if is_active {
                        t = t.strong().color(style::AUTO);
                    }
                    if ui.selectable_label(sel, t).on_hover_text(&m.id).clicked() {
                        st.selected_module = Some(m.id.clone());
                    }
                }
            });
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        st.selected_module.is_some(),
                        egui::Button::new(
                            RichText::new("Activate selected layer").color(style::WARN),
                        ),
                    )
                    .clicked()
                {
                    if let Some(id) = &st.selected_module {
                        act.push(Action::Ros(cmd::set_avoidance(id)));
                    }
                }
                if ui.button("Rescan runs").clicked() {
                    act.push(Action::Ros(cmd::simple(cmd::REFRESH_MODULES)));
                }
            });
        });
        // ---------------------------------------------------- numbers
        ui.add_space(4.0);
        kv(
            ui,
            "austat",
            &[
                ("v_cmd", fmt_vec(&a.v_cmd, 2)),
                ("policy action", fmt_vec(&a.action, 2)),
                (
                    "known / seen area",
                    format!(
                        "{} / {} m²",
                        fmt_opt(a.known_area_m2, 0),
                        fmt_opt(a.seen_area_m2, 0)
                    ),
                ),
                (
                    "candidates / plan",
                    format!(
                        "{} / {} ms",
                        a.n_candidates.unwrap_or(0),
                        fmt_opt(a.plan_ms, 0)
                    ),
                ),
                (
                    "step / depth msgs",
                    format!("{} ms / {}", fmt_opt(a.step_ms, 1), a.n_depth.unwrap_or(0)),
                ),
                (
                    "shield interventions",
                    match (a.shield.interventions, a.shield.steps) {
                        (Some(i), Some(s)) => format!("{i} / {s} steps"),
                        (Some(i), None) => i.to_string(),
                        _ => "n/a for this layer".into(),
                    },
                ),
                ("odom age", format!("{} s", fmt_opt(a.odom_age, 2))),
            ],
        );
        if let Some(e) = &a.last_error {
            ui.label(
                RichText::new(format!("last error: {e}"))
                    .color(style::ERR)
                    .small(),
            );
        }
    } else {
        ui.label(RichText::new("no autonomy status").color(style::MUTED));
    }
    // ---------------------------------------------------- node health
    ui.add_space(4.0);
    ui.label(RichText::new("Node health (topic age / rate)").strong());
    let topics = [
        (
            "autonomy status",
            dn_gcs_core::ros::interface::topics::AUTONOMY_STATUS,
            1.0,
        ),
        (
            "executive status",
            dn_gcs_core::ros::interface::topics::EXECUTIVE_STATUS,
            1.0,
        ),
        (
            "occupancy map",
            dn_gcs_core::ros::interface::topics::MAP,
            3.0,
        ),
        (
            "coverage",
            dn_gcs_core::ros::interface::topics::COVERAGE,
            5.0,
        ),
        ("objects", dn_gcs_core::ros::interface::topics::OBJECTS, 3.0),
    ];
    egui::Grid::new("health").num_columns(3).show(ui, |ui| {
        for (name, t, max_age) in topics {
            let s = sn.ros_topics.get(t);
            let age = s.map(|s| sn.ros_now - s.last_t);
            let c = match age {
                Some(a) if a < max_age => style::OK,
                Some(a) if a < 3.0 * max_age => style::WARN,
                _ => style::ERR,
            };
            ui.horizontal(|ui| {
                dot(ui, c);
                ui.label(name);
            });
            ui.label(age.map(|a| format!("{a:.1} s")).unwrap_or("never".into()));
            ui.label(
                s.map(|s| format!("{:.1} Hz", s.rate_hz))
                    .unwrap_or_default(),
            );
            ui.end_row();
        }
        if let Some(a) = &sn.autonomy {
            let depth_ok = a.odom_age.map(|x| x < 0.5).unwrap_or(false);
            ui.horizontal(|ui| {
                dot(ui, if depth_ok { style::OK } else { style::ERR });
                ui.label("PX4 odometry → autonomy");
            });
            ui.label(format!("{} s", fmt_opt(a.odom_age, 2)));
            ui.label("");
            ui.end_row();
        }
    });
    if let Some(sim) = &sn.sim {
        if let Some(procs) = sim
            .state
            .as_ref()
            .and_then(|s| s["launcher"]["procs"].as_object())
        {
            ui.label(RichText::new("Sim processes").small().color(style::MUTED));
            ui.horizontal_wrapped(|ui| {
                for (n, p) in procs {
                    let run = p["running"].as_bool().unwrap_or(false);
                    dot(ui, if run { style::OK } else { style::ERR });
                    ui.label(n);
                }
            });
        }
    }
    // ---------------------------------------------------- events
    ui.add_space(4.0);
    ui.label(RichText::new("Autonomy events").strong());
    egui::ScrollArea::vertical()
        .id_salt("auev")
        .max_height(200.0)
        .show(ui, |ui| {
            if let Some(a) = &sn.autonomy {
                for e in a.events.iter().rev() {
                    ui.label(RichText::new(format!("{} {}", style::clock(e.t), e.text)).small());
                }
            }
            if let Some(e) = &sn.exec {
                for ev in e.events.iter().rev() {
                    ui.label(
                        RichText::new(format!("[exec] {}", ev.text))
                            .small()
                            .color(style::MUTED),
                    );
                }
            }
            for l in &sn.ros_log {
                ui.label(
                    RichText::new(format!("{} {}", style::clock(l.t), l.text))
                        .small()
                        .color(level_color(l.level).gamma_multiply(0.9)),
                );
            }
        });
}

/// One tab button with an icon ahead of the label; returns true when it was just clicked (selected).
fn tab_button(ui: &mut Ui, st: &mut UiState, tab: Tab, icon: style::Icon, label: &str) -> bool {
    let active = st.tab == tab;
    let color = if active { style::PILOT } else { style::MUTED };
    let clicked = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            style::icon(ui, icon, color);
            ui.selectable_label(active, label).clicked()
        })
        .inner;
    if clicked {
        st.tab = tab;
    }
    clicked
}

// ============================================================================ bottom tabs
pub fn tabs(
    ui: &mut Ui,
    sn: &Snap,
    st: &mut UiState,
    s: &Session,
    cfg_src: &str,
    act: &mut Vec<Action>,
) {
    let sim_ok = sn.sim.as_ref().map(|x| x.available).unwrap_or(false);
    ui.horizontal(|ui| {
        tab_button(ui, st, Tab::Messages, style::Icon::Chat, "PX4 messages");
        tab_button(ui, st, Tab::Inspector, style::Icon::Search, "MAVLink inspector");
        tab_button(ui, st, Tab::Params, style::Icon::List, "Parameters");
        if sim_ok {
            if tab_button(ui, st, Tab::Training, style::Icon::Brain, "Training progress") {
                act.push(Action::Sim(SimAction::FetchRuns));
            }
            tab_button(ui, st, Tab::Scene, style::Icon::Pin, "Scene & sim");
        }
        tab_button(
            ui,
            st,
            Tab::Recording,
            style::Icon::Rec,
            if sn.replay { "Replay" } else { "Recording" },
        );
        tab_button(ui, st, Tab::Help, style::Icon::Help, "Help");
    });
    if !sim_ok && matches!(st.tab, Tab::Training | Tab::Scene) {
        st.tab = Tab::Messages;
    }
    ui.separator();
    match st.tab {
        Tab::Messages => messages(ui, sn),
        Tab::Inspector => inspector(ui, sn, st),
        Tab::Params => params(ui, sn, st, act),
        Tab::Training => training(ui, sn, st, act),
        Tab::Scene => scene(ui, sn, st, act),
        Tab::Recording => recording(ui, sn, s, cfg_src),
        Tab::Help => help(ui),
    }
}

fn messages(ui: &mut Ui, sn: &Snap) {
    let w = ui.available_width() / 2.0 - 8.0;
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.set_width(w);
            ui.label(RichText::new("PX4 status texts").strong());
            egui::ScrollArea::vertical().id_salt("st").show(ui, |ui| {
                for t in sn.v.status_text.iter().rev() {
                    ui.label(
                        RichText::new(format!(
                            "{} [{}] {}",
                            style::clock(t.t),
                            t.severity_name,
                            t.text
                        ))
                        .color(style::severity_color(t.severity))
                        .monospace(),
                    );
                }
            });
        });
        ui.separator();
        ui.vertical(|ui| {
            ui.label(RichText::new("GCS events / command acks").strong());
            egui::ScrollArea::vertical().id_salt("ev").show(ui, |ui| {
                for l in sn.v.events.lines.iter().rev() {
                    let c = match l.level {
                        Level::Info => Color32::from_rgb(200, 205, 212),
                        x => level_color(x),
                    };
                    ui.label(
                        RichText::new(format!("{} {}", style::clock(l.t), l.text))
                            .color(c)
                            .monospace(),
                    );
                }
            });
        });
    });
}

fn inspector(ui: &mut Ui, sn: &Snap, st: &mut UiState) {
    ui.horizontal(|ui| {
        ui.label("filter");
        ui.text_edit_singleline(&mut st.insp_filter);
        ui.label(
            RichText::new(format!(
                "{} message types, {:.0} msg/s",
                sn.v.inspector.len(),
                sn.v.link.rate_hz
            ))
            .color(style::MUTED),
        );
    });
    let f = st.insp_filter.to_uppercase();
    let now = dn_gcs_core::util::unix_now();
    egui::ScrollArea::vertical().id_salt("insp").show(ui, |ui| {
        egui::Grid::new("inspg")
            .striped(true)
            .num_columns(4)
            .show(ui, |ui| {
                for (k, e) in &sn.v.inspector {
                    if !f.is_empty() && !k.contains(&f) {
                        continue;
                    }
                    ui.label(RichText::new(k).strong().monospace());
                    ui.label(format!("{}:{}", e.sysid, e.compid));
                    ui.label(format!("#{} · {:.1} s", e.count, now - e.t));
                    ui.label(RichText::new(&e.text).monospace().small());
                    ui.end_row();
                }
            });
    });
}

fn params(ui: &mut Ui, sn: &Snap, st: &mut UiState, act: &mut Vec<Action>) {
    let v = &sn.v;
    ui.horizontal(|ui| {
        if ui.button("Download all parameters").clicked() {
            act.push(Action::Mav(LinkCmd::RequestAllParams));
        }
        ui.label(format!(
            "{} / {} received",
            v.params.len(),
            v.param_count.map(|c| c.to_string()).unwrap_or("?".into())
        ));
        ui.label("filter");
        ui.text_edit_singleline(&mut st.param_filter);
        if ui.button("Write indoor profile").clicked() {
            act.push(Action::Mav(LinkCmd::ApplyParams(
                px4::INDOOR_PROFILE
                    .iter()
                    .map(|(k, v)| (k.to_string(), *v))
                    .collect(),
            )));
        }
    });
    ui.label(
        RichText::new(format!(
            "Indoor profile: {}",
            px4::INDOOR_PROFILE
                .iter()
                .map(|(k, x)| format!(
                    "{k}={x} ({})",
                    v.param(k).map(|p| format!("{p:.2}")).unwrap_or("?".into())
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ))
        .small()
        .color(style::MUTED),
    );
    let f = st.param_filter.to_uppercase();
    egui::ScrollArea::vertical()
        .id_salt("params")
        .show(ui, |ui| {
            egui::Grid::new("pg")
                .striped(true)
                .num_columns(4)
                .show(ui, |ui| {
                    for (name, p) in &v.params {
                        if !f.is_empty() && !name.contains(&f) {
                            continue;
                        }
                        ui.label(RichText::new(name).monospace());
                        ui.label(p.value.to_string());
                        let e = st.param_edit.entry(name.clone()).or_default();
                        ui.add(
                            egui::TextEdit::singleline(e)
                                .desired_width(80.0)
                                .hint_text("new value"),
                        );
                        if ui
                            .add_enabled(!sn.replay && !e.is_empty(), egui::Button::new("write"))
                            .clicked()
                        {
                            if let Ok(x) = e.trim().parse::<f64>() {
                                act.push(Action::Mav(LinkCmd::SetParam(name.clone(), x)));
                                e.clear();
                            }
                        }
                        ui.end_row();
                    }
                });
        });
}

fn json_box(ui: &mut Ui, title: &str, v: &Value) {
    ui.collapsing(title, |ui| {
        let mut s = serde_json::to_string_pretty(v).unwrap_or_default();
        if s.len() > 20000 {
            s.truncate(20000);
            s += "\n...";
        }
        egui::ScrollArea::vertical()
            .max_height(220.0)
            .id_salt(title)
            .show(ui, |ui| {
                ui.label(RichText::new(s).monospace().small());
            });
    });
}

/// Icon + accent colour for a run's task: avoidance (local-nav family) vs search (search-v2), else neutral.
fn task_glyph(task: &str) -> (style::Icon, Color32) {
    if task.contains("search") {
        (style::Icon::Search, style::AUTO)
    } else if task.contains("local_nav") || task.contains("phase3") || task.contains("hwv") {
        (style::Icon::Drone, style::PILOT)
    } else {
        (style::Icon::List, style::MUTED)
    }
}

fn state_icon(state: &str) -> (style::Icon, Color32) {
    match state {
        "running" => (style::Icon::Play, style::OK),
        "finished" => (style::Icon::Check, style::OK),
        "stopped" | "paused" => (style::Icon::Square, style::WARN),
        "failed" | "error" => (style::Icon::Cross, style::ERR),
        _ => (style::Icon::Square, style::INFO),
    }
}

fn training(ui: &mut Ui, sn: &Snap, st: &mut UiState, act: &mut Vec<Action>) {
    let Some(sim) = &sn.sim else { return };
    ui.horizontal(|ui| {
        if ui.button("Refresh runs").clicked() {
            act.push(Action::Sim(SimAction::FetchRuns));
        }
        ui.separator();
        ui.label(RichText::new("show:").small().color(style::MUTED));
        for (label, icon, needle) in [
            ("All", style::Icon::List, ""),
            ("Avoidance", style::Icon::Drone, "local_nav"),
            ("Search", style::Icon::Search, "search"),
        ] {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let active = st.run_task_filter == needle;
                style::icon(ui, icon, if active { style::PILOT } else { style::MUTED });
                if ui.selectable_label(active, label).clicked() {
                    st.run_task_filter = needle.to_string();
                }
            });
        }
        ui.label(RichText::new("$DN_RUNS_DIR via the sim control API (read-only). Click a run for curves, checkpoints and reports.").color(style::MUTED));
    });
    let w = ui.available_width();
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.set_width(w * 0.42);
            egui::ScrollArea::vertical().id_salt("runs").show(ui, |ui| {
                egui::Grid::new("runsg")
                    .striped(true)
                    .num_columns(7)
                    .show(ui, |ui| {
                        for h in ["", "run", "state", "iter", "stage", "best", "ckpt/exp"] {
                            ui.label(RichText::new(h).strong());
                        }
                        ui.end_row();
                        if let Some(Value::Array(runs)) = &sim.runs {
                            let shown = runs.iter().filter(|r| {
                                let r = *r;
                                st.run_task_filter.is_empty()
                                    || r["task"]
                                        .as_str()
                                        .unwrap_or("")
                                        .contains(st.run_task_filter.as_str())
                            });
                            for r in shown {
                                let task = r["task"].as_str().unwrap_or("").to_string();
                                let id = r["id"].as_str().unwrap_or("").to_string();
                                let key = format!("{task}/{id}");
                                let (kicon, kcolor) = task_glyph(&task);
                                style::icon(ui, kicon, kcolor);
                                if ui
                                    .selectable_label(
                                        st.run_key == key,
                                        format!("{} ({task})", r["name"].as_str().unwrap_or(&id)),
                                    )
                                    .on_hover_text(&id)
                                    .clicked()
                                {
                                    st.run_key = key;
                                    st.run_metrics.clear();
                                    act.push(Action::Sim(SimAction::FetchRun(task, id)));
                                }
                                let state = r["state"].as_str().unwrap_or("");
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    let (sicon, scolor) = state_icon(state);
                                    style::icon(ui, sicon, scolor);
                                    ui.colored_label(scolor, state);
                                });
                                ui.label(r["iteration"].to_string());
                                ui.label(r["stage"].as_str().unwrap_or(""));
                                let b = &r["best"];
                                ui.label(match (b["metric"].as_str(), b["value"].as_f64()) {
                                    (Some(m), Some(v)) => format!("{m}={v:.3}"),
                                    _ => String::new(),
                                });
                                ui.label(format!(
                                    "{}/{}",
                                    r["n_checkpoints"],
                                    r["exports"].as_array().map(|a| a.len()).unwrap_or(0)
                                ));
                                ui.end_row();
                            }
                        } else {
                            ui.label(RichText::new("no runs loaded").color(style::MUTED));
                            ui.end_row();
                        }
                    });
                if let Some(Value::Array(reps)) = &sim.reports {
                    ui.label(RichText::new("Other reports (tier2 / baselines / eval)").strong());
                    for r in reps.iter().take(20) {
                        json_box(ui, r["file"].as_str().unwrap_or("report"), &r["content"]);
                    }
                }
            });
        });
        ui.separator();
        ui.vertical(|ui| {
            let Some(d) = &sim.run_detail else {
                ui.label(RichText::new("select a run").color(style::MUTED));
                return;
            };
            if format!(
                "{}/{}",
                d["task"].as_str().unwrap_or(""),
                d["id"].as_str().unwrap_or("")
            ) != st.run_key
            {
                ui.label("loading ...");
                return;
            }
            ui.label(
                RichText::new(format!(
                    "{} · {} rows · state {}",
                    d["name"].as_str().unwrap_or(""),
                    d["n_rows"],
                    d["status"]["state"].as_str().unwrap_or("?")
                ))
                .strong(),
            );
            let keys: Vec<String> = d["metric_keys"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            if st.run_metrics.is_empty() {
                for k in keys
                    .iter()
                    .filter(|k| {
                        ["success", "collision", "reward", "return"]
                            .iter()
                            .any(|p| k.contains(p))
                    })
                    .take(3)
                {
                    st.run_metrics.insert(k.clone());
                }
            }
            egui::ScrollArea::horizontal().id_salt("mk").show(ui, |ui| {
                ui.horizontal(|ui| {
                    for k in &keys {
                        let mut on = st.run_metrics.contains(k);
                        if ui.checkbox(&mut on, RichText::new(k).small()).changed() {
                            if on {
                                st.run_metrics.insert(k.clone());
                            } else {
                                st.run_metrics.remove(k);
                            }
                        }
                    }
                });
            });
            let plot = egui_plot::Plot::new("curves")
                .height(150.0)
                .legend(egui_plot::Legend::default());
            plot.show(ui, |pu| {
                for k in &st.run_metrics {
                    if let Some(Value::Array(series)) = d["series"].get(k) {
                        let pts: Vec<[f64; 2]> = series
                            .iter()
                            .filter_map(|p| Some([p[0].as_f64()?, p[1].as_f64()?]))
                            .collect();
                        pu.line(egui_plot::Line::new(
                            k.clone(),
                            egui_plot::PlotPoints::from(pts),
                        ));
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                let id = d["id"].as_str().unwrap_or("");
                if let Some(Value::Array(ex)) = d.get("exports") {
                    for p in ex {
                        let p = p.as_str().unwrap_or("");
                        if ui
                            .button(format!("use {}", p.rsplit('/').next().unwrap_or(p)))
                            .on_hover_text("activate as avoidance layer")
                            .clicked()
                        {
                            act.push(Action::Ros(cmd::set_avoidance(&format!("policy:{p}"))));
                        }
                    }
                }
                if ui.button("use best of this run").clicked() {
                    act.push(Action::Ros(cmd::set_avoidance(&format!(
                        "policy:{id}:best"
                    ))));
                }
                if ui.button("follow latest of this run").clicked() {
                    act.push(Action::Ros(cmd::set_avoidance(&format!(
                        "policy:{id}:latest"
                    ))));
                }
            });
            json_box(ui, "stages", &d["stages"]);
            json_box(ui, "checkpoints", &d["checkpoints"]);
            if let Some(Value::Array(reps)) = d.get("reports") {
                for r in reps {
                    json_box(
                        ui,
                        &format!("report {}", r["file"].as_str().unwrap_or("")),
                        &r["content"],
                    );
                }
            }
            json_box(
                ui,
                "status / meta",
                &serde_json::json!({"status": d["status"], "meta": d["meta"]}),
            );
        });
    });
}

fn scene(ui: &mut Ui, sn: &Snap, st: &mut UiState, act: &mut Vec<Action>) {
    let Some(sim) = &sn.sim else { return };
    ui.horizontal(|ui| {
        ui.label("seed");
        ui.add(
            egui::TextEdit::singleline(&mut st.scene_seed)
                .desired_width(70.0)
                .hint_text("random"),
        );
        egui::ComboBox::from_label("split")
            .selected_text(if st.scene_split.is_empty() {
                "any / natural"
            } else {
                st.scene_split.as_str()
            })
            .show_ui(ui, |ui| {
                for s in ["", "train", "val", "test"] {
                    ui.selectable_value(
                        &mut st.scene_split,
                        s.to_string(),
                        if s.is_empty() { "any / natural" } else { s },
                    );
                }
            });
        let split = (!st.scene_split.is_empty()).then(|| st.scene_split.clone());
        if ui
            .button(RichText::new("Restart sim with this scene").color(style::WARN))
            .clicked()
        {
            let seed = st.scene_seed.trim().parse::<i64>().ok();
            st.confirm = Some((
                format!(
                    "Restart Isaac Sim + PX4 with scene {}? The drone is reset.",
                    seed.map(|s| s.to_string()).unwrap_or("(random)".into())
                ),
                Action::Sim(SimAction::Scene(seed, split.clone())),
            ));
        }
        if ui.button("Random scene").clicked() {
            st.confirm = Some((
                "Restart the simulator with a random scene?".into(),
                Action::Sim(SimAction::Scene(None, split)),
            ));
        }
    });
    ui.horizontal(|ui| {
        ui.label("viewport camera:");
        for m in ["follow", "top", "free"] {
            if ui.button(m).clicked() {
                act.push(Action::Sim(SimAction::Camera(m.into())));
            }
        }
    });
    if let Some(s) = &sim.state {
        let ses = &s["session"];
        ui.label(format!(
            "current: seed {} split {} · {} · PX4 local origin (scene frame) {} · launcher {}",
            ses["seed"],
            ses["split"].as_str().unwrap_or("?"),
            if ses["ready"].as_bool().unwrap_or(false) {
                "ready"
            } else {
                "starting"
            },
            ses["spawn"],
            s["launcher"]["state"].as_str().unwrap_or("?")
        ));
        if let Some(procs) = s["launcher"]["procs"].as_object() {
            egui::Grid::new("procs")
                .striped(true)
                .num_columns(4)
                .show(ui, |ui| {
                    for (n, p) in procs {
                        let run = p["running"].as_bool().unwrap_or(false);
                        ui.horizontal(|ui| {
                            dot(ui, if run { style::OK } else { style::ERR });
                            ui.label(RichText::new(n).strong());
                        });
                        ui.label(if run {
                            "running".to_string()
                        } else {
                            format!("exited {}", p["returncode"])
                        });
                        ui.label(format!(
                            "pid {} · {:.0} s",
                            p["pid"],
                            p["uptime"].as_f64().unwrap_or(0.0)
                        ));
                        ui.horizontal(|ui| {
                            if ["bridge", "autonomy", "depth", "zenoh"].contains(&n.as_str())
                                && ui.button("restart").clicked()
                            {
                                act.push(Action::Sim(SimAction::Restart(n.clone())));
                            }
                            if ui.button("log").clicked() {
                                st.log_name = n.clone();
                                act.push(Action::Sim(SimAction::FetchLog(n.clone())));
                            }
                        });
                        ui.end_row();
                    }
                });
        }
    }
    ui.horizontal(|ui| {
        if ui
            .button(RichText::new("Stop demo (all processes)").color(style::ERR))
            .clicked()
        {
            st.confirm = Some((
                "Stop the whole demo (sim, PX4, nodes, supervisor)?".into(),
                Action::Sim(SimAction::Shutdown),
            ));
        }
        if sim.busy {
            ui.spinner();
        }
    });
    for l in sim.log.lines.iter().rev().take(4) {
        ui.label(
            RichText::new(format!("{} {}", style::clock(l.t), l.text))
                .small()
                .color(level_color(l.level)),
        );
    }
    if let Some((n, text)) = &sim.log_text {
        ui.label(RichText::new(format!("log: {n}")).strong());
        egui::ScrollArea::vertical()
            .id_salt("log")
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.label(RichText::new(text).monospace().small());
            });
    }
}

fn recording(ui: &mut Ui, sn: &Snap, s: &Session, cfg_src: &str) {
    ui.label(format!(
        "config: {cfg_src} · profile {} · MAVLink {} · Zenoh {:?} · sim control {}",
        s.profile_name,
        s.profile.mavlink,
        s.profile.zenoh,
        if s.profile.simctl.is_empty() {
            "off"
        } else {
            &s.profile.simctl
        }
    ));
    if let Some(p) = &s.player {
        let pos = p.pos_ms.load(std::sync::atomic::Ordering::SeqCst) as f64 / 1000.0;
        ui.label(RichText::new(format!("REPLAY {pos:.1} / {:.1} s", p.duration)).strong());
        ui.horizontal(|ui| {
            let mut paused = p.paused.load(std::sync::atomic::Ordering::SeqCst);
            if ui.checkbox(&mut paused, "pause").changed() {
                p.paused.store(paused, std::sync::atomic::Ordering::SeqCst);
            }
            let mut sp = *p.speed.lock().unwrap();
            if ui
                .add(
                    egui::Slider::new(&mut sp, 0.25..=8.0)
                        .logarithmic(true)
                        .text("speed"),
                )
                .changed()
            {
                *p.speed.lock().unwrap() = sp;
            }
        });
        ui.label(RichText::new("Commands are disabled in replay.").color(style::MUTED));
    } else if let Some(r) = &s.recorder {
        let size = |f: &str| {
            std::fs::metadata(r.dir.join(f))
                .map(|m| m.len())
                .unwrap_or(0)
        };
        ui.label(format!("recording to {}", r.dir.display()));
        ui.label(format!(
            "mavlink.tlog {:.1} MB · ros.jsonl {:.1} MB",
            size("mavlink.tlog") as f64 / 1e6,
            size("ros.jsonl") as f64 / 1e6
        ));
        ui.label(
            RichText::new(format!(
                "Replay: dn-gcs --replay {}    (tlog also opens in QGroundControl / pymavlink)",
                r.dir.display()
            ))
            .monospace()
            .small(),
        );
    } else {
        ui.label("recording off (gcs.record = false or --no-record)");
    }
    let _ = sn;
}

fn help(ui: &mut Ui) {
    egui::ScrollArea::vertical().id_salt("help").show(ui, |ui| {
        ui.label(RichText::new("Fly like a real drone.").strong());
        ui.label("Arm + take off (PX4 Takeoff mode), then fly with keyboard or gamepad in Position mode. Land / Return / Hold are PX4 modes - exactly what QGroundControl sends. The MAVLink link alone is enough to fly; the ROS link only adds autonomy information.");
        ui.label(RichText::new("Hand control to the autonomy.").strong());
        ui.label("Engage in the autonomy panel (the bridge streams hold setpoints), then select Offboard: the autonomy flies its behaviour (hold / go-to / search) with the selected avoidance layer. Take back at any time by selecting another mode (e.g. Position). The IN CONTROL badge shows who flies.");
        ui.label(RichText::new("Map.").strong());
        ui.label("Drag = pan, wheel = zoom, click = autonomy go-to (it flies only in Offboard). Layers: floor plan (sim scene / floor-plan file), occupancy, coverage (blue = seen by the camera), bear hypotheses (what the autonomy believes), trajectory, path/goal, search candidates, simulator true pose; \"bears: SIM GROUND TRUTH\" (on by default) shows the true bear positions from the sim scene, which the drone does not know - a bear turns green with a check mark once it has been ahead of the vehicle's true heading, inside the front camera's cone (69 deg, 5 m, matching the detector), not merely close to the drone; the \"bears N/M found\" pill in the top bar tracks the same count for the current sim session.");
        ui.label(RichText::new("Same GCS for the real drone:").strong());
        ui.label("dn-gcs --profile real (telemetry endpoint and Zenoh address in ~/.config/dn-gcs/gcs.toml). Sim panels appear only when the sim control API answers.");
    });
}
