//! Derived status for the UI: pre-flight / health checks and the "who is in control" indicator.
//! Pure functions of the decoded state (unit-tested).

use serde::Serialize;

use crate::mav::state::*;
use crate::px4::{self, ModeKind};
use crate::ros::interface::{AutonomyStatus, ExecutiveStatus};
use crate::util::Level;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Check {
    pub name: &'static str,
    pub level: Level,
    pub detail: String,
}

fn chk(name: &'static str, level: Level, detail: impl Into<String>) -> Check {
    Check {
        name,
        level,
        detail: detail.into(),
    }
}

/// Status texts that explain why arming / take-off is refused.
pub fn is_arming_failure(text: &str) -> bool {
    let t = text.to_ascii_lowercase();
    t.contains("preflight fail")
        || t.contains("arming denied")
        || t.contains("arming denied")
        || t.contains("not ready to arm")
        || t.contains("takeoff denied")
        || t.contains("arming not allowed")
        || (t.contains("denied") && t.contains("arm"))
}

/// Pre-flight / health checks. `now_wall`: unix seconds (status texts carry wall time),
/// `now`: link monotonic seconds (position freshness).
pub fn preflight(v: &VehicleState, now: f64, now_wall: f64) -> Vec<Check> {
    let mut out = Vec::new();
    if !v.connected {
        out.push(chk(
            "MAVLink link",
            Level::Error,
            format!("no heartbeat ({})", v.link.endpoint),
        ));
        return out;
    }
    let mut d = format!("{:.0} msg/s", v.link.rate_hz);
    if let Some(r) = v.link.rtt_ms {
        d += &format!(", RTT {r:.0} ms");
    }
    if v.link.loss_pct > 0.5 {
        d += &format!(", loss {:.1} %", v.link.loss_pct);
    }
    let lvl = if v.link.loss_pct > 10.0 || v.link.heartbeat_age.unwrap_or(0.0) > 1.5 {
        Level::Warn
    } else {
        Level::Ok
    };
    out.push(chk("MAVLink link", lvl, d));

    // PX4's own verdict
    if v.sys_status_t > 0.0 {
        let ok = v.sensors_health & MAV_SYS_STATUS_PREARM_CHECK != 0;
        out.push(if v.armed {
            chk("Pre-arm checks", Level::Ok, "armed")
        } else if ok {
            chk("Pre-arm checks", Level::Ok, "PX4 ready to arm")
        } else {
            chk(
                "Pre-arm checks",
                Level::Warn,
                "PX4 not ready to arm (see arming messages)",
            )
        });
        let bad: Vec<&str> = SENSOR_BITS
            .iter()
            .filter(|(b, _)| {
                v.sensors_present & b != 0
                    && v.sensors_enabled & b != 0
                    && v.sensors_health & b == 0
            })
            .map(|(_, n)| *n)
            .collect();
        out.push(if bad.is_empty() {
            chk("Sensors", Level::Ok, "all enabled sensors healthy")
        } else {
            chk(
                "Sensors",
                Level::Error,
                format!("unhealthy: {}", bad.join(", ")),
            )
        });
    } else {
        out.push(chk("Pre-arm checks", Level::Info, "no SYS_STATUS yet"));
    }

    // estimator / position source
    let pos_fresh = v.position_enu.is_some() && now - v.position_t < 1.0;
    match &v.estimator {
        Some(e) => {
            let need = EKF_ATTITUDE | EKF_VELOCITY_HORIZ | EKF_POS_HORIZ_REL | EKF_POS_VERT_ABS;
            let missing: Vec<&str> = [
                (EKF_ATTITUDE, "attitude"),
                (EKF_VELOCITY_HORIZ, "horiz. velocity"),
                (EKF_POS_HORIZ_REL, "rel. position"),
                (EKF_POS_VERT_ABS, "altitude"),
            ]
            .iter()
            .filter(|(b, _)| e.flags & b == 0)
            .map(|(_, n)| *n)
            .collect();
            let mut detail = if e.flags & need == need {
                format!(
                    "ok (pos/vel/alt test ratios {:.2}/{:.2}/{:.2})",
                    e.pos_horiz_ratio, e.vel_ratio, e.pos_vert_ratio
                )
            } else {
                format!("no {}", missing.join(", "))
            };
            let mut lvl = if e.flags & need == need {
                Level::Ok
            } else {
                Level::Error
            };
            if e.flags & (EKF_GPS_GLITCH | EKF_ACCEL_ERROR) != 0 {
                lvl = Level::Error;
                detail += " - GPS glitch / accel error";
            }
            if e.flags & EKF_CONST_POS_MODE != 0 {
                lvl = lvl.max(Level::Warn);
                detail += " - constant position mode (no aiding)";
            }
            out.push(chk("EKF", lvl, detail));
        }
        None => out.push(chk(
            "EKF",
            if pos_fresh { Level::Ok } else { Level::Warn },
            if pos_fresh {
                "no ESTIMATOR_STATUS; local position valid"
            } else {
                "no estimator status / local position yet"
            },
        )),
    }
    out.push(if pos_fresh {
        let p = v.position_enu.unwrap();
        chk(
            "Local position",
            Level::Ok,
            format!("{:.2}, {:.2}, {:.2} m (ENU)", p[0], p[1], p[2]),
        )
    } else {
        chk(
            "Local position",
            Level::Error,
            "no valid local position (Position mode / take-off impossible)",
        )
    });

    // GPS (information only: indoors the real drone will not have one)
    out.push(match (v.gps_fix, v.satellites) {
        (Some(f), Some(n)) if f >= 3 => chk("GPS", Level::Ok, format!("fix {f}, {n} sats")),
        (Some(f), n) => chk(
            "GPS",
            Level::Info,
            format!("fix {f}, {} sats (not required indoors)", n.unwrap_or(0)),
        ),
        _ => chk("GPS", Level::Info, "no GPS data (not required indoors)"),
    });

    // battery
    out.push(match (v.battery_pct, v.battery_v) {
        (Some(p), vv) => {
            let lvl = if p < 20.0 {
                Level::Error
            } else if p < 35.0 {
                Level::Warn
            } else {
                Level::Ok
            };
            chk(
                "Battery",
                lvl,
                format!(
                    "{p:.0} %{}",
                    vv.map(|x| format!(", {x:.1} V")).unwrap_or_default()
                ),
            )
        }
        (None, Some(vv)) => chk("Battery", Level::Info, format!("{vv:.1} V")),
        _ => chk("Battery", Level::Info, "no battery data"),
    });

    // arming failures reported by PX4 in the last minute
    let mut fails: Vec<String> = Vec::new();
    for t in v.status_text.iter().rev() {
        if now_wall - t.t > 60.0 {
            break;
        }
        if t.severity <= 4 && is_arming_failure(&t.text) && !fails.contains(&t.text) {
            fails.push(t.text.clone());
        }
    }
    if !fails.is_empty() {
        out.push(chk("Arming messages", Level::Error, fails.join(" | ")));
    }

    out.push(chk(
        "State",
        Level::Info,
        format!(
            "{} · {} · {}",
            if v.armed { "ARMED" } else { "disarmed" },
            v.mode,
            if v.landed_state.is_empty() {
                "landed state ?"
            } else {
                &v.landed_state
            }
        ),
    ));
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Who {
    NoLink,
    Disarmed,
    Pilot,
    Px4Auto,
    Autonomy,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Authority {
    pub who: Who,
    pub label: String,
    pub detail: String,
    pub level: Level,
}

/// Executive modes in which the autonomy actively commands PX4 (dn_ros.executive.Mode).
pub fn exec_commanding(mode: &str) -> bool {
    matches!(
        mode,
        "mission" | "takeoff" | "hover_failsafe" | "landing" | "prestream" | "arming"
    )
}

/// Who is in control right now. MAVLink (PX4's own mode) is authoritative; the ROS executive status
/// only adds detail, so this stays correct with the ROS link down.
pub fn authority(
    v: &VehicleState,
    exec: Option<&ExecutiveStatus>,
    autonomy: Option<&AutonomyStatus>,
) -> Authority {
    if !v.connected {
        return Authority {
            who: Who::NoLink,
            label: "NO VEHICLE LINK".into(),
            detail: v.link.endpoint.clone(),
            level: Level::Error,
        };
    }
    let kind = px4::mode_kind(v.custom_mode);
    if !v.armed {
        return Authority {
            who: Who::Disarmed,
            label: "DISARMED".into(),
            detail: format!("pilot · {}", v.mode),
            level: Level::Info,
        };
    }
    match kind {
        ModeKind::Pilot => Authority {
            who: Who::Pilot,
            label: format!("PILOT · {}", v.mode),
            detail: "virtual sticks / gamepad".into(),
            level: Level::Ok,
        },
        ModeKind::Px4Auto => Authority {
            who: Who::Px4Auto,
            label: format!("PX4 AUTO · {}", v.mode),
            detail: "PX4 flies by itself; select Position to take over".into(),
            level: Level::Warn,
        },
        ModeKind::Offboard => {
            let beh = autonomy
                .map(|a| format!(" · {} / {}", a.behaviour, a.avoidance))
                .unwrap_or_default();
            match exec {
                Some(e) if exec_commanding(&e.mode) || e.mode == "standby" => Authority {
                    who: Who::Autonomy,
                    label: format!("AUTONOMY{beh}"),
                    detail: format!("executive {} · select Position to take over", e.mode),
                    level: Level::Warn,
                },
                Some(e) => Authority {
                    who: Who::Autonomy,
                    label: format!("OFFBOARD · executive {}", e.mode),
                    detail: "PX4 in Offboard but the executive is not commanding - take over!"
                        .into(),
                    level: Level::Error,
                },
                None => Authority {
                    who: Who::Autonomy,
                    label: "AUTONOMY (offboard)".into(),
                    detail:
                        "ROS link down: no autonomy status - take over with Position if in doubt"
                            .into(),
                    level: Level::Error,
                },
            }
        }
        ModeKind::Unknown => Authority {
            who: Who::Pilot,
            label: format!("MODE {}", v.mode),
            detail: String::new(),
            level: Level::Warn,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::px4::encode;

    fn vs() -> VehicleState {
        let mut v = VehicleState {
            connected: true,
            armed: true,
            custom_mode: encode(3, 0),
            mode: "Position".into(),
            ..Default::default()
        };
        v.position_enu = Some([0.0, 0.0, 1.3]);
        v.position_t = 10.0;
        v
    }

    #[test]
    fn who_is_in_control() {
        let mut v = vs();
        assert_eq!(authority(&v, None, None).who, Who::Pilot);
        v.custom_mode = encode(4, 3);
        v.mode = "Hold".into();
        assert_eq!(authority(&v, None, None).who, Who::Px4Auto);
        v.custom_mode = encode(6, 0);
        let a = authority(&v, None, None);
        assert_eq!(
            (a.who, a.level),
            (Who::Autonomy, Level::Error),
            "ROS down while offboard is flagged"
        );
        let e = ExecutiveStatus {
            mode: "mission".into(),
            ..Default::default()
        };
        let au = AutonomyStatus {
            behaviour: "goto".into(),
            avoidance: "vfh".into(),
            ..Default::default()
        };
        let a = authority(&v, Some(&e), Some(&au));
        assert_eq!(a.who, Who::Autonomy);
        assert!(a.label.contains("goto / vfh"));
        let e = ExecutiveStatus {
            mode: "manual".into(),
            ..Default::default()
        };
        assert_eq!(authority(&v, Some(&e), None).level, Level::Error);
        v.armed = false;
        assert_eq!(authority(&v, None, None).who, Who::Disarmed);
        v.connected = false;
        assert_eq!(authority(&v, None, None).who, Who::NoLink);
    }

    #[test]
    fn preflight_checks() {
        let mut v = vs();
        v.sys_status_t = 1.0;
        v.sensors_present = 0x1000_0000 | 0x2F;
        v.sensors_enabled = v.sensors_present;
        v.sensors_health = v.sensors_present & !0x04; // mag unhealthy, prearm ok
        v.battery_pct = Some(30.0);
        v.estimator = Some(EstimatorInfo {
            flags: EKF_ATTITUDE | EKF_VELOCITY_HORIZ | EKF_POS_HORIZ_REL | EKF_POS_VERT_ABS,
            ..Default::default()
        });
        v.status_text.push_back(StatusText {
            t: 100.0,
            severity: 2,
            severity_name: "CRITICAL",
            text: "Preflight Fail: ekf2 missing data".into(),
        });
        let c = preflight(&v, 10.5, 110.0);
        let get = |n: &str| c.iter().find(|x| x.name == n).unwrap().clone();
        assert_eq!(get("Sensors").level, Level::Error);
        assert!(get("Sensors").detail.contains("mag"));
        assert_eq!(get("EKF").level, Level::Ok);
        assert_eq!(get("Battery").level, Level::Warn);
        assert_eq!(get("Local position").level, Level::Ok);
        assert!(get("Arming messages").detail.contains("ekf2"));
        // stale position, old arming message
        let c = preflight(&v, 20.0, 1000.0);
        assert!(c.iter().all(|x| x.name != "Arming messages"));
        assert_eq!(
            c.iter().find(|x| x.name == "Local position").unwrap().level,
            Level::Error
        );
        v.connected = false;
        assert_eq!(preflight(&v, 0.0, 0.0).len(), 1);
    }
}
