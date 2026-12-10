//! PX4 specifics seen over MAVLink: flight-mode encoding (custom_mode of HEARTBEAT /
//! MAV_CMD_DO_SET_MODE, px4_custom_mode.h) and the indoor parameter profile.
//! Mirrors dn_demo/px4_modes.py and dn_demo/gcs_link.py (INDOOR_PROFILE).

pub const MAIN_MANUAL: u8 = 1;
pub const MAIN_ALTCTL: u8 = 2;
pub const MAIN_POSCTL: u8 = 3;
pub const MAIN_AUTO: u8 = 4;
pub const MAIN_ACRO: u8 = 5;
pub const MAIN_OFFBOARD: u8 = 6;
pub const MAIN_STABILIZED: u8 = 7;

/// User-facing mode names (QGroundControl wording) -> (main, sub).
pub const MODES: &[(&str, u8, u8)] = &[
    ("Manual", 1, 0),
    ("Stabilized", 7, 0),
    ("Altitude", 2, 0),
    ("Position", 3, 0),
    ("Offboard", 6, 0),
    ("Takeoff", 4, 2),
    ("Hold", 4, 3),
    ("Mission", 4, 4),
    ("Return", 4, 5),
    ("Land", 4, 6),
    ("Acro", 5, 0),
];

/// Modes offered as pilot buttons (in this order).
pub const PILOT_MODES: &[&str] = &[
    "Position",
    "Altitude",
    "Stabilized",
    "Manual",
    "Hold",
    "Land",
    "Return",
    "Offboard",
];

pub const MAV_MODE_FLAG_CUSTOM_MODE_ENABLED: u8 = 1;
pub const MAV_MODE_FLAG_SAFETY_ARMED: u8 = 128;

pub fn decode(custom_mode: u32) -> (u8, u8) {
    (
        ((custom_mode >> 16) & 0xFF) as u8,
        ((custom_mode >> 24) & 0xFF) as u8,
    )
}

pub fn encode(main: u8, sub: u8) -> u32 {
    ((main as u32) << 16) | ((sub as u32) << 24)
}

pub fn mode_name(custom_mode: u32) -> String {
    let (main, mut sub) = decode(custom_mode);
    if main != MAIN_AUTO {
        sub = 0;
    }
    MODES
        .iter()
        .find(|(_, m, s)| *m == main && *s == sub)
        .map(|(n, _, _)| n.to_string())
        .unwrap_or_else(|| format!("main{main}/sub{sub}"))
}

/// param1..3 of MAV_CMD_DO_SET_MODE for a user-facing mode name.
pub fn set_mode_params(name: &str) -> Option<(f32, f32, f32)> {
    MODES
        .iter()
        .find(|(n, _, _)| n.eq_ignore_ascii_case(name))
        .map(|(_, m, s)| {
            (
                MAV_MODE_FLAG_CUSTOM_MODE_ENABLED as f32,
                *m as f32,
                *s as f32,
            )
        })
}

pub fn is_offboard(custom_mode: u32) -> bool {
    decode(custom_mode).0 == MAIN_OFFBOARD
}

/// Kind of authority a PX4 mode implies (used for the "who is in control" indicator).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeKind {
    /// pilot sticks drive the vehicle (Manual, Stabilized, Altitude, Position, Acro)
    Pilot,
    /// PX4 flies by itself (Takeoff, Hold, Land, Return, Mission)
    Px4Auto,
    /// external setpoints (our autonomy via the ROS bridge)
    Offboard,
    Unknown,
}

pub fn mode_kind(custom_mode: u32) -> ModeKind {
    match decode(custom_mode).0 {
        MAIN_MANUAL | MAIN_ALTCTL | MAIN_POSCTL | MAIN_ACRO | MAIN_STABILIZED => ModeKind::Pilot,
        MAIN_AUTO => ModeKind::Px4Auto,
        MAIN_OFFBOARD => ModeKind::Offboard,
        _ => ModeKind::Unknown,
    }
}

/// Indoor safety profile (PX4 defaults are made for outdoor flight: RTL climbs to 60 m, manual speed
/// 10 m/s, take-off to 2.5 m). Same values as the web GCS (dn_demo/gcs_link.py INDOOR_PROFILE).
pub const INDOOR_PROFILE: &[(&str, f32)] = &[
    ("MIS_TAKEOFF_ALT", 1.3),
    ("RTL_RETURN_ALT", 1.3),
    ("RTL_DESCEND_ALT", 1.3),
    ("MPC_VEL_MANUAL", 1.5),
    ("MPC_XY_VEL_MAX", 2.0),
    ("MPC_Z_VEL_MAX_UP", 1.0),
    ("MPC_Z_VEL_MAX_DN", 0.7),
    ("MPC_TKO_SPEED", 0.8),
    ("MPC_LAND_SPEED", 0.5),
    ("NAV_MC_ALT_RAD", 0.15),
];

/// MAVLink STATUSTEXT severities.
pub const SEVERITY: [&str; 8] = [
    "EMERGENCY",
    "ALERT",
    "CRITICAL",
    "ERROR",
    "WARNING",
    "NOTICE",
    "INFO",
    "DEBUG",
];

/// Force-disarm magic number (param2 of MAV_CMD_COMPONENT_ARM_DISARM).
pub const FORCE_DISARM_MAGIC: f32 = 21196.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_codes_match_px4() {
        // same expectations as tests/test_demo.py::test_px4_mode_codes
        assert_eq!(mode_name(encode(3, 0)), "Position");
        assert_eq!(mode_name(encode(4, 3)), "Hold");
        assert_eq!(mode_name(encode(4, 6)), "Land");
        assert_eq!(mode_name(encode(6, 0)), "Offboard");
        assert_eq!(mode_name(encode(2, 5)), "Altitude"); // sub ignored outside AUTO
        assert_eq!(set_mode_params("Offboard"), Some((1.0, 6.0, 0.0)));
        assert_eq!(set_mode_params("return"), Some((1.0, 4.0, 5.0)));
        assert_eq!(set_mode_params("Warp"), None);
        assert!(is_offboard(encode(6, 0)));
        assert_eq!(mode_kind(encode(4, 2)), ModeKind::Px4Auto);
        assert_eq!(mode_kind(encode(3, 0)), ModeKind::Pilot);
        assert_eq!(mode_kind(encode(6, 0)), ModeKind::Offboard);
        for name in PILOT_MODES {
            assert!(set_mode_params(name).is_some(), "{name}");
        }
    }
}
