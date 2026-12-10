//! Vehicle state as decoded from MAVLink (serializable: shown in the UI, written to recordings, printed
//! by the CLI). Positions/velocities are converted to ENU here (MAVLink LOCAL_POSITION_NED is NED).

use std::collections::{BTreeMap, VecDeque};

use serde::Serialize;

use crate::util::Log;

#[derive(Debug, Clone, Serialize)]
pub struct StatusText {
    pub t: f64,
    pub severity: u8,
    pub severity_name: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Ack {
    pub t: f64,
    pub command: String,
    pub result: String,
    pub accepted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub enum ParamValue {
    Real(f32),
    Int(i32),
}

impl ParamValue {
    pub fn as_f64(&self) -> f64 {
        match self {
            Self::Real(v) => *v as f64,
            Self::Int(v) => *v as f64,
        }
    }
}

impl std::fmt::Display for ParamValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Real(v) => write!(f, "{v}"),
            Self::Int(v) => write!(f, "{v}"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Param {
    pub value: ParamValue,
    /// MAV_PARAM_TYPE as integer
    pub ptype: u8,
    pub index: u16,
    pub t: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectorEntry {
    pub t: f64,
    pub count: u64,
    pub sysid: u8,
    pub compid: u8,
    pub text: String,
}

/// Quality of the MAVLink link as seen by the GCS.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LinkStats {
    pub endpoint: String,
    pub frames_rx: u64,
    pub frames_tx: u64,
    pub bytes_rx: u64,
    pub crc_errors: u64,
    pub unknown_msgs: u64,
    /// lost packets estimated from sequence gaps of the autopilot component
    pub lost: u64,
    pub loss_pct: f64,
    pub rate_hz: f64,
    /// round trip via TIMESYNC (ms), smoothed
    pub rtt_ms: Option<f64>,
    pub heartbeat_age: Option<f64>,
    pub radio_rssi: Option<u8>,
    pub radio_remrssi: Option<u8>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct EstimatorInfo {
    pub flags: u16,
    pub pos_horiz_ratio: f32,
    pub pos_vert_ratio: f32,
    pub vel_ratio: f32,
    pub mag_ratio: f32,
    pub t: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VehicleState {
    pub connected: bool,
    pub system_id: u8,
    pub component_id: u8,
    pub armed: bool,
    pub mode: String,
    pub custom_mode: u32,
    pub system_status: String,
    pub landed_state: String,
    /// MAVLink ATTITUDE (FRD/NED): roll right positive, radians
    pub roll: f32,
    /// MAVLink ATTITUDE (FRD/NED): pitch nose-up positive, radians
    pub pitch: f32,
    /// time of the last ATTITUDE message (None = never received; the navball shows "no attitude")
    pub attitude_t: Option<f64>,
    /// MAVLink ATTITUDE yaw (clockwise from north), radians
    pub yaw_ned: f32,
    /// compass heading (0 = north, clockwise), degrees
    pub heading_deg: f32,
    /// ENU yaw (CCW from east), radians - the repo convention
    pub yaw_enu: f32,
    pub position_enu: Option<[f32; 3]>,
    pub velocity_enu: Option<[f32; 3]>,
    pub position_t: f64,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub alt_amsl: Option<f32>,
    pub alt_rel: Option<f32>,
    pub battery_v: Option<f32>,
    pub battery_pct: Option<f32>,
    pub battery_a: Option<f32>,
    pub gps_fix: Option<u8>,
    pub satellites: Option<u8>,
    pub gps_eph: Option<f32>,
    pub home_enu: Option<[f32; 3]>,
    pub sensors_present: u32,
    pub sensors_enabled: u32,
    pub sensors_health: u32,
    pub sys_status_t: f64,
    pub estimator: Option<EstimatorInfo>,
    pub link: LinkStats,
    #[serde(skip)]
    pub status_text: VecDeque<StatusText>,
    pub status_text_total: u64,
    #[serde(skip)]
    pub acks: VecDeque<Ack>,
    #[serde(skip)]
    pub events: Log,
    #[serde(skip)]
    pub params: BTreeMap<String, Param>,
    pub param_count: Option<u16>,
    #[serde(skip)]
    pub inspector: BTreeMap<String, InspectorEntry>,
    /// sticks as currently sent (x fwd, y right, z thrust 0..1, r yaw right)
    pub sticks: [f32; 4],
    pub sticks_enabled: bool,
    pub sticks_active: bool,
}

impl Default for VehicleState {
    fn default() -> Self {
        Self {
            connected: false,
            system_id: 1,
            component_id: 1,
            armed: false,
            mode: "unknown".into(),
            custom_mode: 0,
            system_status: String::new(),
            landed_state: String::new(),
            roll: 0.0,
            pitch: 0.0,
            attitude_t: None,
            yaw_ned: 0.0,
            heading_deg: 0.0,
            yaw_enu: 0.0,
            position_enu: None,
            velocity_enu: None,
            position_t: 0.0,
            lat: None,
            lon: None,
            alt_amsl: None,
            alt_rel: None,
            battery_v: None,
            battery_pct: None,
            battery_a: None,
            gps_fix: None,
            satellites: None,
            gps_eph: None,
            home_enu: None,
            sensors_present: 0,
            sensors_enabled: 0,
            sensors_health: 0,
            sys_status_t: 0.0,
            estimator: None,
            link: LinkStats::default(),
            status_text: VecDeque::new(),
            status_text_total: 0,
            acks: VecDeque::new(),
            events: Log::new(200),
            params: BTreeMap::new(),
            param_count: None,
            inspector: BTreeMap::new(),
            sticks: [0.0, 0.0, 0.5, 0.0],
            sticks_enabled: true,
            sticks_active: false,
        }
    }
}

impl VehicleState {
    /// Attitude for the navball (FRD/NED Euler angles), None until the first ATTITUDE message.
    pub fn attitude(&self) -> Option<crate::navball::Attitude> {
        self.attitude_t
            .map(|_| crate::navball::Attitude::from_mavlink(self.roll, self.pitch, self.yaw_ned))
    }
    /// Height above the home point (PX4's local z origin is the EKF origin, which can sit metres away
    /// from the take-off spot, e.g. baro drift before arming). Falls back to the local z without home.
    pub fn height(&self) -> Option<f32> {
        let p = self.position_enu?;
        Some(p[2] - self.home_enu.map(|h| h[2]).unwrap_or(0.0))
    }

    /// Resting on the ground: PX4 reports ON_GROUND, or within 0.15 m of home height; and |v| < 0.2 m/s.
    pub fn resting(&self) -> bool {
        let (Some(h), Some(v)) = (self.height(), self.velocity_enu) else {
            return false;
        };
        let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        speed < 0.2 && (self.landed_state == "ON_GROUND" || h < 0.15)
    }

    pub fn param(&self, name: &str) -> Option<f64> {
        self.params.get(name).map(|p| p.value.as_f64())
    }

    /// Compact JSON snapshot for recordings / CLI (no big collections).
    pub fn summary_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

/// MAV_SYS_STATUS_SENSOR bits we show in the health panel.
pub const SENSOR_BITS: &[(u32, &str)] = &[
    (0x01, "gyro"),
    (0x02, "accel"),
    (0x04, "mag"),
    (0x08, "baro"),
    (0x20, "GPS"),
    (0x200000, "AHRS/EKF"),
    (0x10000, "RC/manual control"),
    (0x2000000, "battery"),
    (0x1000, "motors"),
    (0x8000, "x/y position ctrl"),
];

/// Pre-arm checks passed (PX4 sets this in onboard_control_sensors_health when it is ready to arm).
pub const MAV_SYS_STATUS_PREARM_CHECK: u32 = 0x10000000;

/// ESTIMATOR_STATUS flags.
pub const EKF_ATTITUDE: u16 = 1;
pub const EKF_VELOCITY_HORIZ: u16 = 2;
pub const EKF_VELOCITY_VERT: u16 = 4;
pub const EKF_POS_HORIZ_REL: u16 = 8;
pub const EKF_POS_HORIZ_ABS: u16 = 16;
pub const EKF_POS_VERT_ABS: u16 = 32;
pub const EKF_CONST_POS_MODE: u16 = 128;
pub const EKF_GPS_GLITCH: u16 = 1024;
pub const EKF_ACCEL_ERROR: u16 = 2048;
