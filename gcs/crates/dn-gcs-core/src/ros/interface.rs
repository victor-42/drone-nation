//! The versioned GCS <-> drone ROS interface (docs/GCS_INTERFACE.md). Major version
//! [`INTERFACE_VERSION`]; every JSON status message carries `"iface": <major>`. Additive fields do not
//! bump the major version; the GCS ignores unknown fields and tolerates missing ones.
//! Messages without `iface` are the pre-GCS web-dashboard format ("v0") and are still decoded.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const INTERFACE_VERSION: u32 = 1;

/// ROS 2 topic names (the Zenoh key is the name without the leading '/', see [`zenoh_key`]).
pub mod topics {
    pub const AUTONOMY_STATUS: &str = "/dn/autonomy/status"; // std_msgs/String JSON, 4 Hz
    pub const EXECUTIVE_STATUS: &str = "/dn/executive/status"; // std_msgs/String JSON, 5 Hz
    pub const MAP: &str = "/dn/autonomy/map"; // nav_msgs/OccupancyGrid, 1 Hz
    pub const COVERAGE: &str = "/dn/autonomy/coverage"; // nav_msgs/OccupancyGrid, 0.5 Hz
    pub const OBJECTS: &str = "/dn/autonomy/objects"; // std_msgs/String JSON, 1 Hz
    pub const COMMAND: &str = "/dn/autonomy/command"; // std_msgs/String JSON, GCS -> drone
    pub const PONG: &str = "/dn/gcs/pong"; // std_msgs/String JSON, reply to op "ping"
}

/// Zenoh key expression zenoh-bridge-ros2dds uses for a ROS topic (`/a/b` -> `a/b`), with an
/// optional prefix (bridge started with a namespace).
pub fn zenoh_key(prefix: &str, topic: &str) -> String {
    let t = topic.trim_start_matches('/');
    let p = prefix.trim_matches('/');
    if p.is_empty() {
        t.to_string()
    } else {
        format!("{p}/{t}")
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EventLine {
    pub t: f64,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModuleInfo {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub path: Option<String>,
    pub run: Option<String>,
    pub run_state: Option<String>,
    pub created: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ShieldInfo {
    pub interventions: Option<u64>,
    pub steps: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Candidate {
    pub x: f64,
    pub y: f64,
    pub yaw: Option<f64>,
    pub kind: String,
    pub selected: bool,
}

/// /dn/autonomy/status (dn_ros/nodes/autonomy_node.py)
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AutonomyStatus {
    pub iface: Option<u32>,
    pub node: Option<String>,
    pub stamp: Option<f64>,
    pub behaviour: String,
    pub behaviour_since: Option<f64>,
    pub behaviours: Vec<String>,
    pub avoidance: String,
    pub avoidance_since: Option<f64>,
    pub avoidance_path: Option<String>,
    pub avoidance_error: Option<String>,
    pub loading: Option<String>,
    pub position: Option<Vec<f64>>,
    pub yaw: Option<f64>,
    pub goal: Option<Vec<f64>>,
    pub subgoal: Option<Vec<f64>>,
    pub hold_point: Option<Vec<f64>>,
    pub path: Option<Vec<Vec<f64>>>,
    pub candidate_kind: Option<String>,
    pub n_candidates: Option<u64>,
    pub candidates: Vec<Candidate>,
    pub v_cmd: Option<Vec<f64>>,
    pub action: Option<Vec<f64>>,
    pub known_area_m2: Option<f64>,
    pub seen_area_m2: Option<f64>,
    pub plan_ms: Option<f64>,
    pub step_ms: Option<f64>,
    pub n_depth: Option<u64>,
    pub odom_age: Option<f64>,
    pub shield: ShieldInfo,
    pub last_error: Option<String>,
    pub events: Vec<EventLine>,
    pub modules: Vec<ModuleInfo>,
}

/// /dn/executive/status (dn_ros/nodes/px4_bridge_node.py)
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExecutiveStatus {
    pub iface: Option<u32>,
    pub node: Option<String>,
    pub stamp: Option<f64>,
    pub mode: String,
    pub mode_since: Option<f64>,
    pub engaged: bool,
    pub in_control: Option<String>,
    pub nav_state: String,
    pub armed: bool,
    pub streaming: bool,
    pub estimate_age: Option<f64>,
    pub setpoint_age: Option<f64>,
    pub position: Option<Vec<f64>>,
    pub n_odom: Option<u64>,
    pub events: Vec<EventLine>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ObjectHypothesis {
    pub id: i64,
    #[serde(rename = "class")]
    pub class_name: String,
    pub position: Vec<f64>,
    pub confidence: f64,
    pub confirmed: bool,
    pub n_detections: u64,
    /// detections from inside the belief map's confirmation range (dn_core.mapping.belief.BeliefConfig)
    pub n_close: u64,
    /// closest distance (m) this hypothesis was ever detected from; `None` before the first detection
    pub closest_view_m: Option<f64>,
}

/// /dn/autonomy/objects
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ObjectsMsg {
    pub iface: Option<u32>,
    pub stamp: Option<f64>,
    pub frame: String,
    pub objects: Vec<ObjectHypothesis>,
}

/// /dn/gcs/pong
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Pong {
    pub iface: Option<u32>,
    pub id: u64,
    pub t: f64,
    pub node: String,
}

/// Version check result for a decoded status message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IfaceCompat {
    Legacy,
    Ok,
    TooNew(u32),
}

pub fn compat(iface: Option<u32>) -> IfaceCompat {
    match iface {
        None => IfaceCompat::Legacy,
        Some(v) if v <= INTERFACE_VERSION => IfaceCompat::Ok,
        Some(v) => IfaceCompat::TooNew(v),
    }
}

/// Commands (JSON on /dn/autonomy/command).
pub mod cmd {
    use super::*;
    fn base(op: &str) -> Value {
        json!({"op": op, "iface": INTERFACE_VERSION})
    }
    fn with(op: &str, extra: Value) -> String {
        let mut v = base(op);
        if let (Some(m), Some(e)) = (v.as_object_mut(), extra.as_object()) {
            for (k, x) in e {
                m.insert(k.clone(), x.clone());
            }
        }
        v.to_string()
    }
    pub fn set_avoidance(id: &str) -> String {
        with("set_avoidance", json!({"id": id}))
    }
    pub fn set_behaviour(name: &str) -> String {
        with("set_behaviour", json!({"name": name}))
    }
    /// goal in the PX4 local frame (ENU, m); z defaults to the autonomy's cruise height
    pub fn goto(x: f64, y: f64, z: Option<f64>) -> String {
        match z {
            Some(z) => with("goto", json!({"x": x, "y": y, "z": z})),
            None => with("goto", json!({"x": x, "y": y})),
        }
    }
    pub fn simple(op: &str) -> String {
        base(op).to_string()
    }
    pub fn ping(id: u64, t: f64) -> String {
        with("ping", json!({"id": id, "t": t}))
    }
    pub const RESET_MAP: &str = "reset_map";
    pub const REFRESH_MODULES: &str = "refresh_modules";
    pub const ENGAGE: &str = "engage";
    pub const DISENGAGE: &str = "disengage";
    pub const START: &str = "start";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_commands() {
        assert_eq!(zenoh_key("", topics::AUTONOMY_STATUS), "dn/autonomy/status");
        assert_eq!(
            zenoh_key("/drone1/", topics::COMMAND),
            "drone1/dn/autonomy/command"
        );
        let c: Value = serde_json::from_str(&cmd::goto(2.0, -1.0, None)).unwrap();
        assert_eq!(c["op"], "goto");
        assert_eq!(c["x"], 2.0);
        assert_eq!(c["iface"], INTERFACE_VERSION);
        let c: Value = serde_json::from_str(&cmd::set_avoidance("policy:latest")).unwrap();
        assert_eq!(c["id"], "policy:latest");
    }

    #[test]
    fn decodes_legacy_v0_status_and_v1() {
        // what the autonomy node published before this interface existed (web dashboard era)
        let v0 = r#"{"behaviour": "hold", "avoidance": "vfh", "avoidance_path": null, "avoidance_error": null,
            "loading": null, "position": [0.1, 0.2, 1.3], "yaw": 0.5, "goal": null, "subgoal": null,
            "hold_point": [0, 0, 1.3], "path": null, "candidate_kind": null, "n_candidates": 0,
            "v_cmd": [0, 0, 0], "action": [0, 0, 0], "known_area_m2": 35.2, "plan_ms": 0.0,
            "events": [{"t": 1.0, "text": "hold (first state estimate)"}], "n_depth": 12, "step_ms": 1.2,
            "odom_age": 0.01, "modules": [{"id": "vfh", "label": "VFH+", "kind": "baseline", "path": null,
            "run": null, "run_state": null, "created": null}]}"#;
        let s: AutonomyStatus = serde_json::from_str(v0).unwrap();
        assert_eq!(compat(s.iface), IfaceCompat::Legacy);
        assert_eq!(s.modules[0].id, "vfh");
        assert_eq!(s.known_area_m2, Some(35.2));
        let v1 = r#"{"iface": 1, "behaviour": "goto", "avoidance": "vfh", "future_field": 3,
            "candidates": [{"x": 1, "y": 2, "kind": "frontier", "selected": true}], "shield": {"interventions": 4}}"#;
        let s: AutonomyStatus = serde_json::from_str(v1).unwrap();
        assert_eq!(compat(s.iface), IfaceCompat::Ok);
        assert_eq!(s.candidates[0].kind, "frontier");
        assert_eq!(s.shield.interventions, Some(4));
        assert_eq!(compat(Some(2)), IfaceCompat::TooNew(2));
        let e: ExecutiveStatus = serde_json::from_str(
            r#"{"mode": "standby", "engaged": true, "nav_state": "posctl", "armed": true, "streaming": true,
            "estimate_age": 0.01, "setpoint_age": null, "position": null, "n_odom": 5, "events": []}"#,
        )
        .unwrap();
        assert!(e.engaged && e.in_control.is_none());
    }
}
