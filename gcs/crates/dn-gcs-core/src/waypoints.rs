//! Waypoint missions for the autonomy: a sequence of autonomy go-to goals (op `goto` on
//! /dn/autonomy/command), advanced on arrival. Shared by the desktop map (shift-click / waypoint click
//! mode) and `dn-gcs-cli goto` so both fly exactly the same command sequence.
//!
//! The mission only *sends go-to commands*; the autonomy plans and avoids, the pilot keeps authority over
//! the flight mode (the autonomy only flies in Offboard). Progress is judged from the vehicle position
//! (MAVLink LOCAL_POSITION_NED, PX4 local ENU) and the autonomy status:
//! * an intermediate waypoint counts as passed within `pass_radius`,
//! * the last one within `arrive_radius` (the autonomy's own arrive radius) or when the autonomy reports
//!   it reached it (behaviour `hold`, no goal, hold point = the waypoint),
//! * if the autonomy does not show the goal `resend_after` s after sending, the go-to is sent again (lost
//!   command), if it gives up (hold elsewhere without goal) the go-to is retried `max_retries` times,
//! * a leg taking longer than `leg_timeout` fails the mission.

use crate::ros::interface::{cmd, AutonomyStatus};

#[derive(Debug, Clone, PartialEq)]
pub enum MissionState {
    Idle,
    Running,
    Done,
    Failed(String),
    Stopped,
}

#[derive(Debug, Clone)]
pub struct WaypointMission {
    /// waypoints in the PX4 local frame (ENU, m)
    pub points: Vec<[f64; 2]>,
    /// flight height for the go-to (None = the autonomy's cruise height)
    pub z: Option<f64>,
    pub pass_radius: f64,
    pub arrive_radius: f64,
    pub leg_timeout: f64,
    pub resend_after: f64,
    pub max_retries: u32,
    pub state: MissionState,
    pub index: usize,
    leg_start: f64,
    last_sent: f64,
    acked: bool,
    retries: u32,
    /// (time, text) of everything the mission did
    pub events: Vec<(f64, String)>,
    /// time each waypoint was reached
    pub reached_at: Vec<f64>,
}

impl Default for WaypointMission {
    fn default() -> Self {
        Self {
            points: vec![],
            z: None,
            pass_radius: 0.5,
            arrive_radius: 0.35,
            leg_timeout: 90.0,
            resend_after: 2.0,
            max_retries: 2,
            state: MissionState::Idle,
            index: 0,
            leg_start: 0.0,
            last_sent: 0.0,
            acked: false,
            retries: 0,
            events: vec![],
            reached_at: vec![],
        }
    }
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn near(v: &Option<Vec<f64>>, p: [f64; 2], tol: f64) -> bool {
    match v {
        Some(g) if g.len() >= 2 => dist([g[0], g[1]], p) <= tol,
        _ => false,
    }
}

impl WaypointMission {
    pub fn new(points: Vec<[f64; 2]>) -> Self {
        Self {
            points,
            ..Default::default()
        }
    }

    pub fn is_running(&self) -> bool {
        self.state == MissionState::Running
    }

    pub fn current(&self) -> Option<[f64; 2]> {
        if self.is_running() {
            self.points.get(self.index).copied()
        } else {
            None
        }
    }

    /// Append a waypoint (also while running: it becomes the new last one).
    pub fn add(&mut self, p: [f64; 2]) {
        self.points.push(p);
        if matches!(self.state, MissionState::Done | MissionState::Failed(_)) {
            self.state = MissionState::Idle;
        }
    }

    /// Remove all waypoints (and stop). Returns the commands to send (hold, if it was running).
    pub fn clear(&mut self, now: f64) -> Vec<String> {
        let out = self.stop(now);
        self.points.clear();
        self.state = MissionState::Idle;
        self.index = 0;
        self.reached_at.clear();
        out
    }

    fn log(&mut self, now: f64, text: String) {
        log::info!("waypoints: {text}");
        self.events.push((now, text));
    }

    fn goto_cmd(&mut self, now: f64) -> String {
        let p = self.points[self.index];
        self.last_sent = now;
        cmd::goto(p[0], p[1], self.z)
    }

    fn begin_leg(&mut self, now: f64) -> Vec<String> {
        self.leg_start = now;
        self.acked = false;
        self.retries = 0;
        let p = self.points[self.index];
        self.log(
            now,
            format!(
                "waypoint {}/{} -> go-to ({:.2}, {:.2})",
                self.index + 1,
                self.points.len(),
                p[0],
                p[1]
            ),
        );
        vec![self.goto_cmd(now)]
    }

    /// Start from the first waypoint. Returns the commands to send.
    pub fn start(&mut self, now: f64) -> Vec<String> {
        if self.points.is_empty() {
            self.state = MissionState::Failed("no waypoints".into());
            return vec![];
        }
        self.state = MissionState::Running;
        self.index = 0;
        self.reached_at.clear();
        self.begin_leg(now)
    }

    /// Stop: the autonomy holds where it is.
    pub fn stop(&mut self, now: f64) -> Vec<String> {
        if !self.is_running() {
            return vec![];
        }
        self.state = MissionState::Stopped;
        self.log(now, "stopped by the operator".into());
        vec![cmd::set_behaviour("hold")]
    }

    /// Advance the mission. `pos` = vehicle position (PX4 local ENU), `au` = latest fresh autonomy status.
    /// Returns the commands to send on /dn/autonomy/command.
    pub fn tick(
        &mut self,
        now: f64,
        pos: Option<[f64; 2]>,
        au: Option<&AutonomyStatus>,
    ) -> Vec<String> {
        if !self.is_running() {
            return vec![];
        }
        let wp = self.points[self.index];
        let last = self.index + 1 == self.points.len();
        let d = pos.map(|p| dist(p, wp)).unwrap_or(f64::INFINITY);
        let shows_goal = au.map(|a| near(&a.goal, wp, 0.05)).unwrap_or(false);
        if shows_goal {
            self.acked = true;
        }
        let au_reached = au
            .map(|a| a.behaviour == "hold" && a.goal.is_none() && near(&a.hold_point, wp, 0.05))
            .unwrap_or(false);
        let radius = if last {
            self.arrive_radius
        } else {
            self.pass_radius
        };
        if d < radius || au_reached {
            self.reached_at.push(now);
            self.log(
                now,
                format!(
                    "waypoint {}/{} reached ({:.2} m, {:.1} s)",
                    self.index + 1,
                    self.points.len(),
                    d,
                    now - self.leg_start
                ),
            );
            if last {
                self.state = MissionState::Done;
                return vec![];
            }
            self.index += 1;
            return self.begin_leg(now);
        }
        if now - self.leg_start > self.leg_timeout {
            let why = format!(
                "waypoint {}/{}: leg timeout after {:.0} s ({:.2} m left)",
                self.index + 1,
                self.points.len(),
                self.leg_timeout,
                d
            );
            self.log(now, why.clone());
            self.state = MissionState::Failed(why);
            return vec![cmd::set_behaviour("hold")];
        }
        let Some(a) = au else { return vec![] };
        if !shows_goal {
            let gave_up = self.acked && a.goal.is_none();
            if gave_up {
                if self.retries >= self.max_retries {
                    let why = format!(
                        "waypoint {}/{}: the autonomy gave up {} times",
                        self.index + 1,
                        self.points.len(),
                        self.retries + 1
                    );
                    self.log(now, why.clone());
                    self.state = MissionState::Failed(why);
                    return vec![];
                }
                self.retries += 1;
                self.acked = false;
                self.log(
                    now,
                    format!(
                        "autonomy gave up on waypoint {} - retry {}",
                        self.index + 1,
                        self.retries
                    ),
                );
                return vec![self.goto_cmd(now)];
            }
            if !self.acked && now - self.last_sent > self.resend_after {
                self.log(
                    now,
                    format!("waypoint {} not acknowledged - resend", self.index + 1),
                );
                return vec![self.goto_cmd(now)];
            }
        }
        vec![]
    }

    /// One-line status for the UI.
    pub fn summary(&self) -> String {
        match &self.state {
            MissionState::Idle => format!("{} waypoint(s), not started", self.points.len()),
            MissionState::Running => format!("flying to {}/{}", self.index + 1, self.points.len()),
            MissionState::Done => format!("done ({} waypoints)", self.points.len()),
            MissionState::Failed(w) => format!("FAILED: {w}"),
            MissionState::Stopped => format!("stopped at {}/{}", self.index + 1, self.points.len()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn goal_of(c: &str) -> [f64; 2] {
        let v: Value = serde_json::from_str(c).unwrap();
        assert_eq!(v["op"], "goto");
        [v["x"].as_f64().unwrap(), v["y"].as_f64().unwrap()]
    }

    fn au(goal: Option<[f64; 2]>, behaviour: &str, hold: Option<[f64; 2]>) -> AutonomyStatus {
        AutonomyStatus {
            behaviour: behaviour.into(),
            goal: goal.map(|g| vec![g[0], g[1], 1.3]),
            hold_point: hold.map(|g| vec![g[0], g[1], 1.3]),
            ..Default::default()
        }
    }

    #[test]
    fn sequence_advances_on_pass_and_arrival() {
        let mut m = WaypointMission::new(vec![[1.0, 0.0], [2.0, 0.0], [2.0, 2.0]]);
        let c = m.start(0.0);
        assert_eq!(c.len(), 1);
        assert_eq!(goal_of(&c[0]), [1.0, 0.0]);
        // acknowledged, still far: nothing to send
        let a = au(Some([1.0, 0.0]), "goto", None);
        assert!(m.tick(0.5, Some([0.0, 0.0]), Some(&a)).is_empty());
        // within the pass radius of an intermediate waypoint -> next go-to
        let c = m.tick(1.0, Some([0.6, 0.0]), Some(&a));
        assert_eq!(goal_of(&c[0]), [2.0, 0.0]);
        assert_eq!(m.index, 1);
        // the autonomy reports it reached waypoint 2 (hold at it, no goal) -> next
        let a = au(None, "hold", Some([2.0, 0.0]));
        let c = m.tick(2.0, Some([1.2, 0.0]), Some(&a));
        assert_eq!(goal_of(&c[0]), [2.0, 2.0]);
        // last waypoint needs the (smaller) arrive radius
        let a = au(Some([2.0, 2.0]), "goto", None);
        assert!(m.tick(3.0, Some([2.0, 1.55]), Some(&a)).is_empty());
        assert!(m.is_running());
        assert!(m.tick(4.0, Some([2.0, 1.7]), Some(&a)).is_empty());
        assert_eq!(m.state, MissionState::Done);
        assert_eq!(m.reached_at.len(), 3);
        // done: no more commands
        assert!(m.tick(5.0, Some([0.0, 0.0]), Some(&a)).is_empty());
    }

    #[test]
    fn resend_retry_timeout_stop() {
        let mut m = WaypointMission::new(vec![[3.0, 0.0]]);
        m.leg_timeout = 20.0;
        m.start(0.0);
        // the autonomy still shows another goal: resend after resend_after s, not before
        let other = au(Some([9.0, 9.0]), "goto", None);
        assert!(m.tick(1.0, Some([0.0, 0.0]), Some(&other)).is_empty());
        let c = m.tick(2.5, Some([0.0, 0.0]), Some(&other));
        assert_eq!(goal_of(&c[0]), [3.0, 0.0]);
        // acknowledged, then the autonomy gives up (hold elsewhere, no goal) -> retry, twice, then fail
        let ok = au(Some([3.0, 0.0]), "goto", None);
        let gave_up = au(None, "hold", Some([1.0, 0.0]));
        for _ in 0..2 {
            m.tick(3.0, Some([0.5, 0.0]), Some(&ok));
            let c = m.tick(4.0, Some([1.0, 0.0]), Some(&gave_up));
            assert_eq!(goal_of(&c[0]), [3.0, 0.0]);
        }
        m.tick(5.0, Some([1.0, 0.0]), Some(&ok));
        m.tick(6.0, Some([1.0, 0.0]), Some(&gave_up));
        assert!(matches!(m.state, MissionState::Failed(_)));
        // leg timeout
        let mut m = WaypointMission::new(vec![[3.0, 0.0]]);
        m.leg_timeout = 10.0;
        m.start(0.0);
        let c = m.tick(11.0, Some([0.0, 0.0]), Some(&ok));
        assert!(c[0].contains("hold"));
        assert!(m.summary().contains("timeout"));
        // stop / clear / add
        let mut m = WaypointMission::new(vec![[1.0, 1.0]]);
        m.start(0.0);
        assert!(m.stop(1.0)[0].contains("hold"));
        assert_eq!(m.state, MissionState::Stopped);
        m.add([2.0, 2.0]);
        assert_eq!(m.points.len(), 2);
        assert!(m.clear(2.0).is_empty());
        assert!(m.points.is_empty());
        assert!(m.start(3.0).is_empty());
        assert!(matches!(m.state, MissionState::Failed(_)));
    }

    #[test]
    fn without_autonomy_status_only_position_counts() {
        let mut m = WaypointMission::new(vec![[1.0, 0.0]]);
        m.start(0.0);
        assert!(m.tick(10.0, Some([0.0, 0.0]), None).is_empty());
        assert!(m.tick(11.0, None, None).is_empty());
        m.tick(12.0, Some([0.9, 0.1]), None);
        assert_eq!(m.state, MissionState::Done);
    }
}
