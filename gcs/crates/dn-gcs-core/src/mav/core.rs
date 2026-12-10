//! MAVLink GCS protocol logic without I/O: decode telemetry into [`VehicleState`], produce outgoing
//! messages (heartbeat, MANUAL_CONTROL virtual sticks, TIMESYNC, commands with ack tracking and
//! retries, parameter protocol). Time is passed in explicitly (monotonic seconds) so everything is
//! unit-testable with a fake PX4; [`super::link`] runs it on a real transport.

use std::collections::{BTreeSet, VecDeque};

use mavlink::common::*;
use mavlink::types::CharArray;

use super::frame::Frame;
use super::state::*;
use crate::px4;
use crate::util::{unix_now, wrap_pi, Level};

pub const HEARTBEAT_PERIOD: f64 = 1.0;
pub const MANUAL_PERIOD: f64 = 0.05; // 20 Hz
pub const STICK_TIMEOUT: f64 = 0.5; // UI sticks older than this -> neutral
pub const LINK_TIMEOUT: f64 = 3.0;
pub const TIMESYNC_PERIOD: f64 = 1.0;
pub const CMD_RETRY: f64 = 1.0;
pub const CMD_TRIES: u32 = 3;

#[derive(Debug, Clone)]
struct PendingCmd {
    cmd: MavCmd,
    params: [f32; 7],
    note: String,
    sent_at: f64,
    tries: u32,
}

#[derive(Debug, Clone)]
struct PendingParamSet {
    name: String,
    value: ParamValue,
    ptype: MavParamType,
    sent_at: f64,
    tries: u32,
}

pub struct MavCore {
    pub state: VehicleState,
    pub out: VecDeque<MavMessage>,
    auto_params: Vec<(String, f32)>,
    sticks: [f32; 4],
    sticks_t: f64,
    last_hb_sent: f64,
    last_manual: f64,
    last_timesync: f64,
    last_hb_rx: Option<f64>,
    pending: Vec<PendingCmd>,
    pending_params: Vec<PendingParamSet>,
    takeoff_at: Option<(f64, Option<f32>)>,
    timesync_sent: VecDeque<(i64, f64)>,
    last_seq: Option<u8>,
    win_t: f64,
    win_frames: u64,
    win_lost: u64,
    win_rx: u64,
    param_list_t: Option<f64>,
    param_last_rx: f64,
    param_seen: BTreeSet<u16>,
    param_rounds: u32,
    other_systems: BTreeSet<u8>,
}

fn cmd_name(c: MavCmd) -> String {
    format!("{c:?}").trim_start_matches("MAV_CMD_").to_string()
}

fn chars(c: &[u8]) -> String {
    let end = c.iter().position(|b| *b == 0).unwrap_or(c.len());
    String::from_utf8_lossy(&c[..end]).trim().to_string()
}

fn is_int_type(t: MavParamType) -> bool {
    !matches!(
        t,
        MavParamType::MAV_PARAM_TYPE_REAL32 | MavParamType::MAV_PARAM_TYPE_REAL64
    )
}

impl MavCore {
    pub fn new(endpoint: &str, auto_params: Vec<(String, f32)>) -> Self {
        let mut state = VehicleState::default();
        state.link.endpoint = endpoint.to_string();
        Self {
            state,
            out: VecDeque::new(),
            auto_params,
            sticks: [0.0, 0.0, 0.5, 0.0],
            sticks_t: -1e9,
            last_hb_sent: -1e9,
            last_manual: -1e9,
            last_timesync: -1e9,
            last_hb_rx: None,
            pending: Vec::new(),
            pending_params: Vec::new(),
            takeoff_at: None,
            timesync_sent: VecDeque::new(),
            last_seq: None,
            win_t: 0.0,
            win_frames: 0,
            win_lost: 0,
            win_rx: 0,
            param_list_t: None,
            param_last_rx: 0.0,
            param_seen: BTreeSet::new(),
            param_rounds: 0,
            other_systems: BTreeSet::new(),
        }
    }

    pub fn event(&mut self, level: Level, text: impl Into<String>) {
        self.state.events.push(level, text);
    }

    // ------------------------------------------------------------------ receive
    pub fn handle(&mut self, now: f64, f: &Frame) {
        let st = &mut self.state;
        st.link.frames_rx += 1;
        self.win_frames += 1;
        let Some(msg) = &f.msg else {
            return;
        };
        let name = mavlink::Message::message_name(msg);
        let entry = st
            .inspector
            .entry(name.to_string())
            .or_insert(InspectorEntry {
                t: 0.0,
                count: 0,
                sysid: f.header.system_id,
                compid: f.header.component_id,
                text: String::new(),
            });
        entry.count += 1;
        let wall = unix_now();
        if wall - entry.t > 0.25 || entry.text.is_empty() {
            let mut s = format!("{msg:?}");
            s.truncate(600);
            entry.text = s;
        }
        entry.t = wall;
        entry.sysid = f.header.system_id;
        entry.compid = f.header.component_id;

        if let MavMessage::HEARTBEAT(hb) = msg {
            if hb.mavtype == MavType::MAV_TYPE_GCS
                || hb.autopilot != MavAutopilot::MAV_AUTOPILOT_PX4
            {
                return;
            }
            if st.connected && f.header.system_id != st.system_id {
                if self.other_systems.insert(f.header.system_id) {
                    let sid = f.header.system_id;
                    self.event(
                        Level::Warn,
                        format!("ignoring a second vehicle (system {sid}) on this link"),
                    );
                }
                return;
            }
            let just = !st.connected;
            st.system_id = f.header.system_id;
            st.component_id = f.header.component_id;
            st.connected = true;
            self.last_hb_rx = Some(now);
            st.armed = hb.base_mode.bits() & px4::MAV_MODE_FLAG_SAFETY_ARMED != 0;
            st.custom_mode = hb.custom_mode;
            st.mode = px4::mode_name(hb.custom_mode);
            st.system_status = format!("{:?}", hb.system_status)
                .trim_start_matches("MAV_STATE_")
                .to_string();
            if just {
                let sid = st.system_id;
                self.event(Level::Ok, format!("connected to PX4 (system {sid})"));
                self.last_seq = None;
                if !self.auto_params.is_empty() {
                    let p = self.auto_params.clone();
                    self.event(
                        Level::Info,
                        format!("writing parameter profile on connect ({} params)", p.len()),
                    );
                    for (k, v) in p {
                        self.set_param(now, &k, v as f64);
                    }
                }
            }
        }
        let st = &mut self.state;
        // sequence gaps of the autopilot (loss estimate)
        if st.connected
            && f.header.system_id == st.system_id
            && f.header.component_id == st.component_id
        {
            if let Some(prev) = self.last_seq {
                let gap = f.header.sequence.wrapping_sub(prev).wrapping_sub(1);
                if gap < 128 {
                    st.link.lost += gap as u64;
                    self.win_lost += gap as u64;
                }
            }
            self.last_seq = Some(f.header.sequence);
            self.win_rx += 1;
        }
        match msg {
            MavMessage::ATTITUDE(a) => {
                st.roll = a.roll;
                st.pitch = a.pitch;
                st.yaw_ned = a.yaw;
                st.attitude_t = Some(now);
                st.heading_deg = a.yaw.to_degrees().rem_euclid(360.0);
                st.yaw_enu = wrap_pi(std::f64::consts::FRAC_PI_2 - a.yaw as f64) as f32;
            }
            MavMessage::LOCAL_POSITION_NED(p) => {
                st.position_enu = Some([p.y, p.x, -p.z]);
                st.velocity_enu = Some([p.vy, p.vx, -p.vz]);
                st.position_t = now;
            }
            MavMessage::GLOBAL_POSITION_INT(g) => {
                st.lat = Some(g.lat as f64 * 1e-7);
                st.lon = Some(g.lon as f64 * 1e-7);
                st.alt_amsl = Some(g.alt as f32 * 1e-3);
                st.alt_rel = Some(g.relative_alt as f32 * 1e-3);
            }
            MavMessage::SYS_STATUS(s) => {
                if s.voltage_battery != 0 && s.voltage_battery != u16::MAX {
                    st.battery_v = Some(s.voltage_battery as f32 * 1e-3);
                }
                if s.current_battery >= 0 {
                    st.battery_a = Some(s.current_battery as f32 * 1e-2);
                }
                if s.battery_remaining >= 0 {
                    st.battery_pct = Some(s.battery_remaining as f32);
                }
                st.sensors_present = s.onboard_control_sensors_present.bits();
                st.sensors_enabled = s.onboard_control_sensors_enabled.bits();
                st.sensors_health = s.onboard_control_sensors_health.bits();
                st.sys_status_t = now;
            }
            MavMessage::BATTERY_STATUS(b) => {
                if b.battery_remaining >= 0 {
                    st.battery_pct = Some(b.battery_remaining as f32);
                }
            }
            MavMessage::EXTENDED_SYS_STATE(e) => {
                st.landed_state = format!("{:?}", e.landed_state)
                    .trim_start_matches("MAV_LANDED_STATE_")
                    .to_string();
            }
            MavMessage::GPS_RAW_INT(g) => {
                st.gps_fix = Some(g.fix_type as u8);
                st.satellites = Some(g.satellites_visible);
                st.gps_eph = if g.eph == u16::MAX {
                    None
                } else {
                    Some(g.eph as f32 / 100.0)
                };
            }
            MavMessage::HOME_POSITION(h) => st.home_enu = Some([h.y, h.x, -h.z]),
            MavMessage::ESTIMATOR_STATUS(e) => {
                st.estimator = Some(EstimatorInfo {
                    flags: e.flags.bits(),
                    pos_horiz_ratio: e.pos_horiz_ratio,
                    pos_vert_ratio: e.pos_vert_ratio,
                    vel_ratio: e.vel_ratio,
                    mag_ratio: e.mag_ratio,
                    t: now,
                })
            }
            MavMessage::RADIO_STATUS(r) => {
                st.link.radio_rssi = Some(r.rssi);
                st.link.radio_remrssi = Some(r.remrssi);
            }
            MavMessage::STATUSTEXT(s) => {
                let sev = (s.severity as u32).min(7) as u8;
                let text = chars(&s.text[..]);
                if st.status_text.len() >= 200 {
                    st.status_text.pop_front();
                }
                st.status_text.push_back(StatusText {
                    t: unix_now(),
                    severity: sev,
                    severity_name: px4::SEVERITY[sev as usize],
                    text,
                });
                st.status_text_total += 1;
            }
            MavMessage::COMMAND_ACK(a) => {
                let accepted = matches!(
                    a.result,
                    MavResult::MAV_RESULT_ACCEPTED | MavResult::MAV_RESULT_IN_PROGRESS
                );
                let result = format!("{:?}", a.result)
                    .trim_start_matches("MAV_RESULT_")
                    .to_string();
                if st.acks.len() >= 50 {
                    st.acks.pop_front();
                }
                st.acks.push_back(Ack {
                    t: unix_now(),
                    command: cmd_name(a.command),
                    result: result.clone(),
                    accepted,
                });
                self.pending.retain(|p| p.cmd != a.command);
                let lvl = if accepted { Level::Ok } else { Level::Error };
                self.event(lvl, format!("ack {}: {}", cmd_name(a.command), result));
            }
            MavMessage::PARAM_VALUE(p) => {
                let name = chars(&p.param_id[..]);
                let value = if is_int_type(p.param_type) {
                    ParamValue::Int(p.param_value.to_bits() as i32)
                } else {
                    ParamValue::Real(p.param_value)
                };
                st.param_count = Some(p.param_count);
                st.params.insert(
                    name.clone(),
                    Param {
                        value,
                        ptype: p.param_type as u8,
                        index: p.param_index,
                        t: unix_now(),
                    },
                );
                if p.param_index != u16::MAX {
                    self.param_seen.insert(p.param_index);
                }
                self.param_last_rx = now;
                let mut confirmed = None;
                self.pending_params.retain(|q| {
                    if q.name == name {
                        confirmed = Some((q.value, close(q.value, value)));
                        false
                    } else {
                        true
                    }
                });
                if let Some((want, ok)) = confirmed {
                    if ok {
                        self.event(Level::Ok, format!("param {name} = {value} (confirmed)"));
                    } else {
                        self.event(
                            Level::Error,
                            format!("param {name}: wanted {want}, vehicle has {value}"),
                        );
                    }
                }
            }
            MavMessage::TIMESYNC(t) => {
                if t.tc1 == 0 {
                    // request from the vehicle: answer with our clock
                    self.out.push_back(MavMessage::TIMESYNC(TIMESYNC_DATA {
                        tc1: (now * 1e9) as i64,
                        ts1: t.ts1,
                    }));
                } else if let Some(i) = self.timesync_sent.iter().position(|(ts, _)| *ts == t.ts1) {
                    let (_, sent) = self.timesync_sent[i];
                    let rtt = (now - sent) * 1000.0;
                    st.link.rtt_ms = Some(match st.link.rtt_ms {
                        Some(old) => 0.7 * old + 0.3 * rtt,
                        None => rtt,
                    });
                    self.timesync_sent.drain(..=i);
                }
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------ periodic
    /// Advance timers; returns messages to send now.
    pub fn tick(&mut self, now: f64) -> Vec<MavMessage> {
        if now - self.last_hb_sent >= HEARTBEAT_PERIOD {
            self.out.push_back(MavMessage::HEARTBEAT(HEARTBEAT_DATA {
                custom_mode: 0,
                mavtype: MavType::MAV_TYPE_GCS,
                autopilot: MavAutopilot::MAV_AUTOPILOT_INVALID,
                base_mode: MavModeFlag::empty(),
                system_status: MavState::MAV_STATE_ACTIVE,
                mavlink_version: 3,
            }));
            self.last_hb_sent = now;
        }
        // link loss
        if let Some(t) = self.last_hb_rx {
            self.state.link.heartbeat_age = Some(now - t);
            if self.state.connected && now - t > LINK_TIMEOUT {
                self.state.connected = false;
                self.event(
                    Level::Error,
                    format!("MAVLink link lost (no heartbeat for {LINK_TIMEOUT:.0} s)"),
                );
            }
        }
        // stats window
        if now - self.win_t >= 1.0 {
            let dt = (now - self.win_t).max(1e-3);
            // the first window starts at link start (now = 0), so it is a valid window too
            self.state.link.rate_hz = self.win_frames as f64 / dt;
            let tot = self.win_lost + self.win_rx;
            if tot > 0 {
                self.state.link.loss_pct = 100.0 * self.win_lost as f64 / tot as f64;
            }
            self.win_t = now;
            self.win_frames = 0;
            self.win_lost = 0;
            self.win_rx = 0;
        }
        let connected = self.state.connected;
        // virtual sticks
        let active = now - self.sticks_t <= STICK_TIMEOUT;
        self.state.sticks_active = active;
        self.state.sticks = if active {
            self.sticks
        } else {
            [0.0, 0.0, 0.5, 0.0]
        };
        if self.state.sticks_enabled && connected && now - self.last_manual >= MANUAL_PERIOD {
            let [x, y, z, r] = self.state.sticks;
            self.out
                .push_back(MavMessage::MANUAL_CONTROL(MANUAL_CONTROL_DATA {
                    target: self.state.system_id,
                    x: (x * 1000.0).round() as i16,
                    y: (y * 1000.0).round() as i16,
                    z: (z * 1000.0).round() as i16,
                    r: (r * 1000.0).round() as i16,
                    buttons: 0,
                }));
            self.last_manual = now;
        }
        if connected && now - self.last_timesync >= TIMESYNC_PERIOD {
            let ts = (now * 1e9) as i64;
            self.timesync_sent.push_back((ts, now));
            while self.timesync_sent.len() > 10 {
                self.timesync_sent.pop_front();
            }
            self.out
                .push_back(MavMessage::TIMESYNC(TIMESYNC_DATA { tc1: 0, ts1: ts }));
            self.last_timesync = now;
        }
        // command retries
        let mut resend = Vec::new();
        let mut give_up = Vec::new();
        for p in &mut self.pending {
            if now - p.sent_at >= CMD_RETRY {
                if p.tries >= CMD_TRIES {
                    give_up.push(p.note.clone());
                } else {
                    p.tries += 1;
                    p.sent_at = now;
                    resend.push((p.cmd, p.params, p.tries - 1));
                }
            }
        }
        self.pending
            .retain(|p| !(now - p.sent_at >= CMD_RETRY && p.tries >= CMD_TRIES));
        for n in give_up {
            self.event(
                Level::Error,
                format!("no ack for '{n}' after {CMD_TRIES} tries"),
            );
        }
        for (cmd, p, conf) in resend {
            let m = self.command_long_msg(cmd, p, conf as u8);
            self.out.push_back(m);
        }
        // param set retries
        let mut psend = Vec::new();
        for q in &mut self.pending_params {
            if now - q.sent_at >= CMD_RETRY && q.tries < CMD_TRIES {
                q.tries += 1;
                q.sent_at = now;
                psend.push((q.name.clone(), q.value, q.ptype));
            }
        }
        let failed: Vec<String> = self
            .pending_params
            .iter()
            .filter(|q| q.tries >= CMD_TRIES && now - q.sent_at >= CMD_RETRY)
            .map(|q| q.name.clone())
            .collect();
        self.pending_params
            .retain(|q| !(q.tries >= CMD_TRIES && now - q.sent_at >= CMD_RETRY));
        for n in failed {
            self.event(
                Level::Error,
                format!("param {n}: no confirmation from the vehicle"),
            );
        }
        for (n, v, t) in psend {
            let m = self.param_set_msg(&n, v, t);
            self.out.push_back(m);
        }
        // missing parameters after a full download
        if let (Some(_), Some(count)) = (self.param_list_t, self.state.param_count) {
            if now - self.param_last_rx > 1.5
                && (self.param_seen.len() as u16) < count
                && self.param_rounds < 3
            {
                self.param_rounds += 1;
                let missing: Vec<u16> = (0..count)
                    .filter(|i| !self.param_seen.contains(i))
                    .take(64)
                    .collect();
                for i in missing {
                    let m = MavMessage::PARAM_REQUEST_READ(PARAM_REQUEST_READ_DATA {
                        param_index: i as i16,
                        target_system: self.state.system_id,
                        target_component: self.state.component_id,
                        param_id: CharArray::from(""),
                    });
                    self.out.push_back(m);
                }
                self.param_last_rx = now;
            }
        }
        if let Some((t, alt)) = self.takeoff_at {
            if now >= t {
                self.takeoff_at = None;
                self.takeoff(now, alt);
            }
        }
        self.out.drain(..).collect()
    }

    // ------------------------------------------------------------------ commands
    fn command_long_msg(&self, cmd: MavCmd, p: [f32; 7], confirmation: u8) -> MavMessage {
        MavMessage::COMMAND_LONG(COMMAND_LONG_DATA {
            param1: p[0],
            param2: p[1],
            param3: p[2],
            param4: p[3],
            param5: p[4],
            param6: p[5],
            param7: p[6],
            command: cmd,
            target_system: self.state.system_id,
            target_component: self.state.component_id,
            confirmation,
        })
    }

    pub fn command(&mut self, now: f64, cmd: MavCmd, params: &[f32], note: &str) {
        let mut p = [0f32; 7];
        for (i, v) in params.iter().take(7).enumerate() {
            p[i] = *v;
        }
        let m = self.command_long_msg(cmd, p, 0);
        self.out.push_back(m);
        self.pending.retain(|q| q.cmd != cmd);
        self.pending.push(PendingCmd {
            cmd,
            params: p,
            note: note.to_string(),
            sent_at: now,
            tries: 1,
        });
        self.event(Level::Info, note.to_string());
    }

    pub fn arm(&mut self, now: f64) {
        self.command(now, MavCmd::MAV_CMD_COMPONENT_ARM_DISARM, &[1.0], "arm");
    }

    pub fn disarm(&mut self, now: f64, force: bool) {
        let p2 = if force { px4::FORCE_DISARM_MAGIC } else { 0.0 };
        self.command(
            now,
            MavCmd::MAV_CMD_COMPONENT_ARM_DISARM,
            &[0.0, p2],
            if force { "force disarm" } else { "disarm" },
        );
    }

    /// PX4 Takeoff mode; altitude relative to home (None = MIS_TAKEOFF_ALT). Arm first.
    pub fn takeoff(&mut self, now: f64, alt_rel: Option<f32>) {
        let nan = f32::NAN;
        let mut alt = nan;
        if let (Some(a), Some(amsl), Some(rel)) = (alt_rel, self.state.alt_amsl, self.state.alt_rel)
        {
            alt = amsl - rel + a;
        }
        let note = match alt_rel {
            Some(a) => format!("takeoff to {a:.1} m"),
            None => "takeoff to MIS_TAKEOFF_ALT".to_string(),
        };
        self.command(
            now,
            MavCmd::MAV_CMD_NAV_TAKEOFF,
            &[-1.0, 0.0, 0.0, nan, nan, nan, alt],
            &note,
        );
    }

    /// Arm now, take off 0.7 s later (same sequence as the web GCS).
    pub fn arm_takeoff(&mut self, now: f64, alt_rel: Option<f32>) {
        self.arm(now);
        self.takeoff_at = Some((now + 0.7, alt_rel));
    }

    pub fn set_mode(&mut self, now: f64, name: &str) -> Result<(), String> {
        let (a, b, c) =
            px4::set_mode_params(name).ok_or_else(|| format!("unknown PX4 mode {name:?}"))?;
        self.command(
            now,
            MavCmd::MAV_CMD_DO_SET_MODE,
            &[a, b, c],
            &format!("mode -> {name}"),
        );
        Ok(())
    }

    /// Force-disarm, but only when the telemetry shows the vehicle resting on the ground (the Pegasus
    /// X500 keeps PX4's land detector in LANDING, so PX4 never auto-disarms in the sim).
    pub fn touchdown_disarm(&mut self, now: f64) -> Result<(), String> {
        let (Some(h), Some(v)) = (self.state.height(), self.state.velocity_enu) else {
            self.event(Level::Warn, "touchdown disarm refused: no position");
            return Err("no position estimate".into());
        };
        let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if !self.state.resting() {
            self.event(
                Level::Warn,
                "touchdown disarm refused: not resting on the ground",
            );
            return Err(format!(
                "not resting on the ground (height {h:.2} m, |v| {speed:.2} m/s)"
            ));
        }
        self.disarm(now, true);
        Ok(())
    }

    fn param_set_msg(&self, name: &str, value: ParamValue, ptype: MavParamType) -> MavMessage {
        let v = match value {
            ParamValue::Real(x) => x,
            ParamValue::Int(i) => f32::from_bits(i as u32), // PX4: bytewise encoding
        };
        MavMessage::PARAM_SET(PARAM_SET_DATA {
            param_value: v,
            target_system: self.state.system_id,
            target_component: self.state.component_id,
            param_id: CharArray::from(name),
            param_type: ptype,
        })
    }

    /// Write a parameter (type taken from the last PARAM_VALUE, REAL32 if unknown); retried until the
    /// vehicle confirms it with a PARAM_VALUE.
    pub fn set_param(&mut self, now: f64, name: &str, value: f64) {
        let known = self.state.params.get(name).map(|p| p.ptype);
        let ptype = known
            .and_then(|t| num_traits_from_u8(t))
            .unwrap_or(MavParamType::MAV_PARAM_TYPE_REAL32);
        let v = if is_int_type(ptype) {
            ParamValue::Int(value.round() as i32)
        } else {
            ParamValue::Real(value as f32)
        };
        let m = self.param_set_msg(name, v, ptype);
        self.out.push_back(m);
        self.pending_params.retain(|q| q.name != name);
        self.pending_params.push(PendingParamSet {
            name: name.into(),
            value: v,
            ptype,
            sent_at: now,
            tries: 1,
        });
        self.event(Level::Info, format!("param {name} := {v}"));
    }

    pub fn request_param(&mut self, name: &str) {
        let m = MavMessage::PARAM_REQUEST_READ(PARAM_REQUEST_READ_DATA {
            param_index: -1,
            target_system: self.state.system_id,
            target_component: self.state.component_id,
            param_id: CharArray::from(name),
        });
        self.out.push_back(m);
    }

    pub fn request_all_params(&mut self, now: f64) {
        self.param_list_t = Some(now);
        self.param_last_rx = now;
        self.param_seen.clear();
        self.param_rounds = 0;
        self.out
            .push_back(MavMessage::PARAM_REQUEST_LIST(PARAM_REQUEST_LIST_DATA {
                target_system: self.state.system_id,
                target_component: self.state.component_id,
            }));
        self.event(Level::Info, "requesting all parameters");
    }

    pub fn params_progress(&self) -> (usize, Option<u16>) {
        (self.state.params.len(), self.state.param_count)
    }

    pub fn apply_params(&mut self, now: f64, params: &[(String, f32)]) {
        for (k, v) in params {
            self.set_param(now, k, *v as f64);
        }
    }

    /// x forward, y right, r yaw right in [-1, 1]; z thrust in [0, 1] (0.5 = hold altitude in
    /// Position/Altitude mode). Non-finite input -> neutral.
    pub fn set_sticks(&mut self, now: f64, x: f32, y: f32, z: f32, r: f32) {
        let c = |v: f32, lo: f32, hi: f32, neutral: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                neutral
            }
        };
        self.sticks = [
            c(x, -1.0, 1.0, 0.0),
            c(y, -1.0, 1.0, 0.0),
            c(z, 0.0, 1.0, 0.5),
            c(r, -1.0, 1.0, 0.0),
        ];
        self.sticks_t = now;
    }

    pub fn set_sticks_enabled(&mut self, on: bool) {
        if self.state.sticks_enabled != on {
            self.state.sticks_enabled = on;
            self.event(
                Level::Info,
                if on {
                    "virtual sticks ON (MANUAL_CONTROL)"
                } else {
                    "virtual sticks OFF"
                },
            );
        }
    }

    pub fn pending_commands(&self) -> usize {
        self.pending.len()
    }
}

fn close(a: ParamValue, b: ParamValue) -> bool {
    (a.as_f64() - b.as_f64()).abs() <= 1e-4 * (1.0 + a.as_f64().abs())
}

fn num_traits_from_u8(t: u8) -> Option<MavParamType> {
    use MavParamType::*;
    Some(match t {
        1 => MAV_PARAM_TYPE_UINT8,
        2 => MAV_PARAM_TYPE_INT8,
        3 => MAV_PARAM_TYPE_UINT16,
        4 => MAV_PARAM_TYPE_INT16,
        5 => MAV_PARAM_TYPE_UINT32,
        6 => MAV_PARAM_TYPE_INT32,
        7 => MAV_PARAM_TYPE_UINT64,
        8 => MAV_PARAM_TYPE_INT64,
        9 => MAV_PARAM_TYPE_REAL32,
        10 => MAV_PARAM_TYPE_REAL64,
        _ => return None,
    })
}
