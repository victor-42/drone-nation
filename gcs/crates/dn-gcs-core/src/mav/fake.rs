//! A small fake PX4 (kinematic multicopter + PX4-like MAVLink behaviour) for unit tests, the CLI
//! self-test and UI development without a simulator. Not a flight model: modes, arming, take-off,
//! landing, MANUAL_CONTROL in Position mode, parameters, TIMESYNC and acks behave like PX4 v1.14 as
//! far as the GCS can observe. Offboard is refused unless `offboard_available` is set (on the real
//! system the ROS bridge must stream setpoints first).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use mavlink::common::*;
use mavlink::types::CharArray;
use mavlink::MavHeader;

use super::frame::{serialize, Deframer};
use super::transport::Transport;
use crate::px4;

pub struct FakePx4 {
    pub system_id: u8,
    pub armed: bool,
    pub custom_mode: u32,
    pub pos_ned: [f32; 3],
    pub vel_ned: [f32; 3],
    pub yaw: f32,
    /// tilt (FRD, rad): a multicopter leans into its horizontal motion (forward = nose down,
    /// right = roll right); first-order smoothed, so the navball moves visibly with the fake PX4
    pub roll: f32,
    pub pitch: f32,
    pub landed: bool,
    pub takeoff_target: Option<f32>,
    pub offboard_available: bool,
    pub params: BTreeMap<String, f32>,
    pub manual: Option<(f64, [i16; 4])>,
    pub manual_count: u64,
    pub gcs_heartbeats: u64,
    pub home_amsl: f32,
    out: Vec<MavMessage>,
    last_hb: f64,
    last_tel: f64,
    last_t: Option<f64>,
}

impl Default for FakePx4 {
    fn default() -> Self {
        let mut params = BTreeMap::new();
        for (k, v) in [
            ("MIS_TAKEOFF_ALT", 2.5),
            ("RTL_RETURN_ALT", 60.0),
            ("MPC_VEL_MANUAL", 10.0),
            ("NAV_MC_ALT_RAD", 0.8),
            ("COM_RC_IN_MODE", 1.0),
        ] {
            params.insert(k.to_string(), v);
        }
        Self {
            system_id: 1,
            armed: false,
            custom_mode: px4::encode(px4::MAIN_POSCTL, 0),
            pos_ned: [0.0; 3],
            vel_ned: [0.0; 3],
            yaw: 0.0,
            roll: 0.0,
            pitch: 0.0,
            landed: true,
            takeoff_target: None,
            offboard_available: false,
            params,
            manual: None,
            manual_count: 0,
            gcs_heartbeats: 0,
            home_amsl: 488.0,
            out: Vec::new(),
            last_hb: -1e9,
            last_tel: -1e9,
            last_t: None,
        }
    }
}

impl FakePx4 {
    fn ack(&mut self, cmd: MavCmd, ok: bool) {
        self.out.push(MavMessage::COMMAND_ACK(COMMAND_ACK_DATA {
            command: cmd,
            result: if ok {
                MavResult::MAV_RESULT_ACCEPTED
            } else {
                MavResult::MAV_RESULT_TEMPORARILY_REJECTED
            },
        }));
    }

    pub fn text(&mut self, sev: MavSeverity, t: &str) {
        self.out.push(MavMessage::STATUSTEXT(STATUSTEXT_DATA {
            severity: sev,
            text: CharArray::from(t),
        }));
    }

    fn param_value(&self, name: &str, index: u16) -> MavMessage {
        MavMessage::PARAM_VALUE(PARAM_VALUE_DATA {
            param_value: self.params.get(name).copied().unwrap_or(0.0),
            param_count: self.params.len() as u16,
            param_index: index,
            param_id: CharArray::from(name),
            param_type: MavParamType::MAV_PARAM_TYPE_REAL32,
        })
    }

    pub fn mode(&self) -> String {
        px4::mode_name(self.custom_mode)
    }

    pub fn handle(&mut self, now: f64, msg: &MavMessage) {
        match msg {
            MavMessage::HEARTBEAT(_) => self.gcs_heartbeats += 1,
            MavMessage::COMMAND_LONG(c) => match c.command {
                MavCmd::MAV_CMD_COMPONENT_ARM_DISARM => {
                    if c.param1 > 0.5 {
                        let ok = self.landed || self.armed;
                        if ok && !self.armed {
                            self.armed = true;
                            self.text(MavSeverity::MAV_SEVERITY_INFO, "Armed by external command");
                        }
                        self.ack(c.command, ok);
                    } else {
                        let force = (c.param2 - px4::FORCE_DISARM_MAGIC).abs() < 0.5;
                        let ok = self.landed || force;
                        if ok {
                            self.armed = false;
                            self.text(
                                MavSeverity::MAV_SEVERITY_INFO,
                                "Disarmed by external command",
                            );
                        }
                        self.ack(c.command, ok);
                    }
                }
                MavCmd::MAV_CMD_DO_SET_MODE => {
                    let main = c.param2 as u8;
                    let sub = c.param3 as u8;
                    let ok = main != px4::MAIN_OFFBOARD || self.offboard_available;
                    if ok {
                        self.custom_mode = px4::encode(main, sub);
                        if main == px4::MAIN_AUTO && sub == 2 {
                            self.start_takeoff(f32::NAN);
                        }
                    } else {
                        self.text(
                            MavSeverity::MAV_SEVERITY_CRITICAL,
                            "Switching to OFFBOARD is currently not available",
                        );
                    }
                    self.ack(c.command, ok);
                }
                MavCmd::MAV_CMD_NAV_TAKEOFF => {
                    let ok = self.armed;
                    if ok {
                        self.custom_mode = px4::encode(px4::MAIN_AUTO, 2);
                        self.start_takeoff(c.param7);
                    } else {
                        self.text(
                            MavSeverity::MAV_SEVERITY_CRITICAL,
                            "Takeoff denied! Please disarm and retry",
                        );
                    }
                    self.ack(c.command, ok);
                }
                other => self.ack(other, false),
            },
            MavMessage::MANUAL_CONTROL(m) => {
                self.manual = Some((now, [m.x, m.y, m.z, m.r]));
                self.manual_count += 1;
            }
            MavMessage::PARAM_SET(p) => {
                let name = String::from_utf8_lossy(&p.param_id[..])
                    .trim_end_matches('\0')
                    .to_string();
                self.params.insert(name.clone(), p.param_value);
                let idx = self.params.keys().position(|k| *k == name).unwrap_or(0) as u16;
                let m = self.param_value(&name, idx);
                self.out.push(m);
            }
            MavMessage::PARAM_REQUEST_LIST(_) => {
                let names: Vec<String> = self.params.keys().cloned().collect();
                for (i, n) in names.iter().enumerate() {
                    let m = self.param_value(n, i as u16);
                    self.out.push(m);
                }
            }
            MavMessage::PARAM_REQUEST_READ(p) => {
                let name = String::from_utf8_lossy(&p.param_id[..])
                    .trim_end_matches('\0')
                    .to_string();
                let names: Vec<String> = self.params.keys().cloned().collect();
                let n = if p.param_index >= 0 {
                    names.get(p.param_index as usize).cloned()
                } else {
                    Some(name)
                };
                if let Some(n) = n {
                    let idx = names.iter().position(|k| *k == n).unwrap_or(0) as u16;
                    let m = self.param_value(&n, idx);
                    self.out.push(m);
                }
            }
            MavMessage::TIMESYNC(t) if t.tc1 == 0 => {
                self.out.push(MavMessage::TIMESYNC(TIMESYNC_DATA {
                    tc1: (now * 1e9) as i64 + 1,
                    ts1: t.ts1,
                }));
            }
            _ => {}
        }
    }

    fn start_takeoff(&mut self, alt_amsl: f32) {
        let rel = if alt_amsl.is_finite() {
            alt_amsl - self.home_amsl
        } else {
            self.params.get("MIS_TAKEOFF_ALT").copied().unwrap_or(2.5)
        };
        self.takeoff_target = Some(rel);
        self.landed = false;
    }

    /// Advance the kinematics and return telemetry to send.
    pub fn step(&mut self, now: f64) -> Vec<MavMessage> {
        let dt = self
            .last_t
            .map(|t| (now - t) as f32)
            .unwrap_or(0.0)
            .clamp(0.0, 0.2);
        self.last_t = Some(now);
        let (main, sub) = px4::decode(self.custom_mode);
        let alt = -self.pos_ned[2];
        let mut v = [0f32; 3]; // NED
        let mut yaw_rate = 0.0;
        if self.armed {
            if main == px4::MAIN_AUTO && sub == 2 {
                let tgt = self.takeoff_target.unwrap_or(2.5);
                if alt < tgt - 0.05 {
                    v[2] = -0.8;
                } else {
                    self.custom_mode = px4::encode(px4::MAIN_AUTO, 3); // Hold
                    self.text(MavSeverity::MAV_SEVERITY_INFO, "Takeoff detected");
                }
            } else if main == px4::MAIN_AUTO && sub == 6 {
                v[2] = if alt > 0.02 { 0.5 } else { 0.0 };
                if alt <= 0.02 {
                    self.landed = true; // Pegasus X500: no auto-disarm (stays armed)
                }
            } else if matches!(main, px4::MAIN_POSCTL | px4::MAIN_ALTCTL) && !self.landed {
                if let Some((t, [x, y, z, r])) = self.manual {
                    if now - t < 0.5 {
                        let (fx, fy) = (x as f32 / 1000.0, y as f32 / 1000.0);
                        let vmax = self
                            .params
                            .get("MPC_VEL_MANUAL")
                            .copied()
                            .unwrap_or(10.0)
                            .min(3.0);
                        let (c, s) = (self.yaw.cos(), self.yaw.sin());
                        v[0] = vmax * (fx * c - fy * s);
                        v[1] = vmax * (fx * s + fy * c);
                        v[2] = -(z as f32 / 1000.0 - 0.5) * 2.0;
                        yaw_rate = r as f32 / 1000.0 * 1.5;
                    }
                }
            } else if matches!(main, px4::MAIN_POSCTL | px4::MAIN_ALTCTL) && self.landed {
                if let Some((t, [_, _, z, _])) = self.manual {
                    if now - t < 0.5 && z > 700 {
                        self.landed = false;
                        v[2] = -0.5;
                    }
                }
            }
        }
        self.vel_ned = v;
        for (p, vi) in self.pos_ned.iter_mut().zip(v) {
            *p += vi * dt;
        }
        if self.pos_ned[2] > 0.0 {
            self.pos_ned[2] = 0.0;
        }
        self.yaw = crate::util::wrap_pi((self.yaw + yaw_rate * dt) as f64) as f32;
        {
            // body-frame horizontal velocity -> lean angles (~17 deg at 3 m/s), 0.3 s time constant
            let (c, s) = (self.yaw.cos(), self.yaw.sin());
            let v_fwd = self.vel_ned[0] * c + self.vel_ned[1] * s;
            let v_right = -self.vel_ned[0] * s + self.vel_ned[1] * c;
            let a = (dt / 0.3).clamp(0.0, 1.0);
            self.pitch += ((-0.1 * v_fwd).atan() - self.pitch) * a;
            self.roll += ((0.1 * v_right).atan() - self.roll) * a;
        }
        if now - self.last_hb >= 1.0 {
            self.last_hb = now;
            let mut base = MavModeFlag::MAV_MODE_FLAG_CUSTOM_MODE_ENABLED;
            if self.armed {
                base |= MavModeFlag::MAV_MODE_FLAG_SAFETY_ARMED;
            }
            self.out.push(MavMessage::HEARTBEAT(HEARTBEAT_DATA {
                custom_mode: self.custom_mode,
                mavtype: MavType::MAV_TYPE_QUADROTOR,
                autopilot: MavAutopilot::MAV_AUTOPILOT_PX4,
                base_mode: base,
                system_status: if self.armed {
                    MavState::MAV_STATE_ACTIVE
                } else {
                    MavState::MAV_STATE_STANDBY
                },
                mavlink_version: 3,
            }));
            let healthy =
                MavSysStatusSensor::from_bits_truncate(0x1000_0000 | 0x20_0000 | 0x2F | 0x1_0000);
            self.out.push(MavMessage::SYS_STATUS(SYS_STATUS_DATA {
                onboard_control_sensors_present: healthy,
                onboard_control_sensors_enabled: healthy,
                onboard_control_sensors_health: healthy,
                voltage_battery: 16200,
                current_battery: 1200,
                battery_remaining: 87,
                ..Default::default()
            }));
            self.out
                .push(MavMessage::EXTENDED_SYS_STATE(EXTENDED_SYS_STATE_DATA {
                    vtol_state: MavVtolState::MAV_VTOL_STATE_UNDEFINED,
                    landed_state: if self.landed {
                        MavLandedState::MAV_LANDED_STATE_ON_GROUND
                    } else {
                        MavLandedState::MAV_LANDED_STATE_IN_AIR
                    },
                }));
            self.out
                .push(MavMessage::ESTIMATOR_STATUS(ESTIMATOR_STATUS_DATA {
                    flags: EstimatorStatusFlags::from_bits_truncate(1 | 2 | 4 | 8 | 16 | 32),
                    ..Default::default()
                }));
            self.out.push(MavMessage::GPS_RAW_INT(GPS_RAW_INT_DATA {
                fix_type: GpsFixType::GPS_FIX_TYPE_3D_FIX,
                satellites_visible: 12,
                eph: 90,
                ..Default::default()
            }));
        }
        if now - self.last_tel >= 0.05 {
            self.last_tel = now;
            self.out.push(MavMessage::ATTITUDE(ATTITUDE_DATA {
                roll: self.roll,
                pitch: self.pitch,
                yaw: self.yaw,
                ..Default::default()
            }));
            self.out
                .push(MavMessage::LOCAL_POSITION_NED(LOCAL_POSITION_NED_DATA {
                    x: self.pos_ned[0],
                    y: self.pos_ned[1],
                    z: self.pos_ned[2],
                    vx: self.vel_ned[0],
                    vy: self.vel_ned[1],
                    vz: self.vel_ned[2],
                    ..Default::default()
                }));
            self.out
                .push(MavMessage::GLOBAL_POSITION_INT(GLOBAL_POSITION_INT_DATA {
                    lat: 473_977_420,
                    lon: 85_455_940,
                    alt: ((self.home_amsl - self.pos_ned[2]) * 1000.0) as i32,
                    relative_alt: (-self.pos_ned[2] * 1000.0) as i32,
                    ..Default::default()
                }));
        }
        std::mem::take(&mut self.out)
    }

    /// Serve on a transport until `stop` is set (CLI `fake-px4`, tests).
    pub fn serve(mut self, mut tr: Box<dyn Transport>, stop: Arc<AtomicBool>) -> Self {
        let t0 = Instant::now();
        let mut de = Deframer::new();
        let mut buf = vec![0u8; 65536];
        let mut seq = 0u8;
        while !stop.load(Ordering::SeqCst) {
            let n = tr.recv(&mut buf, Duration::from_millis(5)).unwrap_or(0);
            let now = t0.elapsed().as_secs_f64();
            for f in de.push(&buf[..n]) {
                if let Some(m) = f.msg {
                    self.handle(now, &m);
                }
            }
            for m in self.step(now) {
                let raw = serialize(
                    MavHeader {
                        system_id: self.system_id,
                        component_id: 1,
                        sequence: seq,
                    },
                    &m,
                );
                seq = seq.wrapping_add(1);
                let _ = tr.send(&raw);
            }
        }
        self
    }
}
