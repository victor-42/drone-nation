//! MAVLink side of the GCS (flight-critical path, no ROS involved).

pub mod core;
pub mod fake;
pub mod frame;
pub mod link;
pub mod state;
pub mod tlog;
pub mod transport;

pub use link::{LinkCmd, LinkOptions, LinkThread, MavLink};
pub use state::VehicleState;

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use super::core::MavCore;
    use super::fake::FakePx4;
    use super::frame::{serialize, Deframer};
    use super::link::FrameSink;
    use super::*;
    use mavlink::common::*;
    use mavlink::MavHeader;

    /// Drive core <-> fake PX4 in lock-step (no threads, no sockets).
    struct Bench {
        core: MavCore,
        px4: FakePx4,
        t: f64,
    }

    impl Bench {
        fn new(auto: Vec<(String, f32)>) -> Self {
            Self {
                core: MavCore::new("bench", auto),
                px4: FakePx4::default(),
                t: 0.0,
            }
        }
        fn run(&mut self, secs: f64) {
            let end = self.t + secs;
            let mut seq = 0u8;
            while self.t < end {
                self.t += 0.01;
                for m in self.core.tick(self.t) {
                    self.px4.handle(self.t, &m);
                }
                for m in self.px4.step(self.t) {
                    let raw = serialize(
                        MavHeader {
                            system_id: 1,
                            component_id: 1,
                            sequence: seq,
                        },
                        &m,
                    );
                    seq = seq.wrapping_add(1);
                    for f in Deframer::new().push(&raw) {
                        self.core.handle(self.t, &f);
                    }
                }
            }
        }
    }

    #[test]
    fn connect_telemetry_arm_takeoff_land_with_fake_px4() {
        let profile: Vec<(String, f32)> = crate::px4::INDOOR_PROFILE
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect();
        let mut b = Bench::new(profile);
        b.run(1.5);
        let s = &b.core.state;
        assert!(s.connected && s.mode == "Position" && !s.armed);
        assert_eq!(s.landed_state, "ON_GROUND");
        assert!(s.sensors_health & state::MAV_SYS_STATUS_PREARM_CHECK != 0);
        // auto profile written and confirmed
        assert!((b.px4.params["MIS_TAKEOFF_ALT"] - 1.3).abs() < 1e-6);
        assert!((b.px4.params["NAV_MC_ALT_RAD"] - 0.15).abs() < 1e-6);
        assert!(b
            .core
            .state
            .events
            .lines
            .iter()
            .any(|l| l.text.contains("NAV_MC_ALT_RAD = 0.15 (confirmed)")));
        // timesync RTT measured, GCS heartbeats seen by PX4
        assert!(b.core.state.link.rtt_ms.is_some());
        assert!(b.px4.gcs_heartbeats >= 1);
        // arm + take off to 1.3 m (alt AMSL derived from GLOBAL_POSITION_INT)
        b.core.arm_takeoff(b.t, Some(1.3));
        b.run(4.0);
        let s = &b.core.state;
        assert!(s.armed, "armed");
        assert_eq!(s.mode, "Hold");
        let z = s.position_enu.unwrap()[2];
        assert!((z - 1.3).abs() < 0.1, "z {z}");
        assert!(s
            .acks
            .iter()
            .any(|a| a.command == "NAV_TAKEOFF" && a.accepted));
        // Position mode + forward stick moves the vehicle north (heading 0 = north = +y ENU)
        b.core.set_mode(b.t, "Position").unwrap();
        b.run(0.3);
        let y0 = b.core.state.position_enu.unwrap()[1];
        for _ in 0..20 {
            let t = b.t;
            b.core.set_sticks(t, 0.5, 0.0, 0.5, 0.0);
            b.run(0.1);
        }
        let y1 = b.core.state.position_enu.unwrap()[1];
        assert!(y1 - y0 > 1.0, "moved {:.2} m north", y1 - y0);
        // fake PX4 leans into the motion: nose down (FRD pitch < 0), no roll; navball attitude set
        let s = &b.core.state;
        assert!(
            s.pitch < -0.03 && s.roll.abs() < 0.01,
            "{} {}",
            s.pitch,
            s.roll
        );
        let att = s.attitude().expect("attitude received");
        assert!((att.pitch - s.pitch as f64).abs() < 1e-6);
        // prograde (flying north, heading N) is at the centre-x, above the nose-down centre
        let pg =
            crate::navball::prograde_from_enu_velocity(s.velocity_enu.unwrap().map(|x| x as f64))
                .unwrap();
        let p = att.project_ned(pg);
        assert!(p.x.abs() < 0.05 && p.y > 0.05, "{p:?}");
        // sticks time out to neutral
        b.run(1.0);
        assert_eq!(b.core.state.sticks, [0.0, 0.0, 0.5, 0.0]);
        assert!(!b.core.state.sticks_active);
        // Offboard refused by PX4 (no setpoints): rejected ack + status text arrive
        b.core.set_mode(b.t, "Offboard").unwrap();
        b.run(0.2);
        assert!(b
            .core
            .state
            .acks
            .back()
            .map(|a| !a.accepted)
            .unwrap_or(false));
        assert!(b
            .core
            .state
            .status_text
            .iter()
            .any(|t| t.text.contains("OFFBOARD")));
        // touchdown disarm refused in the air, land, then allowed
        assert!(b.core.touchdown_disarm(b.t).is_err());
        b.core.set_mode(b.t, "Land").unwrap();
        b.run(5.0);
        assert!(b.core.state.armed, "Pegasus-like: no auto disarm");
        b.core.touchdown_disarm(b.t).unwrap();
        b.run(1.2);
        assert!(!b.core.state.armed);
    }

    #[test]
    fn commands_are_retried_until_acked_and_link_loss_detected() {
        let mut core = MavCore::new("x", vec![]);
        let mut px4 = FakePx4::default();
        let mut t = 0.0;
        // connect
        for m in px4.step(t) {
            let raw = serialize(
                MavHeader {
                    system_id: 1,
                    component_id: 1,
                    sequence: 0,
                },
                &m,
            );
            for f in Deframer::new().push(&raw) {
                core.handle(t, &f);
            }
        }
        assert!(core.state.connected);
        core.arm(t);
        let first: Vec<_> = core
            .tick(t)
            .into_iter()
            .filter(|m| matches!(m, MavMessage::COMMAND_LONG(_)))
            .collect();
        assert_eq!(first.len(), 1);
        // no ack: resent twice with confirmation 1, 2, then given up
        let mut confs = vec![];
        for _ in 0..40 {
            t += 0.1;
            for m in core.tick(t) {
                if let MavMessage::COMMAND_LONG(c) = m {
                    confs.push(c.confirmation);
                }
            }
        }
        assert_eq!(confs, vec![1, 2]);
        assert!(core
            .state
            .events
            .lines
            .iter()
            .any(|l| l.text.contains("no ack for 'arm'")));
        assert!(!core.state.connected, "no heartbeat for > 3 s");
        assert_eq!(core.pending_commands(), 0);
    }

    #[test]
    fn int_params_use_px4_bytewise_encoding() {
        let mut core = MavCore::new("x", vec![]);
        let raw = serialize(
            MavHeader {
                system_id: 1,
                component_id: 1,
                sequence: 0,
            },
            &MavMessage::PARAM_VALUE(PARAM_VALUE_DATA {
                param_value: f32::from_bits(3),
                param_count: 1,
                param_index: 0,
                param_id: "COM_RC_IN_MODE".into(),
                param_type: MavParamType::MAV_PARAM_TYPE_INT32,
            }),
        );
        for f in Deframer::new().push(&raw) {
            core.handle(0.0, &f);
        }
        assert_eq!(core.state.param("COM_RC_IN_MODE"), Some(3.0));
        core.set_param(0.0, "COM_RC_IN_MODE", 1.0);
        let out = core.tick(0.0);
        let ps = out
            .iter()
            .find_map(|m| {
                if let MavMessage::PARAM_SET(p) = m {
                    Some(p.clone())
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(ps.param_type, MavParamType::MAV_PARAM_TYPE_INT32);
        assert_eq!(ps.param_value.to_bits(), 1);
    }

    struct VecSink(Arc<Mutex<Vec<(bool, usize)>>>);
    impl FrameSink for VecSink {
        fn frame(&mut self, raw: &[u8], outgoing: bool) {
            self.0.lock().unwrap().push((outgoing, raw.len()));
        }
    }

    #[test]
    fn link_thread_over_udp_against_fake_px4() {
        // fake PX4 listens like SITL's GCS port; the GCS uses udpout like the sim profile
        let px4_sock = transport::Udp::bind_in("127.0.0.1:0").unwrap();
        let port = px4_sock.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let px4 = std::thread::spawn(move || FakePx4::default().serve(Box::new(px4_sock), st));
        let frames = Arc::new(Mutex::new(Vec::new()));
        let (link, thread) = MavLink::start(
            &format!("udpout:127.0.0.1:{port}"),
            LinkOptions::default(),
            Some(Box::new(VecSink(frames.clone()))),
        )
        .unwrap();
        let t0 = Instant::now();
        while !link.with_state(|s| s.connected) && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(link.with_state(|s| s.connected));
        link.send(LinkCmd::ArmTakeoff(Some(1.0)));
        let t0 = Instant::now();
        while link.with_state(|s| s.position_enu.map(|p| p[2]).unwrap_or(0.0)) < 0.9
            && t0.elapsed() < Duration::from_secs(8)
        {
            link.set_sticks(0.0, 0.0, 0.5, 0.0);
            std::thread::sleep(Duration::from_millis(50));
        }
        let s = link.snapshot();
        assert!(
            s.armed && s.position_enu.unwrap()[2] > 0.9,
            "{:?}",
            s.position_enu
        );
        assert!(s.link.rate_hz > 10.0);
        assert!(s.inspector.contains_key("ATTITUDE"));
        drop(thread);
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let px4 = px4.join().unwrap();
        assert!(px4.manual_count > 10, "MANUAL_CONTROL streamed");
        let fr = frames.lock().unwrap();
        assert!(fr.iter().any(|(o, _)| *o) && fr.iter().any(|(o, _)| !*o));
    }
}
