//! Headless DroneNation GCS: scripted flight checks against PX4 SITL (or the built-in fake PX4), link
//! probes, the fake PX4 itself and .tlog inspection. Uses exactly the same core as the desktop app.
//!
//!   dn-gcs-cli flight --profile sim --out report.json      # scripted flight against the running demo
//!   dn-gcs-cli probe --secs 5                              # one JSON snapshot of all links
//!   dn-gcs-cli --profile sih goto --to 2.78,6.73 --out r.json   # autonomy go-to flight (map click path)
//!   dn-gcs-cli fake-px4 --listen 127.0.0.1:18570           # serve the fake PX4 (UI work without a sim)
//!   dn-gcs-cli tlog-info ~/dn_runs/gcs/recordings/<session>/mavlink.tlog

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use dn_gcs_core::config::Config;
use dn_gcs_core::health;
use dn_gcs_core::mav::fake::FakePx4;
use dn_gcs_core::mav::state::VehicleState;
use dn_gcs_core::mav::transport::Udp;
use dn_gcs_core::mav::LinkCmd;
use dn_gcs_core::ros::interface::{cmd, ExecutiveStatus};
use dn_gcs_core::session::{Session, SessionOptions};
use dn_gcs_core::simctl::SimCtl;
use dn_gcs_core::util::unix_now;
use dn_gcs_core::waypoints::{MissionState, WaypointMission};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(name = "dn-gcs-cli", version, about = "DroneNation GCS (headless)")]
struct Cli {
    /// config file (default: $DN_GCS_CONFIG, ~/.config/dn-gcs/gcs.toml, built-in)
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// profile from the config (sim | real | ...)
    #[arg(long, global = true)]
    profile: Option<String>,
    /// override the MAVLink endpoint, e.g. udpout:127.0.0.1:18570
    #[arg(long, global = true)]
    mavlink: Option<String>,
    /// override the Zenoh endpoint(s); "none" = no ROS link
    #[arg(long, global = true)]
    zenoh: Option<String>,
    /// override the sim control URL; "none" = off
    #[arg(long, global = true)]
    simctl: Option<String>,
    /// do not record this session
    #[arg(long, global = true)]
    no_record: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Connect and print one JSON snapshot of the MAVLink / ROS / sim links after N seconds
    Probe {
        #[arg(long, default_value_t = 5.0)]
        secs: f64,
    },
    /// Scripted flight: takeoff, modes, manual sticks, ROS checks, offboard go-to + take-over, land
    Flight {
        #[arg(long, default_value_t = 1.3)]
        alt: f32,
        /// comma-separated subset of: takeoff,modes,manual,ros,offboard,land
        #[arg(long, default_value = "takeoff,modes,manual,ros,offboard,land")]
        steps: String,
        /// write the JSON report here (default: <record dir>/flight_report.json or stdout only)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Autonomy go-to flight (the same commands as a click / waypoints on the GCS map): take off,
    /// Offboard, fly the waypoint sequence with the autonomy, Position, land; records the MAVLink and the
    /// sim ground-truth trajectories into the report
    Goto {
        /// waypoint x,y (repeat for a sequence; the last one is the target)
        #[arg(long = "to", required = true)]
        to: Vec<String>,
        /// frame of --to: scene (simulator scene = PX4 local + spawn; needs sim control) | local
        #[arg(long, default_value = "scene")]
        frame: String,
        /// avoidance layer selected before flying (module id: vfh, straight_shield, none, policy:...)
        #[arg(long, default_value = "vfh")]
        avoidance: String,
        #[arg(long, default_value_t = 1.3)]
        alt: f32,
        /// max seconds for the whole waypoint sequence
        #[arg(long, default_value_t = 150.0)]
        timeout: f64,
        /// trajectory sample rate (MAVLink position and /simctl/v1/state ground truth)
        #[arg(long, default_value_t = 20.0)]
        rate_hz: f64,
        /// stay in the air at the end (no land)
        #[arg(long)]
        no_land: bool,
        /// fly the points as separate go-tos, one after the other, each sent after the previous arrival
        /// (exactly one map click each: op goto without z) instead of a waypoint mission
        #[arg(long)]
        each: bool,
        /// --each: hover this long at each reached target before the next go-to
        #[arg(long, default_value_t = 3.0)]
        hold_s: f64,
        /// --each: max seconds per target
        #[arg(long, default_value_t = 60.0)]
        leg_timeout: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Serve the built-in fake PX4 on a UDP port (like SITL's GCS port)
    FakePx4 {
        #[arg(long, default_value = "127.0.0.1:18570")]
        listen: String,
        /// accept Offboard (pretend the ROS bridge streams setpoints)
        #[arg(long)]
        offboard: bool,
    },
    /// Summarise a .tlog (message counts per type, duration)
    TlogInfo { file: PathBuf },
}

fn opts(cli: &Cli) -> SessionOptions {
    let none_or = |s: &Option<String>| {
        s.as_ref().map(|v| {
            if v == "none" {
                String::new()
            } else {
                v.clone()
            }
        })
    };
    SessionOptions {
        record: if cli.no_record { Some(false) } else { None },
        replay: None,
        mavlink: cli.mavlink.clone(),
        zenoh: none_or(&cli.zenoh).map(|z| if z.is_empty() { vec![] } else { vec![z] }),
        simctl: none_or(&cli.simctl),
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::FakePx4 { listen, offboard } => {
            let sock = Udp::bind_in(listen)?;
            eprintln!(
                "fake PX4 on udp {listen} (offboard {}) - Ctrl-C to stop",
                if *offboard { "accepted" } else { "refused" }
            );
            let mut px4 = FakePx4::default();
            px4.offboard_available = *offboard;
            px4.serve(Box::new(sock), Arc::new(AtomicBool::new(false)));
            Ok(())
        }
        Cmd::TlogInfo { file } => {
            let recs = dn_gcs_core::mav::tlog::read_tlog(file)?;
            let mut counts: BTreeMap<String, u64> = BTreeMap::new();
            for (_, f) in &recs {
                let name = f
                    .msg
                    .as_ref()
                    .map(|m| mavlink::Message::message_name(m).to_string())
                    .unwrap_or(format!("id{}", f.msg_id));
                *counts
                    .entry(format!("{}:{}", f.header.system_id, name))
                    .or_default() += 1;
            }
            let dur = match (recs.first(), recs.last()) {
                (Some(a), Some(b)) => (b.0 - a.0) as f64 * 1e-6,
                _ => 0.0,
            };
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &json!({"file": file, "frames": recs.len(), "duration_s": dur, "counts": counts})
                )?
            );
            Ok(())
        }
        Cmd::Probe { secs } => {
            let (cfg, src) = Config::load(cli.config.as_deref())?;
            let s = Session::open(cfg, cli.profile.as_deref(), opts(&cli))?;
            std::thread::sleep(Duration::from_secs_f64(*secs));
            println!("{}", serde_json::to_string_pretty(&snapshot(&s, &src))?);
            s.close();
            Ok(())
        }
        Cmd::Goto {
            to,
            frame,
            avoidance,
            alt,
            timeout,
            rate_hz,
            no_land,
            each,
            hold_s,
            leg_timeout,
            out,
        } => {
            let (cfg, _) = Config::load(cli.config.as_deref())?;
            let pts: Vec<[f64; 2]> = to.iter().map(|t| parse_xy(t)).collect::<Result<_>>()?;
            let scene_frame = match frame.as_str() {
                "scene" => true,
                "local" => false,
                f => bail!("--frame must be scene or local, not {f}"),
            };
            let s = Session::open(cfg, cli.profile.as_deref(), opts(&cli))?;
            let traj = TrajRecorder::start(&s, *rate_hz);
            let mut f = Flight::new(&s, *alt);
            f.goto = Some(GotoSpec {
                points: pts.clone(),
                scene_frame,
                avoidance: avoidance.clone(),
                timeout: *timeout,
                each: *each,
                hold_s: *hold_s,
                leg_timeout: *leg_timeout,
            });
            f.no_land = *no_land;
            let mut steps = vec!["takeoff".to_string(), "goto".to_string()];
            if !*no_land {
                steps.push("land".into());
            }
            let ok = f.run(&steps);
            std::thread::sleep(Duration::from_secs(1)); // a little ground truth after touchdown
            let (local, gt) = traj.stop();
            let texts: Vec<String> = s
                .mav
                .snapshot()
                .status_text
                .iter()
                .map(|t| format!("[{}] {}", t.severity_name, t.text))
                .collect();
            let report = json!({"ok": ok, "profile": s.profile_name, "mavlink": s.profile.mavlink, "alt": alt,
                                "frame": frame, "to": pts, "avoidance": avoidance,
                                "steps": f.results, "timeline": f.timeline, "px4_messages": texts,
                                "local": local, "gt": gt,
                                "recording": s.recorder.as_ref().map(|r| r.dir.display().to_string())});
            let path = out
                .clone()
                .or_else(|| s.recorder.as_ref().map(|r| r.dir.join("goto_report.json")));
            if let Some(p) = &path {
                std::fs::write(p, serde_json::to_string(&report)?)?;
                eprintln!("report: {}", p.display());
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({"ok": ok, "steps": f.results}))?
            );
            s.close();
            if !ok {
                bail!("goto flight failed");
            }
            Ok(())
        }
        Cmd::Flight { alt, steps, out } => {
            let (cfg, _) = Config::load(cli.config.as_deref())?;
            let s = Session::open(cfg, cli.profile.as_deref(), opts(&cli))?;
            let steps: Vec<String> = steps.split(',').map(|x| x.trim().to_string()).collect();
            let mut f = Flight::new(&s, *alt);
            let ok = f.run(&steps);
            let report = json!({"ok": ok, "profile": s.profile_name, "mavlink": s.profile.mavlink, "alt": alt,
                                "steps": f.results, "timeline": f.timeline,
                                "recording": s.recorder.as_ref().map(|r| r.dir.display().to_string())});
            let text = serde_json::to_string_pretty(&report)?;
            let path = out.clone().or_else(|| {
                s.recorder
                    .as_ref()
                    .map(|r| r.dir.join("flight_report.json"))
            });
            if let Some(p) = &path {
                std::fs::write(p, &text)?;
                eprintln!("report: {}", p.display());
            }
            println!("{text}");
            s.close();
            if !ok {
                bail!("flight check failed");
            }
            Ok(())
        }
    }
}

fn snapshot(s: &Session, cfg_src: &str) -> Value {
    let v = s.mav.snapshot();
    let now = s.mav.now();
    let checks = health::preflight(&v, now, unix_now());
    let rnow = s.ros_now();
    let ros = s.ros_state.lock().unwrap();
    let auth = health::authority(&v, ros.executive_fresh(rnow), ros.autonomy_fresh(rnow));
    let sim = s.sim.as_ref().map(|c| {
        let st = c.state.lock().unwrap();
        json!({"available": st.available, "error": st.error, "launcher": st.launcher_state(),
               "scene": st.scene.as_ref().map(|f| f.name.clone()), "gt_local": st.gt_local()})
    });
    json!({
        "config": cfg_src, "profile": s.profile_name,
        "mavlink": {"connected": v.connected, "mode": v.mode, "armed": v.armed, "landed": v.landed_state,
                    "position_enu": v.position_enu, "heading_deg": v.heading_deg, "battery_pct": v.battery_pct,
                    "link": v.link, "params": v.params.len(), "status_texts": v.status_text.iter().rev().take(10).map(|t| format!("[{}] {}", t.severity_name, t.text)).collect::<Vec<_>>()},
        "preflight": checks, "authority": auth,
        "ros": {"session_open": ros.session_open, "session_error": ros.session_error, "link_up": ros.link_up(rnow),
                "rtt_ms": ros.rtt_ms, "topics": ros.topics,
                "autonomy": ros.autonomy_fresh(rnow).map(|a| json!({"iface": a.iface, "behaviour": a.behaviour, "avoidance": a.avoidance, "modules": a.modules.len()})),
                "executive": ros.executive_fresh(rnow).map(|e| json!({"iface": e.iface, "mode": e.mode, "engaged": e.engaged, "in_control": e.in_control})),
                "map": ros.map.as_ref().map(|m| json!({"w": m.value.width, "h": m.value.height, "res": m.value.resolution})),
                "coverage": ros.coverage.as_ref().map(|m| json!({"w": m.value.width, "h": m.value.height})),
                "objects": ros.objects.as_ref().map(|o| o.value.objects.len()),
                "compat_warning": ros.compat_warning},
        "sim": sim,
    })
}

fn parse_xy(t: &str) -> Result<[f64; 2]> {
    let v: Vec<f64> = t
        .split(',')
        .map(|x| x.trim().parse::<f64>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("bad point {t:?}: {e}"))?;
    if v.len() != 2 {
        bail!("bad point {t:?}: expected x,y");
    }
    Ok([v[0], v[1]])
}

/// Samples the vehicle position (MAVLink LOCAL_POSITION_NED as ENU) and, with sim control, the simulator
/// ground truth (GET /simctl/v1/state, scene frame) at a fixed rate in background threads.
struct TrajRecorder {
    stop: Arc<AtomicBool>,
    local: Arc<Mutex<Vec<Value>>>,
    gt: Arc<Mutex<Vec<Value>>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl TrajRecorder {
    fn start(s: &Session, rate_hz: f64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let local = Arc::new(Mutex::new(vec![]));
        let gt = Arc::new(Mutex::new(vec![]));
        let dt = Duration::from_secs_f64(1.0 / rate_hz.clamp(1.0, 100.0));
        let mut threads = vec![];
        {
            let (stop, local, mav) = (stop.clone(), local.clone(), s.mav.clone());
            threads.push(std::thread::spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    let v = mav.snapshot();
                    if let Some(p) = v.position_enu {
                        local
                            .lock()
                            .unwrap()
                            .push(json!({"t": unix_now(), "p": p, "yaw": v.yaw_enu,
                            "roll": v.roll, "pitch": v.pitch, "mode": v.mode, "armed": v.armed}));
                    }
                    std::thread::sleep(dt);
                }
            }));
        }
        if !s.profile.simctl.is_empty() {
            let (stop, gt) = (stop.clone(), gt.clone());
            let c = SimCtl::new(&s.profile.simctl);
            threads.push(std::thread::spawn(move || {
                let mut last = f64::NAN;
                while !stop.load(Ordering::SeqCst) {
                    if let Ok(st) = c.get("state") {
                        let g = &st["gt"];
                        let sim_t = g["t"].as_f64().unwrap_or(f64::NAN);
                        if g["p"].is_array() && sim_t != last {
                            last = sim_t;
                            gt.lock()
                                .unwrap()
                                .push(json!({"t": unix_now(), "sim_t": sim_t, "p": g["p"],
                                "q": g["q"], "v": g["v"]}));
                        }
                    }
                    std::thread::sleep(dt);
                }
            }));
        }
        Self {
            stop,
            local,
            gt,
            threads,
        }
    }

    fn stop(self) -> (Vec<Value>, Vec<Value>) {
        self.stop.store(true, Ordering::SeqCst);
        for t in self.threads {
            let _ = t.join();
        }
        let l = std::mem::take(&mut *self.local.lock().unwrap());
        let g = std::mem::take(&mut *self.gt.lock().unwrap());
        (l, g)
    }
}

struct GotoSpec {
    points: Vec<[f64; 2]>,
    scene_frame: bool,
    avoidance: String,
    timeout: f64,
    each: bool,
    hold_s: f64,
    leg_timeout: f64,
}

// ---------------------------------------------------------------------------------------- flight
struct Flight<'a> {
    s: &'a Session,
    alt: f32,
    t0: Instant,
    results: Vec<Value>,
    timeline: Vec<Value>,
    goto: Option<GotoSpec>,
    no_land: bool,
}

impl<'a> Flight<'a> {
    fn new(s: &'a Session, alt: f32) -> Self {
        Self {
            s,
            alt,
            t0: Instant::now(),
            results: vec![],
            timeline: vec![],
            goto: None,
            no_land: false,
        }
    }

    fn t(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    fn v(&self) -> VehicleState {
        self.s.mav.snapshot()
    }

    fn log(&mut self, what: &str) {
        let v = self.v();
        let p = v.position_enu.unwrap_or([f32::NAN; 3]);
        eprintln!(
            "[{:6.1}] {what} | {} {} z={:.2} hdg={:.0}",
            self.t(),
            v.mode,
            if v.armed { "ARMED" } else { "disarmed" },
            p[2],
            v.heading_deg
        );
        self.timeline.push(json!({"t": self.t(), "event": what, "mode": v.mode, "armed": v.armed, "pos": v.position_enu, "heading": v.heading_deg}));
    }

    fn wait(&mut self, secs: f64, mut cond: impl FnMut(&VehicleState) -> bool) -> bool {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < secs {
            if cond(&self.v()) {
                return true;
            }
            self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
            std::thread::sleep(Duration::from_millis(50));
        }
        cond(&self.v())
    }

    fn sticks_for(&self, secs: f64, s: [f32; 4]) {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < secs {
            self.s.mav.set_sticks(s[0], s[1], s[2], s[3]);
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn result(&mut self, step: &str, ok: bool, detail: Value) -> bool {
        eprintln!("==> {step}: {}  {detail}", if ok { "PASS" } else { "FAIL" });
        self.results
            .push(json!({"step": step, "ok": ok, "t": self.t(), "detail": detail}));
        ok
    }

    fn mode(&mut self, m: &str, secs: f64) -> bool {
        self.s.mav.send(LinkCmd::SetMode(m.into()));
        let want = m.to_string();
        self.wait(secs, |v| v.mode == want)
    }

    fn pos(&self) -> [f64; 3] {
        let p = self.v().position_enu.unwrap_or([0.0; 3]);
        [p[0] as f64, p[1] as f64, p[2] as f64]
    }

    /// height above home (m)
    fn h(&self) -> f64 {
        self.v().height().unwrap_or(f32::NAN) as f64
    }

    /// heading (ENU yaw) with the most free space according to the sim floor plan, if any
    fn open_direction(&self) -> Option<(f64, f64)> {
        let sim = self.s.sim.as_ref()?;
        let st = sim.state.lock().unwrap();
        let fp = st.scene.as_ref()?;
        let p = self.pos();
        (0..16)
            .map(|i| {
                let h = i as f64 * std::f64::consts::PI / 8.0;
                // clearance of the whole body: also check +-20 deg
                let c = [-0.35, 0.0, 0.35]
                    .iter()
                    .map(|d| fp.clearance_along([p[0], p[1]], h + d, 1.0, 6.0))
                    .fold(f64::INFINITY, f64::min);
                (h, c)
            })
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }

    fn exec(&self) -> Option<ExecutiveStatus> {
        let now = self.s.ros_now();
        self.s
            .ros_state
            .lock()
            .unwrap()
            .executive_fresh(now)
            .cloned()
    }

    fn run(&mut self, steps: &[String]) -> bool {
        let has = |n: &str| steps.iter().any(|s| s == n);
        self.log("start");
        // connect + ready
        let ok = self.wait(30.0, |v| v.connected);
        if !self.result("connect", ok, json!({"endpoint": self.s.profile.mavlink})) {
            return false;
        }
        let ok = self.wait(90.0, |v| {
            v.position_enu.is_some()
                && v.sensors_health & dn_gcs_core::mav::state::MAV_SYS_STATUS_PREARM_CHECK != 0
        });
        let v = self.v();
        let checks = health::preflight(&v, self.s.mav.now(), unix_now());
        if !self.result("preflight", ok, json!({"checks": checks})) {
            return false;
        }
        // the auto parameter profile is written on connect; give it a moment
        std::thread::sleep(Duration::from_secs(2));
        let mut all = true;
        if has("takeoff") {
            self.log("arm + takeoff");
            self.s.mav.send(LinkCmd::ArmTakeoff(Some(self.alt)));
            let alt = self.alt;
            let ok = self.wait(45.0, |v| {
                v.armed && v.height().map(|h| h > alt - 0.2).unwrap_or(false)
            });
            std::thread::sleep(Duration::from_secs(3));
            let z = self.h();
            let ok = ok && (z - alt as f64).abs() < 0.3;
            all &= self.result(
                "takeoff",
                ok,
                json!({"z": z, "target": alt, "mode": self.v().mode}),
            );
            if !ok {
                self.land();
                return false;
            }
        }
        if has("modes") {
            let mut res = BTreeMap::new();
            for m in ["Position", "Altitude", "Hold", "Position"] {
                let ok = self.mode(m, 8.0);
                self.log(&format!("mode {m}: {ok}"));
                res.insert(m, ok);
                std::thread::sleep(Duration::from_secs(1));
            }
            let z = self.h();
            let ok = res.values().all(|x| *x) && (z - self.alt as f64).abs() < 0.4;
            all &= self.result("modes", ok, json!({"accepted": res, "z": z}));
        }
        if has("manual") {
            all &= self.manual();
        }
        if has("ros") {
            all &= self.ros();
        }
        if has("offboard") {
            all &= self.offboard();
        }
        if has("goto") {
            all &= self.goto_step();
        }
        if has("land") || (has("takeoff") && !self.no_land) {
            all &= self.land();
        }
        self.log("done");
        all
    }

    fn manual(&mut self) -> bool {
        if !self.mode("Position", 8.0) {
            return self.result("manual", false, json!({"error": "Position mode refused"}));
        }
        // turn towards open space (yaw stick), then fly forward a little
        let target = self.open_direction();
        let h0 = self.v().yaw_enu as f64;
        let mut yaw_turned = 0.0;
        if let Some((h, clear)) = target {
            self.log(&format!(
                "open direction {:.0} deg ENU, {clear:.1} m free",
                h.to_degrees()
            ));
            let t = Instant::now();
            while t.elapsed().as_secs_f64() < 15.0 {
                let e = dn_gcs_core::util::wrap_pi(h - self.v().yaw_enu as f64);
                if e.abs() < 0.12 {
                    break;
                }
                // ENU yaw is CCW; stick r is yaw right (CW)
                self.s
                    .mav
                    .set_sticks(0.0, 0.0, 0.5, if e > 0.0 { -0.5 } else { 0.5 });
                std::thread::sleep(Duration::from_millis(50));
            }
            self.sticks_for(1.5, [0.0, 0.0, 0.5, 0.0]);
            yaw_turned = dn_gcs_core::util::wrap_pi(self.v().yaw_enu as f64 - h0)
                .abs()
                .to_degrees();
        } else {
            self.sticks_for(2.0, [0.0, 0.0, 0.5, 0.5]);
            self.sticks_for(1.5, [0.0, 0.0, 0.5, 0.0]);
            yaw_turned = dn_gcs_core::util::wrap_pi(self.v().yaw_enu as f64 - h0)
                .abs()
                .to_degrees()
                .max(yaw_turned);
        }
        let clear = target.map(|t| t.1).unwrap_or(1.5);
        let secs = ((clear - 1.0) / 0.9).clamp(0.5, 2.5);
        let p0 = self.pos();
        self.log(&format!("forward stick 0.6 for {secs:.1} s"));
        self.sticks_for(secs, [0.6, 0.0, 0.5, 0.0]);
        self.sticks_for(2.5, [0.0, 0.0, 0.5, 0.0]);
        let p1 = self.pos();
        let moved = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
        let fwd_dir = self.v().yaw_enu as f64;
        let along = (p1[0] - p0[0]) * fwd_dir.cos() + (p1[1] - p0[1]) * fwd_dir.sin();
        let ok = moved > 0.3
            && along > 0.2
            && (self.h() - self.alt as f64).abs() < 0.4
            && (target.is_none() || yaw_turned >= 0.0);
        self.result("manual", ok, json!({"moved_m": moved, "along_heading_m": along, "yaw_turned_deg": yaw_turned, "height": self.h(), "stick_secs": secs}))
    }

    fn ros(&mut self) -> bool {
        if self.s.profile.zenoh.is_empty() {
            return self.result(
                "ros",
                false,
                json!({"error": "no zenoh endpoint in this profile"}),
            );
        }
        let t = Instant::now();
        let mut up = false;
        while t.elapsed().as_secs_f64() < 20.0 {
            let now = self.s.ros_now();
            let st = self.s.ros_state.lock().unwrap();
            if st.autonomy_fresh(now).is_some()
                && st.executive_fresh(now).is_some()
                && st.map.is_some()
            {
                up = true;
                break;
            }
            drop(st);
            self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
            std::thread::sleep(Duration::from_millis(100));
        }
        let (iface, modules, rtt, map) = {
            let now = self.s.ros_now();
            let st = self.s.ros_state.lock().unwrap();
            let a = st.autonomy_fresh(now);
            (
                a.and_then(|a| a.iface),
                a.map(|a| a.modules.len()).unwrap_or(0),
                st.rtt_ms,
                st.map.as_ref().map(|m| (m.value.width, m.value.height)),
            )
        };
        if !up {
            return self.result(
                "ros",
                false,
                json!({"error": "no autonomy/executive status or map via Zenoh"}),
            );
        }
        // switch the avoidance layer and back
        let mut switched = vec![];
        for id in ["straight_shield", "vfh"] {
            self.s.ros_command(&cmd::set_avoidance(id));
            let t = Instant::now();
            let mut ok = false;
            while t.elapsed().as_secs_f64() < 20.0 {
                let now = self.s.ros_now();
                if self
                    .s
                    .ros_state
                    .lock()
                    .unwrap()
                    .autonomy_fresh(now)
                    .map(|a| a.avoidance == id)
                    .unwrap_or(false)
                {
                    ok = true;
                    break;
                }
                self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
                std::thread::sleep(Duration::from_millis(100));
            }
            self.log(&format!("avoidance -> {id}: {ok}"));
            switched.push(json!({"id": id, "ok": ok}));
        }
        let ok = switched.iter().all(|x| x["ok"] == true);
        self.result("ros", ok, json!({"iface": iface, "modules": modules, "rtt_ms": rtt, "map": map, "switched": switched}))
    }

    fn offboard(&mut self) -> bool {
        if self.s.profile.zenoh.is_empty() {
            return self.result("offboard", false, json!({"error": "needs the ROS link"}));
        }
        self.s.ros_command(&cmd::simple(cmd::ENGAGE));
        self.s.ros_command(&cmd::set_behaviour("hold"));
        std::thread::sleep(Duration::from_secs(2));
        let ok_mode = self.mode("Offboard", 10.0);
        let t = Instant::now();
        let mut exec_mode = String::new();
        while t.elapsed().as_secs_f64() < 6.0 {
            if let Some(e) = self.exec() {
                exec_mode = e.mode.clone();
                if e.mode == "mission" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        self.log(&format!(
            "offboard: mode ok {ok_mode}, executive {exec_mode}"
        ));
        if !ok_mode || exec_mode != "mission" {
            self.mode("Position", 5.0);
            return self.result(
                "offboard",
                false,
                json!({"mode_ok": ok_mode, "executive": exec_mode}),
            );
        }
        // go-to 2 m towards open space (or straight ahead)
        let p0 = self.pos();
        let (h, clear) = self
            .open_direction()
            .unwrap_or((self.v().yaw_enu as f64, 3.0));
        let d = (clear - 1.0).clamp(0.8, 2.5);
        let goal = [p0[0] + d * h.cos(), p0[1] + d * h.sin()];
        self.s.ros_command(&cmd::goto(goal[0], goal[1], None));
        self.log(&format!("goto ({:.2}, {:.2}), {d:.1} m", goal[0], goal[1]));
        let t = Instant::now();
        let mut best = f64::INFINITY;
        while t.elapsed().as_secs_f64() < 30.0 {
            let p = self.pos();
            best = best.min(((p[0] - goal[0]).powi(2) + (p[1] - goal[1]).powi(2)).sqrt());
            if best < 0.45 {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let reached = best < 0.6;
        // pilot take-over: select Position
        let t_take = Instant::now();
        let took = self.mode("Position", 5.0);
        let t_mode = t_take.elapsed().as_secs_f64();
        let mut handed = false;
        while t_take.elapsed().as_secs_f64() < 5.0 {
            if let Some(e) = self.exec() {
                if e.mode == "standby" || e.mode == "manual" {
                    handed = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let t_hand = t_take.elapsed().as_secs_f64();
        self.log(&format!("take-over: mode {took} after {t_mode:.2} s, executive handed over {handed} after {t_hand:.2} s"));
        self.sticks_for(2.0, [0.0, 0.0, 0.5, 0.0]);
        let ok = reached && took && handed;
        self.result("offboard", ok, json!({"goal": goal, "goal_dist_m": d, "closest_m": best, "takeover_mode_s": t_mode, "executive_handover_s": t_hand, "handed_over": handed}))
    }

    /// Autonomy go-to along the waypoints of `self.goto` (sequenced by the core WaypointMission, exactly
    /// like the GCS map), then pilot take-over in Position mode.
    fn goto_step(&mut self) -> bool {
        let Some(spec) = self.goto.take() else {
            return self.result("goto", false, json!({"error": "no goto spec"}));
        };
        if self.s.profile.zenoh.is_empty() {
            return self.result("goto", false, json!({"error": "needs the ROS link"}));
        }
        // ROS link up
        let t = Instant::now();
        let mut up = false;
        while t.elapsed().as_secs_f64() < 30.0 {
            let now = self.s.ros_now();
            let st = self.s.ros_state.lock().unwrap();
            if st.autonomy_fresh(now).is_some() && st.executive_fresh(now).is_some() {
                up = true;
                break;
            }
            drop(st);
            self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
            std::thread::sleep(Duration::from_millis(100));
        }
        if !up {
            return self.result(
                "goto",
                false,
                json!({"error": "no autonomy/executive status via Zenoh"}),
            );
        }
        // frames: scene = PX4 local + spawn (ADR 0001)
        let mut spawn = [0.0, 0.0];
        if spec.scene_frame {
            let sp = self.s.sim.as_ref().and_then(|c| {
                let t = Instant::now();
                while t.elapsed().as_secs_f64() < 10.0 {
                    let st = c.state.lock().unwrap();
                    if let Some(a) = st
                        .state
                        .as_ref()
                        .and_then(|v| v["session"]["spawn"].as_array().cloned())
                    {
                        if a.len() >= 2 {
                            return Some([a[0].as_f64()?, a[1].as_f64()?]);
                        }
                    }
                    drop(st);
                    std::thread::sleep(Duration::from_millis(200));
                }
                None
            });
            match sp {
                Some(s) => spawn = s,
                None => {
                    return self.result(
                        "goto",
                        false,
                        json!({"error": "--frame scene needs the sim spawn from /simctl/v1/state"}),
                    )
                }
            }
        }
        // scene -> PX4 local: p - spawn + home (HOME_POSITION = the take-off spot in the local frame;
        // PX4's EKF origin is not exactly there, see map::home_shift)
        let home = self.v().home_enu;
        let shift = if spec.scene_frame {
            dn_gcs_core::map::home_shift(home)
        } else {
            [0.0, 0.0]
        };
        let local: Vec<[f64; 2]> = spec
            .points
            .iter()
            .map(|p| [p[0] - spawn[0] + shift[0], p[1] - spawn[1] + shift[1]])
            .collect();
        self.log(&format!(
            "frames: spawn {spawn:?}, home {home:?} -> local = scene - spawn + ({:.2}, {:.2})",
            shift[0], shift[1]
        ));
        // avoidance layer
        self.s.ros_command(&cmd::set_avoidance(&spec.avoidance));
        let t = Instant::now();
        let mut av_ok = false;
        while t.elapsed().as_secs_f64() < 30.0 {
            let now = self.s.ros_now();
            if self
                .s
                .ros_state
                .lock()
                .unwrap()
                .autonomy_fresh(now)
                .map(|a| a.avoidance == spec.avoidance && a.loading.is_none())
                .unwrap_or(false)
            {
                av_ok = true;
                break;
            }
            self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
            std::thread::sleep(Duration::from_millis(100));
        }
        self.log(&format!("avoidance -> {}: {av_ok}", spec.avoidance));
        if !av_ok {
            return self.result(
                "goto",
                false,
                json!({"error": format!("avoidance layer {} not active", spec.avoidance)}),
            );
        }
        // hand control to the autonomy: engage (hold setpoints), Offboard, executive MISSION
        self.s.ros_command(&cmd::simple(cmd::ENGAGE));
        self.s.ros_command(&cmd::set_behaviour("hold"));
        std::thread::sleep(Duration::from_secs(2));
        let ok_mode = self.mode("Offboard", 10.0);
        let t = Instant::now();
        let mut exec_mode = String::new();
        while t.elapsed().as_secs_f64() < 8.0 {
            if let Some(e) = self.exec() {
                exec_mode = e.mode.clone();
                if e.mode == "mission" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        self.log(&format!(
            "offboard: mode ok {ok_mode}, executive {exec_mode}"
        ));
        if !ok_mode || exec_mode != "mission" {
            self.mode("Position", 5.0);
            return self.result(
                "goto",
                false,
                json!({"error": "offboard hand-over failed", "mode_ok": ok_mode, "executive": exec_mode}),
            );
        }
        // separate go-tos (one map click each), sent after the previous arrival
        if spec.each {
            let base = json!({"spawn": spawn, "home_enu": home, "home_shift": shift,
                              "waypoints_scene": spec.points, "waypoints_local": local,
                              "avoidance": spec.avoidance, "mode": "each"});
            return self.goto_each(&spec, &local, base);
        }
        // the waypoint mission (core, same as the map)
        let mut m = WaypointMission::new(local.clone());
        m.z = Some(self.alt as f64);
        m.leg_timeout = spec.timeout;
        let t_start = Instant::now();
        let p0 = self.pos();
        let mut n_ev = 0;
        let mut left_offboard = false;
        for c in m.start(unix_now()) {
            self.s.ros_command(&c);
        }
        while t_start.elapsed().as_secs_f64() < spec.timeout {
            let v = self.v();
            let pos = v.position_enu.map(|p| [p[0] as f64, p[1] as f64]);
            let au = {
                let now = self.s.ros_now();
                self.s
                    .ros_state
                    .lock()
                    .unwrap()
                    .autonomy_fresh(now)
                    .cloned()
            };
            for c in m.tick(unix_now(), pos, au.as_ref()) {
                self.s.ros_command(&c);
            }
            while n_ev < m.events.len() {
                let e = m.events[n_ev].1.clone();
                self.log(&e);
                n_ev += 1;
            }
            if !m.is_running() {
                break;
            }
            if v.mode != "Offboard" {
                left_offboard = true;
                self.log(&format!("left Offboard ({}) - abort", v.mode));
                for c in m.stop(unix_now()) {
                    self.s.ros_command(&c);
                }
                break;
            }
            self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
            std::thread::sleep(Duration::from_millis(100));
        }
        if m.is_running() {
            self.log("goto: overall timeout");
            for c in m.stop(unix_now()) {
                self.s.ros_command(&c);
            }
        }
        let fly_s = t_start.elapsed().as_secs_f64();
        let done = m.state == MissionState::Done;
        // settle: the autonomy holds at the goal (hold point = goal); wait until the vehicle is there and
        // slow (it can pass the arrive radius at speed), max 12 s, then the pilot takes over (Position)
        let last = *local.last().unwrap();
        let mut settled_s = 0.0;
        if done {
            let t = Instant::now();
            let mut calm = 0;
            while t.elapsed().as_secs_f64() < 12.0 && calm < 10 {
                let v = self.v();
                let p = v.position_enu.unwrap_or([f32::NAN; 3]);
                let s = v.velocity_enu.unwrap_or([f32::NAN; 3]);
                let d = ((p[0] as f64 - last[0]).powi(2) + (p[1] as f64 - last[1]).powi(2)).sqrt();
                let sp = ((s[0] * s[0] + s[1] * s[1]) as f64).sqrt();
                calm = if d < 0.15 && sp < 0.15 { calm + 1 } else { 0 };
                self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
                std::thread::sleep(Duration::from_millis(100));
            }
            settled_s = t.elapsed().as_secs_f64();
            self.log(&format!("settled at the goal after {settled_s:.1} s"));
        }
        let p1 = self.pos();
        let err = ((p1[0] - last[0]).powi(2) + (p1[1] - last[1]).powi(2)).sqrt();
        let took = self.mode("Position", 5.0);
        self.sticks_for(2.0, [0.0, 0.0, 0.5, 0.0]);
        let ok = done && took && !left_offboard;
        self.result(
            "goto",
            ok,
            json!({"state": m.summary(), "spawn": spawn, "home_enu": home, "home_shift": shift,
                   "waypoints_scene": spec.points,
                   "waypoints_local": local, "avoidance": spec.avoidance, "fly_s": fly_s,
                   "reached_at_s": m.reached_at.iter().map(|t| t - m.events.first().map(|e| e.0).unwrap_or(0.0)).collect::<Vec<_>>(),
                   "start_local": p0, "end_local": p1, "end_error_local_m": err, "settle_s": settled_s,
                   "position_mode_after": took, "events": m.events}),
        )
    }

    /// `--each`: every point is its own autonomy go-to, sent like one map click (`cmd::goto(x, y, None)`
    /// via `Session::ros_command`) after the previous one arrived and hovered `hold_s`. Per target:
    /// send time, autonomy ack (status shows the goal), arrival (PX4 estimate within the autonomy's arrive
    /// radius 0.35 m) and the autonomy's own "reached" (hold at the goal without goal), or give-up /
    /// timeout / left Offboard. A go-to the autonomy does not show after 2 s is re-sent (counted).
    fn goto_each(&mut self, spec: &GotoSpec, local: &[[f64; 2]], mut base: Value) -> bool {
        const ARRIVE: f64 = 0.35;
        let d2 = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        let near = |v: &Option<Vec<f64>>, p: [f64; 2], tol: f64| match v {
            Some(g) if g.len() >= 2 => d2([g[0], g[1]], p) <= tol,
            _ => false,
        };
        let mut targets = vec![];
        let mut all = true;
        for (i, g) in local.iter().enumerate() {
            let g = *g;
            let p0 = self.pos();
            let t_sent = unix_now();
            self.s.ros_command(&cmd::goto(g[0], g[1], None));
            self.log(&format!(
                "target {}: goto ({:.2}, {:.2}) local, {:.2} m",
                i + 1,
                g[0],
                g[1],
                d2([p0[0], p0[1]], g)
            ));
            let (mut t_ack, mut t_arr, mut t_reached) = (None, None, None);
            let mut resends = 0;
            let mut last_send = Instant::now();
            let mut min_d = f64::INFINITY;
            let mut outcome = "timeout";
            let t = Instant::now();
            while t.elapsed().as_secs_f64() < spec.leg_timeout {
                let v = self.v();
                if v.mode != "Offboard" {
                    outcome = "left_offboard";
                    break;
                }
                let now = unix_now();
                let pos = v
                    .position_enu
                    .map(|p| [p[0] as f64, p[1] as f64])
                    .unwrap_or([f64::NAN; 2]);
                let d = d2(pos, g);
                min_d = min_d.min(d);
                if t_arr.is_none() && d <= ARRIVE {
                    t_arr = Some(now);
                }
                let au = {
                    let rn = self.s.ros_now();
                    self.s.ros_state.lock().unwrap().autonomy_fresh(rn).cloned()
                };
                if let Some(a) = &au {
                    // acknowledged: the status shows the goal, or (fast arrival between two status
                    // messages) a status newer than the command holds at the goal
                    let newer = a.stamp.map(|s| s > t_sent).unwrap_or(false);
                    let holds_at_goal =
                        a.goal.is_none() && a.behaviour == "hold" && near(&a.hold_point, g, 0.05);
                    if t_ack.is_none() && (near(&a.goal, g, 0.05) || (newer && holds_at_goal)) {
                        t_ack = Some(now);
                    }
                    if t_ack.is_some() && a.goal.is_none() && a.behaviour == "hold" {
                        if near(&a.hold_point, g, 0.05) {
                            t_reached = Some(now);
                            outcome = "arrived";
                        } else {
                            outcome = "gave_up";
                        }
                        break;
                    }
                }
                if t_ack.is_none() && last_send.elapsed().as_secs_f64() > 3.0 && resends < 3 {
                    self.s.ros_command(&cmd::goto(g[0], g[1], None));
                    resends += 1;
                    last_send = Instant::now();
                    self.log(&format!("target {}: not acknowledged, re-sent", i + 1));
                }
                self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
                std::thread::sleep(Duration::from_millis(50));
            }
            if outcome == "arrived" && t_arr.is_none() {
                // the autonomy saw it inside its radius between our samples
                t_arr = t_reached;
            }
            let ok = outcome == "arrived";
            all &= ok;
            self.log(&format!(
                "target {}: {outcome} after {:.1} s (closest {min_d:.2} m)",
                i + 1,
                unix_now() - t_sent
            ));
            if !ok && outcome != "timeout" && outcome != "gave_up" {
                targets.push(json!({"i": i, "target_local": g, "target_scene": spec.points[i], "t_sent": t_sent,
                    "t_ack": t_ack, "resends": resends, "t_arrived": t_arr, "t_autonomy_reached": t_reached,
                    "outcome": outcome, "start_local": p0, "closest_m": min_d}));
                break;
            }
            if !ok {
                // hold where we are (like the pilot pressing "hold") before the next target
                self.s.ros_command(&cmd::set_behaviour("hold"));
            }
            // hover at the target (the autonomy holds at the goal)
            let t_h = Instant::now();
            while t_h.elapsed().as_secs_f64() < spec.hold_s {
                self.s.mav.set_sticks(0.0, 0.0, 0.5, 0.0);
                std::thread::sleep(Duration::from_millis(50));
            }
            let p1 = self.pos();
            targets.push(json!({"i": i, "target_local": g, "target_scene": spec.points[i], "t_sent": t_sent,
                "t_ack": t_ack, "resends": resends, "t_arrived": t_arr, "t_autonomy_reached": t_reached,
                "outcome": outcome, "start_local": p0, "end_local": p1, "closest_m": min_d,
                "hover_error_local_m": d2([p1[0], p1[1]], g), "t_hover_end": unix_now()}));
        }
        let took = self.mode("Position", 5.0);
        self.sticks_for(2.0, [0.0, 0.0, 0.5, 0.0]);
        let n_ok = targets.iter().filter(|t| t["outcome"] == "arrived").count();
        base["targets"] = json!(targets);
        base["arrived"] = json!(n_ok);
        base["position_mode_after"] = json!(took);
        self.result("goto", all && took, base)
    }

    fn land(&mut self) -> bool {
        self.log("land");
        self.s.mav.send(LinkCmd::Land);
        let landed = self.wait(60.0, |v| v.resting());
        std::thread::sleep(Duration::from_secs(2));
        let mut disarmed = self.wait(3.0, |v| !v.armed);
        let t = Instant::now();
        while !disarmed && t.elapsed().as_secs_f64() < 10.0 {
            // PX4's land detector can stay in LANDING in the sim: force-disarm once resting (GCS-side check)
            self.s.mav.send(LinkCmd::TouchdownDisarm);
            disarmed = self.wait(1.0, |v| !v.armed);
        }
        self.log("landed");
        let z = self.h();
        self.result(
            "land",
            landed && disarmed,
            json!({"landed": landed, "disarmed": disarmed, "z": z}),
        )
    }
}
