//! Session recording and replay.
//!
//! A session directory `<record_dir>/<YYYYmmdd-HHMMSS>_<profile>/` contains
//! * `mavlink.tlog` - every MAVLink frame received and sent (QGroundControl/pymavlink .tlog format),
//! * `ros.jsonl` - every ROS/Zenoh message: `{"t": unix_s, "topic": "/dn/...", "json": {...}}` for JSON
//!   status topics, `{"t", "topic", "cdr_b64": "..."}` for maps (rate-limited to one per 5 s),
//! * `meta.json` - profile, endpoints, GCS version, start time.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::mav::link::FrameSink;
use crate::mav::tlog::{read_tlog, TlogWriter};
use crate::ros::cdr::{decode_string, encode_string};
use crate::ros::interface::topics;
use crate::ros::{RosSink, RosState};
use crate::util::{unix_now, unix_us};

pub const MAP_RECORD_PERIOD_S: f64 = 5.0;

pub fn session_dir(root: &Path, profile: &str) -> PathBuf {
    let secs = unix_now() as i64;
    root.join(format!("{}_{}", fmt_utc(secs), profile))
}

/// YYYYmmdd-HHMMSS (UTC) without a date crate.
pub fn fmt_utc(secs: i64) -> String {
    let days = secs.div_euclid(86400);
    let sod = secs.rem_euclid(86400);
    // civil from days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        sod / 3600,
        (sod / 60) % 60,
        sod % 60
    )
}

pub struct Recorder {
    pub dir: PathBuf,
}

impl Recorder {
    pub fn create(root: &Path, profile: &str, meta: Value) -> Result<Self> {
        let dir = session_dir(root, profile);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let mut m = meta;
        if let Some(o) = m.as_object_mut() {
            o.insert("started".into(), json!(unix_now()));
            o.insert("gcs_version".into(), json!(env!("CARGO_PKG_VERSION")));
            o.insert("format".into(), json!("dn-gcs-recording/1"));
        }
        std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&m)?)?;
        Ok(Self { dir })
    }

    pub fn tlog_sink(&self) -> Result<Box<dyn FrameSink>> {
        Ok(Box::new(TlogWriter::create(
            &self.dir.join("mavlink.tlog"),
        )?))
    }

    pub fn ros_sink(&self) -> Result<RosJsonl> {
        RosJsonl::create(&self.dir.join("ros.jsonl"))
    }
}

/// ros.jsonl writer (also usable as a [`RosSink`]).
pub struct RosJsonl {
    w: BufWriter<File>,
    last_map: BTreeMap<String, f64>,
    pub lines: u64,
    last_flush: Instant,
}

impl RosJsonl {
    pub fn create(path: &Path) -> Result<Self> {
        Ok(Self {
            w: BufWriter::new(File::create(path)?),
            last_map: BTreeMap::new(),
            lines: 0,
            last_flush: Instant::now(),
        })
    }

    pub fn write(&mut self, t: f64, topic: &str, payload: &[u8]) {
        let is_grid = topic == topics::MAP || topic == topics::COVERAGE;
        let line = if is_grid {
            let last = self.last_map.get(topic).copied().unwrap_or(-1e9);
            if t - last < MAP_RECORD_PERIOD_S {
                return;
            }
            self.last_map.insert(topic.to_string(), t);
            json!({"t": t, "topic": topic, "cdr_b64": b64_encode(payload)})
        } else {
            match decode_string(payload)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            {
                Some(v) => json!({"t": t, "topic": topic, "json": v}),
                None => json!({"t": t, "topic": topic, "cdr_b64": b64_encode(payload)}),
            }
        };
        let _ = writeln!(self.w, "{line}");
        self.lines += 1;
        if self.last_flush.elapsed() > Duration::from_secs(1) {
            let _ = self.w.flush();
            self.last_flush = Instant::now();
        }
    }
}

impl RosSink for RosJsonl {
    fn message(&mut self, topic: &str, payload: &[u8]) {
        self.write(unix_now(), topic, payload);
    }
}

impl Drop for RosJsonl {
    fn drop(&mut self) {
        let _ = self.w.flush();
    }
}

/// Shared tlog writer handle (so the recorder can be closed / counted from outside the link thread).
#[derive(Clone)]
pub struct SharedTlog(pub Arc<Mutex<TlogWriter>>);

impl FrameSink for SharedTlog {
    fn frame(&mut self, raw: &[u8], _outgoing: bool) {
        if let Ok(mut w) = self.0.lock() {
            let _ = w.write(unix_us(), raw);
        }
    }
}

// ---------------------------------------------------------------------------------------- replay
#[derive(Debug, Clone)]
pub enum Record {
    Mav(Vec<u8>),
    Ros(String, Vec<u8>),
}

pub struct Recording {
    pub dir: PathBuf,
    pub meta: Value,
    /// (unix seconds, record), sorted by time
    pub records: Vec<(f64, Record)>,
}

impl Recording {
    pub fn load(dir: &Path) -> Result<Self> {
        let meta = std::fs::read_to_string(dir.join("meta.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        let mut records = Vec::new();
        let tl = dir.join("mavlink.tlog");
        if tl.exists() {
            for (t, f) in read_tlog(&tl)? {
                // only what the vehicle sent (our own heartbeats/sticks are not replayed into the GCS)
                if f.header.system_id != 255 || f.header.component_id != 190 {
                    records.push((t as f64 * 1e-6, Record::Mav(f.raw)));
                }
            }
        }
        let rj = dir.join("ros.jsonl");
        if rj.exists() {
            for line in BufReader::new(File::open(&rj)?).lines() {
                let Ok(line) = line else { continue };
                let Ok(v) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                let (Some(t), Some(topic)) = (v["t"].as_f64(), v["topic"].as_str()) else {
                    continue;
                };
                let payload = if let Some(b) = v["cdr_b64"].as_str() {
                    match b64_decode(b) {
                        Some(p) => p,
                        None => continue,
                    }
                } else {
                    encode_string(&v["json"].to_string())
                };
                records.push((t, Record::Ros(topic.to_string(), payload)));
            }
        }
        records.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(Self {
            dir: dir.into(),
            meta,
            records,
        })
    }

    pub fn duration(&self) -> f64 {
        match (self.records.first(), self.records.last()) {
            (Some(a), Some(b)) => b.0 - a.0,
            _ => 0.0,
        }
    }
}

/// Plays a recording in real time (x speed) into a MAVLink byte sink and a [`RosState`].
pub struct Player {
    pub speed: Arc<Mutex<f64>>,
    pub paused: Arc<AtomicBool>,
    pub stop: Arc<AtomicBool>,
    /// position in ms from the start of the recording
    pub pos_ms: Arc<AtomicU64>,
    pub duration: f64,
}

impl Player {
    pub fn start(
        rec: Recording,
        mut mav_out: impl FnMut(&[u8]) + Send + 'static,
        ros: Arc<Mutex<RosState>>,
        ros_clock: impl Fn() -> f64 + Send + 'static,
    ) -> Self {
        let p = Self {
            speed: Arc::new(Mutex::new(1.0)),
            paused: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(AtomicBool::new(false)),
            pos_ms: Arc::new(AtomicU64::new(0)),
            duration: rec.duration(),
        };
        let (speed, paused, stop, pos) = (
            p.speed.clone(),
            p.paused.clone(),
            p.stop.clone(),
            p.pos_ms.clone(),
        );
        std::thread::spawn(move || {
            let Some(t_first) = rec.records.first().map(|r| r.0) else {
                return;
            };
            let mut rec_t = t_first;
            let mut last = Instant::now();
            for (t, r) in rec.records {
                while rec_t < t {
                    if stop.load(Ordering::SeqCst) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                    let dt = last.elapsed().as_secs_f64();
                    last = Instant::now();
                    if !paused.load(Ordering::SeqCst) {
                        rec_t += dt * *speed.lock().unwrap();
                    }
                    pos.store(((rec_t.min(t) - t_first) * 1000.0) as u64, Ordering::SeqCst);
                }
                match r {
                    Record::Mav(raw) => mav_out(&raw),
                    Record::Ros(topic, payload) => {
                        let now = ros_clock();
                        if let Ok(mut s) = ros.lock() {
                            s.ingest(&topic, &payload, now);
                        }
                    }
                }
            }
        });
        p
    }
}

// ---------------------------------------------------------------------------------------- base64
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32);
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 {
            B64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            B64[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

pub fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let mut val = [255u8; 256];
    for (i, c) in B64.iter().enumerate() {
        val[*c as usize] = i as u8;
    }
    let bytes: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for c in bytes.chunks(4) {
        let mut n = 0u32;
        let mut pad = 0;
        for &x in c {
            n <<= 6;
            if x == b'=' {
                pad += 1;
            } else {
                let v = val[x as usize];
                if v == 255 {
                    return None;
                }
                n |= v as u32;
            }
        }
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mav::frame::serialize;
    use crate::ros::cdr::{encode_occupancy_grid, Grid};
    use mavlink::common::*;
    use mavlink::MavHeader;

    #[test]
    fn base64_and_dates() {
        for s in [&b""[..], b"f", b"fo", b"foo", b"foobar", &[0, 255, 128, 7]] {
            assert_eq!(b64_decode(&b64_encode(s)).unwrap(), s);
        }
        assert_eq!(b64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(fmt_utc(0), "19700101-000000");
        assert_eq!(fmt_utc(1_796_856_047), "20261209-224047");
    }

    #[test]
    fn record_and_replay_session() {
        let root = std::env::temp_dir().join(format!("dn_gcs_rec_{}", std::process::id()));
        let rec = Recorder::create(&root, "test", json!({"profile": "test"})).unwrap();
        {
            let mut tl = rec.tlog_sink().unwrap();
            let hb = MavMessage::HEARTBEAT(HEARTBEAT_DATA {
                custom_mode: crate::px4::encode(3, 0),
                mavtype: MavType::MAV_TYPE_QUADROTOR,
                autopilot: MavAutopilot::MAV_AUTOPILOT_PX4,
                base_mode: MavModeFlag::MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                system_status: MavState::MAV_STATE_STANDBY,
                mavlink_version: 3,
            });
            tl.frame(
                &serialize(
                    MavHeader {
                        system_id: 1,
                        component_id: 1,
                        sequence: 0,
                    },
                    &hb,
                ),
                false,
            );
            tl.frame(
                &serialize(
                    MavHeader {
                        system_id: 255,
                        component_id: 190,
                        sequence: 0,
                    },
                    &hb,
                ),
                true,
            );
            let mut rj = rec.ros_sink().unwrap();
            rj.message(
                topics::EXECUTIVE_STATUS,
                &encode_string(r#"{"iface":1,"mode":"standby","engaged":true}"#),
            );
            let g = Grid {
                frame_id: "dn_local".into(),
                stamp: 0.0,
                resolution: 0.4,
                width: 1,
                height: 1,
                origin: [0.0; 3],
                data: vec![100],
            };
            rj.message(topics::MAP, &encode_occupancy_grid(&g));
            rj.message(topics::MAP, &encode_occupancy_grid(&g)); // rate limited
            assert_eq!(rj.lines, 2);
        }
        let r = Recording::load(&rec.dir).unwrap();
        assert_eq!(r.meta["profile"], "test");
        assert_eq!(r.records.len(), 3, "GCS's own frames are not replayed");
        let ros = Arc::new(Mutex::new(RosState::new(vec![])));
        let mav = Arc::new(Mutex::new(Vec::new()));
        let m2 = mav.clone();
        let p = Player::start(
            r,
            move |b| m2.lock().unwrap().push(b.to_vec()),
            ros.clone(),
            || 1.0,
        );
        *p.speed.lock().unwrap() = 100.0;
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(mav.lock().unwrap().len(), 1);
        let s = ros.lock().unwrap();
        assert_eq!(s.executive.as_ref().unwrap().value.mode, "standby");
        assert_eq!(s.map.as_ref().unwrap().value.data, vec![100]);
        std::fs::remove_dir_all(&root).ok();
    }
}
