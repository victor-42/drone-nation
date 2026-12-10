//! ROS 2 link over Zenoh (pure Rust, no ROS installation on the GCS): subscribes to the interface
//! topics bridged by `zenoh-bridge-ros2dds` and publishes commands. Never flight-critical.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use zenoh::Wait;

use super::cdr::encode_string;
use super::interface::{topics, zenoh_key};
use super::state::RosState;
use crate::util::{unix_now, Level};

pub const SUBSCRIBED: &[&str] = &[
    topics::AUTONOMY_STATUS,
    topics::EXECUTIVE_STATUS,
    topics::MAP,
    topics::COVERAGE,
    topics::OBJECTS,
    topics::PONG,
];

pub use super::RosSink;

type SinkSlot = Arc<Mutex<Option<Box<dyn RosSink>>>>;

#[derive(Clone)]
pub struct RosLink {
    pub state: Arc<Mutex<RosState>>,
    sink: SinkSlot,
    inner: Arc<Mutex<Option<Inner>>>,
    stop: Arc<AtomicBool>,
    t0: Instant,
    prefix: String,
}

struct Inner {
    session: zenoh::Session,
    _subs: Vec<zenoh::pubsub::Subscriber<()>>,
}

impl RosLink {
    /// Start connecting in the background (never blocks the UI; retries until it works).
    pub fn start(endpoints: Vec<String>, prefix: &str) -> Self {
        let link = Self {
            state: Arc::new(Mutex::new(RosState::new(endpoints.clone()))),
            sink: Arc::new(Mutex::new(None)),
            inner: Arc::new(Mutex::new(None)),
            stop: Arc::new(AtomicBool::new(false)),
            t0: Instant::now(),
            prefix: prefix.to_string(),
        };
        let l = link.clone();
        std::thread::Builder::new()
            .name("zenoh".into())
            .spawn(move || l.run(endpoints))
            .expect("spawn zenoh thread");
        link
    }

    pub fn set_sink(&self, sink: Box<dyn RosSink>) {
        *self.sink.lock().unwrap() = Some(sink);
    }

    pub fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    fn open(&self, endpoints: &[String]) -> Result<Inner> {
        let mut cfg = zenoh::Config::default();
        let e = |r: Result<(), Box<dyn std::error::Error + Send + Sync>>| {
            r.map_err(|x| anyhow!("zenoh config: {x}"))
        };
        e(cfg.insert_json5("mode", r#""peer""#))?;
        e(cfg.insert_json5("connect/endpoints", &serde_json::to_string(endpoints)?))?;
        e(cfg.insert_json5("listen/endpoints", "[]"))?;
        e(cfg.insert_json5("scouting/multicast/enabled", "false"))?;
        let session = zenoh::open(cfg)
            .wait()
            .map_err(|x| anyhow!("zenoh open: {x}"))?;
        let mut subs = Vec::new();
        for topic in SUBSCRIBED {
            let key = zenoh_key(&self.prefix, topic);
            let st = self.state.clone();
            let sink = self.sink.clone();
            let t0 = self.t0;
            let sub = session
                .declare_subscriber(key.clone())
                .callback(move |sample| {
                    let bytes = sample.payload().to_bytes();
                    if let Ok(mut s) = st.lock() {
                        s.ingest(topic, &bytes, t0.elapsed().as_secs_f64());
                    }
                    if let Ok(mut k) = sink.lock() {
                        if let Some(k) = k.as_mut() {
                            k.message(topic, &bytes);
                        }
                    }
                })
                .wait()
                .map_err(|x| anyhow!("subscribe {key}: {x}"))?;
            subs.push(sub);
        }
        Ok(Inner {
            session,
            _subs: subs,
        })
    }

    fn run(&self, endpoints: Vec<String>) {
        loop {
            if self.stop.load(Ordering::SeqCst) {
                return;
            }
            match self.open(&endpoints) {
                Ok(inner) => {
                    *self.inner.lock().unwrap() = Some(inner);
                    let mut s = self.state.lock().unwrap();
                    s.session_open = true;
                    s.session_error = None;
                    s.log.push(
                        Level::Info,
                        format!("Zenoh session open, connecting to {endpoints:?}"),
                    );
                    break;
                }
                Err(e) => {
                    let mut s = self.state.lock().unwrap();
                    s.session_error = Some(e.to_string());
                    drop(s);
                    std::thread::sleep(Duration::from_secs(3));
                }
            }
        }
        // ping loop (round trip through the bridge and the autonomy node)
        while !self.stop.load(Ordering::SeqCst) {
            let now = self.now();
            let ping = self.state.lock().unwrap().make_ping(now, unix_now());
            self.put_raw(topics::COMMAND, &ping);
            std::thread::sleep(Duration::from_secs(2));
        }
    }

    fn put_raw(&self, topic: &str, json: &str) -> bool {
        let guard = self.inner.lock().unwrap();
        let Some(inner) = guard.as_ref() else {
            return false;
        };
        inner
            .session
            .put(zenoh_key(&self.prefix, topic), encode_string(json))
            .wait()
            .is_ok()
    }

    /// Publish a command (JSON, see [`super::interface::cmd`]) on /dn/autonomy/command.
    pub fn send_command(&self, json: &str) -> bool {
        let ok = self.put_raw(topics::COMMAND, json);
        let mut s = self.state.lock().unwrap();
        if ok {
            s.log.push(Level::Info, format!("-> {json}"));
        } else {
            s.log
                .push(Level::Error, format!("not sent (no Zenoh session): {json}"));
        }
        ok
    }

    pub fn close(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(inner) = self.inner.lock().unwrap().take() {
            let _ = inner.session.close().wait();
        }
    }
}
