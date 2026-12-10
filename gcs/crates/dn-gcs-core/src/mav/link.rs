//! The MAVLink link: one thread owns the transport and a [`MavCore`]; the UI/CLI talks to it through
//! a cheap cloneable [`MavLink`] handle (shared state behind a mutex + command queue).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::{unbounded, Receiver, Sender};
use mavlink::common::MavMessage;
use mavlink::MavHeader;

use super::core::MavCore;
use super::frame::{serialize, Deframer};
use super::state::VehicleState;
use super::transport::{self, Endpoint, Transport};
use crate::util::Level;

/// Something that wants every raw frame (the .tlog recorder).
pub trait FrameSink: Send {
    fn frame(&mut self, raw: &[u8], outgoing: bool);
}

#[derive(Debug, Clone)]
pub enum LinkCmd {
    Arm,
    Disarm { force: bool },
    Takeoff(Option<f32>),
    ArmTakeoff(Option<f32>),
    Land,
    Return,
    Hold,
    SetMode(String),
    TouchdownDisarm,
    SetParam(String, f64),
    ApplyParams(Vec<(String, f32)>),
    RequestParam(String),
    RequestAllParams,
    SticksEnabled(bool),
    Raw(Box<MavMessage>),
}

struct Shared {
    core: Mutex<MavCore>,
    stop: AtomicBool,
}

#[derive(Clone)]
pub struct MavLink {
    shared: Arc<Shared>,
    tx: Sender<LinkCmd>,
    t0: Instant,
    pub endpoint: String,
}

pub struct LinkThread {
    handle: Option<JoinHandle<()>>,
    shared: Arc<Shared>,
}

impl Drop for LinkThread {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct LinkOptions {
    pub system_id: u8,
    pub component_id: u8,
    pub auto_params: Vec<(String, f32)>,
}

impl Default for LinkOptions {
    fn default() -> Self {
        Self {
            system_id: 255,
            component_id: 190,
            auto_params: Vec::new(),
        }
    }
}

impl MavLink {
    /// Open the endpoint and start the link thread.
    pub fn start(
        endpoint: &str,
        opts: LinkOptions,
        sink: Option<Box<dyn FrameSink>>,
    ) -> Result<(Self, LinkThread)> {
        let ep = Endpoint::parse(endpoint)?;
        let tr = transport::open(&ep)?;
        Ok(Self::start_with(tr, endpoint, opts, sink))
    }

    pub fn start_with(
        tr: Box<dyn Transport>,
        endpoint: &str,
        opts: LinkOptions,
        sink: Option<Box<dyn FrameSink>>,
    ) -> (Self, LinkThread) {
        let shared = Arc::new(Shared {
            core: Mutex::new(MavCore::new(endpoint, opts.auto_params.clone())),
            stop: AtomicBool::new(false),
        });
        let (tx, rx) = unbounded();
        let t0 = Instant::now();
        let sh = shared.clone();
        let handle = std::thread::Builder::new()
            .name("mavlink".into())
            .spawn(move || run(sh, tr, rx, t0, opts, sink))
            .expect("spawn mavlink thread");
        (
            Self {
                shared: shared.clone(),
                tx,
                t0,
                endpoint: endpoint.to_string(),
            },
            LinkThread {
                handle: Some(handle),
                shared,
            },
        )
    }

    pub fn send(&self, c: LinkCmd) {
        let _ = self.tx.send(c);
    }

    pub fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    /// Virtual sticks from the UI (forwarded at 20 Hz as MANUAL_CONTROL while fresh).
    pub fn set_sticks(&self, x: f32, y: f32, z: f32, r: f32) {
        let now = self.now();
        if let Ok(mut c) = self.shared.core.lock() {
            c.set_sticks(now, x, y, z, r);
        }
    }

    /// Run a closure on the current state (keep it short: the link thread waits meanwhile).
    pub fn with_state<R>(&self, f: impl FnOnce(&VehicleState) -> R) -> R {
        let c = self.shared.core.lock().expect("mav core lock");
        f(&c.state)
    }

    pub fn snapshot(&self) -> VehicleState {
        self.with_state(|s| s.clone())
    }

    pub fn event(&self, level: Level, text: &str) {
        if let Ok(mut c) = self.shared.core.lock() {
            c.event(level, text.to_string());
        }
    }
}

fn run(
    shared: Arc<Shared>,
    mut tr: Box<dyn Transport>,
    rx: Receiver<LinkCmd>,
    t0: Instant,
    opts: LinkOptions,
    mut sink: Option<Box<dyn FrameSink>>,
) {
    let mut de = Deframer::new();
    let mut buf = vec![0u8; 65536];
    let mut seq: u8 = 0;
    let header = |seq: u8| MavHeader {
        system_id: opts.system_id,
        component_id: opts.component_id,
        sequence: seq,
    };
    let mut last_err: Option<String> = None;
    {
        let mut c = shared.core.lock().unwrap();
        let d = tr.describe();
        c.event(Level::Info, format!("MAVLink link open: {d}"));
    }
    while !shared.stop.load(Ordering::SeqCst) {
        let n = match tr.recv(&mut buf, Duration::from_millis(5)) {
            Ok(n) => n,
            Err(e) => {
                let s = e.to_string();
                if last_err.as_deref() != Some(&s) {
                    shared
                        .core
                        .lock()
                        .unwrap()
                        .event(Level::Error, format!("transport error: {s}"));
                    last_err = Some(s);
                }
                std::thread::sleep(Duration::from_millis(50));
                0
            }
        };
        let now = t0.elapsed().as_secs_f64();
        let frames = if n > 0 {
            de.push(&buf[..n])
        } else {
            Vec::new()
        };
        let mut outgoing: Vec<MavMessage> = Vec::new();
        {
            let mut c = shared.core.lock().unwrap();
            for f in &frames {
                if let Some(s) = sink.as_mut() {
                    s.frame(&f.raw, false);
                }
                c.handle(now, f);
            }
            c.state.link.bytes_rx = de.bytes;
            c.state.link.crc_errors = de.crc_errors;
            c.state.link.unknown_msgs = de.unknown;
            while let Ok(cmd) = rx.try_recv() {
                apply(&mut c, now, cmd);
            }
            outgoing.extend(c.tick(now));
            c.state.link.frames_tx += outgoing.len() as u64;
            c.state.link.endpoint = tr.describe();
        }
        for m in outgoing {
            let raw = serialize(header(seq), &m);
            seq = seq.wrapping_add(1);
            if let Some(s) = sink.as_mut() {
                s.frame(&raw, true);
            }
            if let Err(e) = tr.send(&raw) {
                let s = e.to_string();
                if last_err.as_deref() != Some(&s) {
                    shared
                        .core
                        .lock()
                        .unwrap()
                        .event(Level::Error, format!("send error: {s}"));
                    last_err = Some(s);
                }
            }
        }
    }
}

pub fn apply(c: &mut MavCore, now: f64, cmd: LinkCmd) {
    match cmd {
        LinkCmd::Arm => c.arm(now),
        LinkCmd::Disarm { force } => c.disarm(now, force),
        LinkCmd::Takeoff(a) => c.takeoff(now, a),
        LinkCmd::ArmTakeoff(a) => c.arm_takeoff(now, a),
        LinkCmd::Land => {
            let _ = c.set_mode(now, "Land");
        }
        LinkCmd::Return => {
            let _ = c.set_mode(now, "Return");
        }
        LinkCmd::Hold => {
            let _ = c.set_mode(now, "Hold");
        }
        LinkCmd::SetMode(m) => {
            if let Err(e) = c.set_mode(now, &m) {
                c.event(Level::Error, e);
            }
        }
        LinkCmd::TouchdownDisarm => {
            let _ = c.touchdown_disarm(now);
        }
        LinkCmd::SetParam(n, v) => c.set_param(now, &n, v),
        LinkCmd::ApplyParams(p) => c.apply_params(now, &p),
        LinkCmd::RequestParam(n) => c.request_param(&n),
        LinkCmd::RequestAllParams => c.request_all_params(now),
        LinkCmd::SticksEnabled(on) => c.set_sticks_enabled(on),
        LinkCmd::Raw(m) => c.out.push_back(*m),
    }
}
