//! Client of the sim-only control API (served by the demo supervisor, dn_demo/web/server.py,
//! routes under `/simctl/v1`). The GCS shows the sim panels only while this endpoint answers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use crate::map::FloorPlan;
use crate::util::{Level, Log};

pub const API_VERSION: u64 = 1;

#[derive(Debug, Clone, Default)]
pub struct SimState {
    pub available: bool,
    pub info: Option<Value>,
    pub error: Option<String>,
    /// /simctl/v1/state: launcher (state, procs), session (seed, split, spawn, ready), gt (true pose)
    pub state: Option<Value>,
    pub state_t: f64,
    pub scene: Option<FloorPlan>,
    pub scene_key: String,
    pub runs: Option<Value>,
    pub run_detail: Option<Value>,
    pub reports: Option<Value>,
    pub log_text: Option<(String, String)>,
    pub log: Log,
    pub busy: bool,
}

impl SimState {
    pub fn launcher_state(&self) -> Option<&str> {
        self.state.as_ref()?["launcher"]["state"].as_str()
    }
    /// simulator ground-truth pose in the PX4 local frame (scene frame minus spawn)
    pub fn gt_local(&self) -> Option<[f64; 3]> {
        let s = self.state.as_ref()?;
        let p = s["gt"]["p"].as_array()?;
        let sp = s["session"]["spawn"].as_array();
        let o = |i: usize| {
            sp.and_then(|a| a.get(i))
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0)
        };
        Some([
            p.first()?.as_f64()? - o(0),
            p.get(1)?.as_f64()? - o(1),
            p.get(2)?.as_f64()? - o(2),
        ])
    }
    /// Simulator ground-truth yaw (rad, ENU), from the `gt.q` quaternion (wxyz, see `dn_demo.session.gt_packet`).
    pub fn gt_yaw(&self) -> Option<f64> {
        let q = self.state.as_ref()?["gt"]["q"].as_array()?;
        let (w, x, y, z) = (
            q.first()?.as_f64()?,
            q.get(1)?.as_f64()?,
            q.get(2)?.as_f64()?,
            q.get(3)?.as_f64()?,
        );
        Some((2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z)))
    }
}

#[derive(Clone)]
pub struct SimCtl {
    pub base: String,
    pub state: Arc<Mutex<SimState>>,
    agent: ureq::Agent,
    stop: Arc<AtomicBool>,
}

fn now_s() -> f64 {
    crate::util::unix_now()
}

impl SimCtl {
    pub fn new(base: &str) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_millis(800))
            .timeout(Duration::from_secs(5))
            .build();
        Self {
            base: base.trim_end_matches('/').to_string(),
            state: Arc::new(Mutex::new(SimState {
                log: Log::new(100),
                ..Default::default()
            })),
            agent,
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Start polling /simctl/v1/state (2 Hz) in the background.
    pub fn start(base: &str) -> Self {
        let s = Self::new(base);
        let c = s.clone();
        std::thread::Builder::new()
            .name("simctl".into())
            .spawn(move || c.poll_loop())
            .expect("spawn simctl");
        s
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    fn url(&self, path: &str) -> String {
        format!("{}/simctl/v1/{}", self.base, path.trim_start_matches('/'))
    }

    pub fn get(&self, path: &str) -> Result<Value, String> {
        self.agent
            .get(&self.url(path))
            .call()
            .map_err(|e| e.to_string())?
            .into_json::<Value>()
            .map_err(|e| e.to_string())
    }

    pub fn post(&self, path: &str, body: Value) -> Result<Value, String> {
        match self.agent.post(&self.url(path)).send_json(body) {
            Ok(r) => r.into_json::<Value>().map_err(|e| e.to_string()),
            Err(ureq::Error::Status(code, r)) => {
                let t = r.into_string().unwrap_or_default();
                Err(format!("HTTP {code}: {t}"))
            }
            Err(e) => Err(e.to_string()),
        }
    }

    fn poll_loop(&self) {
        while !self.stop.load(Ordering::SeqCst) {
            self.poll_once();
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    pub fn poll_once(&self) {
        let need_info = self.state.lock().unwrap().info.is_none();
        if need_info {
            match self.get("info") {
                Ok(i) => {
                    let ver = i["version"].as_u64().unwrap_or(0);
                    let mut s = self.state.lock().unwrap();
                    if i["api"] == "dn.simctl" && ver == API_VERSION {
                        s.log.push(
                            Level::Ok,
                            format!("sim control API v{ver} at {}", self.base),
                        );
                        s.info = Some(i);
                    } else {
                        s.error = Some(format!("unsupported sim control API: {i}"));
                        s.available = false;
                        return;
                    }
                }
                Err(e) => {
                    let mut s = self.state.lock().unwrap();
                    s.available = false;
                    s.error = Some(e);
                    return;
                }
            }
        }
        match self.get("state") {
            Ok(st) => {
                let key = format!("{}:{}", st["session"]["session"], st["session"]["ready"]);
                let changed = {
                    let mut s = self.state.lock().unwrap();
                    s.available = true;
                    s.error = None;
                    s.state = Some(st);
                    s.state_t = now_s();
                    s.scene_key != key
                };
                if changed {
                    if let Ok(sc) = self.get("scene") {
                        let fp = FloorPlan::from_scene_json(&sc);
                        let mut s = self.state.lock().unwrap();
                        if let Some(fp) = &fp {
                            s.log
                                .push(Level::Info, format!("scene loaded: {}", fp.name));
                        }
                        s.scene = fp;
                        s.scene_key = key;
                    }
                }
            }
            Err(e) => {
                let mut s = self.state.lock().unwrap();
                if s.available {
                    s.log
                        .push(Level::Warn, format!("sim control unreachable: {e}"));
                }
                s.available = false;
                s.error = Some(e);
                s.info = None;
            }
        }
    }

    /// Run an action in the background and log its result.
    fn spawn_action(
        &self,
        what: String,
        f: impl FnOnce(&SimCtl) -> Result<Value, String> + Send + 'static,
    ) {
        let c = self.clone();
        self.state.lock().unwrap().busy = true;
        std::thread::spawn(move || {
            let r = f(&c);
            let mut s = c.state.lock().unwrap();
            s.busy = false;
            match r {
                Ok(v) if v.get("ok").and_then(|x| x.as_bool()) == Some(false) => {
                    s.log.push(Level::Error, format!("{what}: {}", v["error"]))
                }
                Ok(v) => s.log.push(Level::Ok, format!("{what}: {v}")),
                Err(e) => s.log.push(Level::Error, format!("{what}: {e}")),
            }
        });
    }

    pub fn change_scene(&self, seed: Option<i64>, split: Option<String>) {
        let body = json!({"seed": seed, "split": split});
        self.spawn_action(format!("scene change {body}"), move |c| {
            c.post("scene", body)
        });
    }

    pub fn camera(&self, mode: &str) {
        let body = json!({"mode": mode});
        self.spawn_action(format!("camera {mode}"), move |c| c.post("camera", body));
    }

    pub fn restart_proc(&self, name: &str) {
        let n = name.to_string();
        self.spawn_action(format!("restart {name}"), move |c| {
            c.post(&format!("procs/{n}/restart"), json!({}))
        });
    }

    pub fn shutdown(&self) {
        self.spawn_action("stop demo".into(), |c| c.post("shutdown", json!({})));
    }

    pub fn fetch_log(&self, name: &str) {
        let c = self.clone();
        let n = name.to_string();
        std::thread::spawn(move || {
            let r = c.get(&format!("logs/{n}?n=120"));
            let text = match r {
                Ok(v) => v["text"].as_str().unwrap_or("").to_string(),
                Err(e) => format!("error: {e}"),
            };
            c.state.lock().unwrap().log_text = Some((n, text));
        });
    }

    pub fn fetch_runs(&self) {
        let c = self.clone();
        std::thread::spawn(move || {
            let runs = c.get("runs");
            let reports = c.get("reports");
            let mut s = c.state.lock().unwrap();
            match runs {
                Ok(v) => s.runs = Some(v),
                Err(e) => s.log.push(Level::Error, format!("runs: {e}")),
            }
            if let Ok(v) = reports {
                s.reports = Some(v);
            }
        });
    }

    pub fn fetch_run(&self, task: &str, id: &str) {
        let c = self.clone();
        let path = format!("runs/{task}/{id}");
        std::thread::spawn(move || {
            let r = c.get(&path);
            let mut s = c.state.lock().unwrap();
            match r {
                Ok(v) => s.run_detail = Some(v),
                Err(e) => s.log.push(Level::Error, format!("{path}: {e}")),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    /// Minimal HTTP server answering the sim control routes from a closure.
    fn serve(routes: fn(&str, &str) -> (u16, String)) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { continue };
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                let mut len = 0usize;
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    if h.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; len];
                r.read_exact(&mut body).unwrap();
                let parts: Vec<&str> = line.split_whitespace().collect();
                let (code, text) = routes(parts[0], parts[1]);
                let _ = write!(
                    s,
                    "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                    text.len()
                );
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn gt_yaw_from_quaternion() {
        let of = |yaw: f64| {
            let (w, z) = ((yaw / 2.0).cos(), (yaw / 2.0).sin()); // pure yaw rotation, x = y = 0
            SimState {
                state: Some(serde_json::json!({"gt": {"q": [w, 0.0, 0.0, z]}})),
                ..Default::default()
            }
        };
        for yaw in [0.0, 0.3, std::f64::consts::FRAC_PI_2, -2.5, std::f64::consts::PI - 0.01] {
            assert!((of(yaw).gt_yaw().unwrap() - yaw).abs() < 1e-9, "yaw {yaw}");
        }
        assert!(SimState::default().gt_yaw().is_none());
    }

    #[test]
    fn polls_state_and_scene_and_actions() {
        let base = serve(|m, p| {
            match (m, p) {
            ("GET", "/simctl/v1/info") => (200, r#"{"api":"dn.simctl","version":1}"#.into()),
            ("GET", "/simctl/v1/state") => (
                200,
                r#"{"launcher":{"state":"running","procs":{}},"session":{"session":"a","ready":true,"spawn":[1.0,2.0,0.0]},"gt":{"p":[3.0,2.5,1.3]}}"#.into(),
            ),
            ("GET", "/simctl/v1/scene") => (200, r#"{"seed":3,"split":"train","extent":[0,0,5,5],"walls":[],"furniture":[],"objects":[],"session":{"spawn":[1.0,2.0,0.0]}}"#.into()),
            ("POST", "/simctl/v1/scene") => (200, r#"{"ok":true,"seed":7,"split":"val"}"#.into()),
            _ => (404, r#"{"detail":"nope"}"#.into()),
        }
        });
        let c = SimCtl::new(&base);
        c.poll_once();
        {
            let s = c.state.lock().unwrap();
            assert!(s.available);
            assert_eq!(s.launcher_state(), Some("running"));
            assert_eq!(s.gt_local().unwrap(), [2.0, 0.5, 1.3]);
            assert_eq!(s.scene.as_ref().unwrap().name, "scene seed 3 (train)");
        }
        c.change_scene(Some(7), None);
        std::thread::sleep(Duration::from_millis(300));
        assert!(c
            .state
            .lock()
            .unwrap()
            .log
            .lines
            .iter()
            .any(|l| l.text.contains("\"seed\":7")));
        assert!(c.post("nothing", json!({})).unwrap_err().contains("404"));
        // unreachable endpoint -> not available
        let d = SimCtl::new("http://127.0.0.1:9");
        d.poll_once();
        assert!(!d.state.lock().unwrap().available);
    }
}
