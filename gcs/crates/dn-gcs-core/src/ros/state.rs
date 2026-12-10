//! ROS-side state as seen by the GCS (pure; fed by the Zenoh link or by a replay).

use std::collections::BTreeMap;

use serde::Serialize;

use super::cdr::{decode_occupancy_grid, decode_string, Grid};
use super::interface::*;
use crate::util::{Level, Log};

#[derive(Debug, Clone, Default, Serialize)]
pub struct TopicStat {
    pub count: u64,
    pub last_t: f64,
    pub rate_hz: f64,
    pub errors: u64,
    #[serde(skip)]
    win_t: f64,
    #[serde(skip)]
    win_n: u64,
}

#[derive(Debug, Clone)]
pub struct Stamped<T> {
    pub value: T,
    /// GCS monotonic receive time
    pub t: f64,
    pub version: u64,
}

#[derive(Debug, Clone, Default)]
pub struct RosState {
    pub session_open: bool,
    pub session_error: Option<String>,
    pub endpoints: Vec<String>,
    pub autonomy: Option<Stamped<AutonomyStatus>>,
    pub executive: Option<Stamped<ExecutiveStatus>>,
    pub map: Option<Stamped<Grid>>,
    pub coverage: Option<Stamped<Grid>>,
    pub objects: Option<Stamped<ObjectsMsg>>,
    pub topics: BTreeMap<String, TopicStat>,
    pub rtt_ms: Option<f64>,
    pub pings: BTreeMap<u64, f64>,
    pub next_ping: u64,
    pub last_pong_t: f64,
    pub compat_warning: Option<String>,
    pub log: Log,
    versions: u64,
}

/// Status messages older than this count as "not received" (node down or link down).
pub const STALE_S: f64 = 3.0;

impl RosState {
    pub fn new(endpoints: Vec<String>) -> Self {
        Self {
            endpoints,
            log: Log::new(200),
            ..Default::default()
        }
    }

    fn bump(&mut self) -> u64 {
        self.versions += 1;
        self.versions
    }

    /// Feed one message (topic = ROS topic name, payload = CDR bytes).
    pub fn ingest(&mut self, topic: &str, payload: &[u8], now: f64) {
        let ok = self.ingest_inner(topic, payload, now);
        let st = self.topics.entry(topic.to_string()).or_default();
        st.count += 1;
        st.last_t = now;
        st.win_n += 1;
        if now - st.win_t >= 2.0 {
            st.rate_hz = if st.win_t > 0.0 {
                st.win_n as f64 / (now - st.win_t)
            } else {
                0.0
            };
            st.win_t = now;
            st.win_n = 0;
        }
        if let Err(e) = ok {
            st.errors += 1;
            if st.errors <= 3 {
                self.log.push(Level::Error, format!("{topic}: {e}"));
            }
        }
    }

    fn check(&mut self, what: &str, iface: Option<u32>) {
        match compat(iface) {
            IfaceCompat::TooNew(v) => {
                let w = format!(
                    "{what} uses GCS interface v{v}, this GCS supports v{INTERFACE_VERSION}: update the GCS"
                );
                if self.compat_warning.as_ref() != Some(&w) {
                    self.log.push(Level::Error, w.clone());
                    self.compat_warning = Some(w);
                }
            }
            IfaceCompat::Legacy => {
                if self.compat_warning.is_none() {
                    let w = format!("{what} has no interface version (pre-GCS drone code, v0): some panels stay empty");
                    self.log.push(Level::Warn, w.clone());
                    self.compat_warning = Some(w);
                }
            }
            IfaceCompat::Ok => {}
        }
    }

    fn ingest_inner(&mut self, topic: &str, payload: &[u8], now: f64) -> anyhow::Result<()> {
        match topic {
            topics::AUTONOMY_STATUS => {
                let s: AutonomyStatus = serde_json::from_str(&decode_string(payload)?)?;
                self.check("autonomy status", s.iface);
                let version = self.bump();
                self.autonomy = Some(Stamped {
                    value: s,
                    t: now,
                    version,
                });
            }
            topics::EXECUTIVE_STATUS => {
                let s: ExecutiveStatus = serde_json::from_str(&decode_string(payload)?)?;
                self.check("executive status", s.iface);
                let version = self.bump();
                self.executive = Some(Stamped {
                    value: s,
                    t: now,
                    version,
                });
            }
            topics::MAP => {
                let g = decode_occupancy_grid(payload)?;
                let version = self.bump();
                self.map = Some(Stamped {
                    value: g,
                    t: now,
                    version,
                });
            }
            topics::COVERAGE => {
                let g = decode_occupancy_grid(payload)?;
                let version = self.bump();
                self.coverage = Some(Stamped {
                    value: g,
                    t: now,
                    version,
                });
            }
            topics::OBJECTS => {
                let o: ObjectsMsg = serde_json::from_str(&decode_string(payload)?)?;
                let version = self.bump();
                self.objects = Some(Stamped {
                    value: o,
                    t: now,
                    version,
                });
            }
            topics::PONG => {
                let p: Pong = serde_json::from_str(&decode_string(payload)?)?;
                if let Some(sent) = self.pings.remove(&p.id) {
                    let rtt = (now - sent) * 1000.0;
                    self.rtt_ms = Some(self.rtt_ms.map(|o| 0.7 * o + 0.3 * rtt).unwrap_or(rtt));
                    self.last_pong_t = now;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Register an outgoing ping; returns the command JSON to publish.
    pub fn make_ping(&mut self, now: f64, wall: f64) -> String {
        self.next_ping += 1;
        let id = self.next_ping;
        self.pings.insert(id, now);
        while self.pings.len() > 20 {
            let k = *self.pings.keys().next().unwrap();
            self.pings.remove(&k);
        }
        cmd::ping(id, wall)
    }

    pub fn autonomy_fresh(&self, now: f64) -> Option<&AutonomyStatus> {
        self.autonomy
            .as_ref()
            .filter(|s| now - s.t < STALE_S)
            .map(|s| &s.value)
    }

    pub fn executive_fresh(&self, now: f64) -> Option<&ExecutiveStatus> {
        self.executive
            .as_ref()
            .filter(|s| now - s.t < STALE_S)
            .map(|s| &s.value)
    }

    /// The ROS link counts as up when any status topic arrived recently.
    pub fn link_up(&self, now: f64) -> bool {
        self.autonomy_fresh(now).is_some() || self.executive_fresh(now).is_some()
    }

    pub fn age(&self, topic: &str, now: f64) -> Option<f64> {
        self.topics.get(topic).map(|s| now - s.last_t)
    }
}

#[cfg(test)]
mod tests {
    use super::super::cdr::{encode_occupancy_grid, encode_string};
    use super::*;

    #[test]
    fn ingest_status_map_and_ping() {
        let mut s = RosState::new(vec![]);
        assert!(!s.link_up(0.0));
        s.ingest(
            topics::AUTONOMY_STATUS,
            &encode_string(r#"{"iface":1,"behaviour":"hold","avoidance":"vfh"}"#),
            1.0,
        );
        s.ingest(
            topics::EXECUTIVE_STATUS,
            &encode_string(r#"{"iface":1,"mode":"standby","engaged":true}"#),
            1.0,
        );
        assert!(s.link_up(2.0) && !s.link_up(5.0));
        assert_eq!(s.autonomy_fresh(1.5).unwrap().avoidance, "vfh");
        let g = Grid {
            frame_id: "dn_local".into(),
            stamp: 0.0,
            resolution: 0.2,
            width: 2,
            height: 1,
            origin: [0.0; 3],
            data: vec![0, 100],
        };
        s.ingest(topics::MAP, &encode_occupancy_grid(&g), 1.1);
        assert_eq!(s.map.as_ref().unwrap().value.data, vec![0, 100]);
        let c = s.make_ping(2.0, 100.0);
        let id = serde_json::from_str::<serde_json::Value>(&c).unwrap()["id"]
            .as_u64()
            .unwrap();
        s.ingest(
            topics::PONG,
            &encode_string(&format!(
                r#"{{"iface":1,"id":{id},"t":100.0,"node":"dn_autonomy"}}"#
            )),
            2.05,
        );
        assert!((s.rtt_ms.unwrap() - 50.0).abs() < 1e-6);
        // garbage counts as an error, does not panic
        s.ingest(
            topics::AUTONOMY_STATUS,
            b"\x00\x01\x00\x00\x03\x00\x00\x00{x\x00",
            3.0,
        );
        assert_eq!(s.topics[topics::AUTONOMY_STATUS].errors, 1);
        // newer major version -> warning
        s.ingest(
            topics::EXECUTIVE_STATUS,
            &encode_string(r#"{"iface":9,"mode":"x"}"#),
            3.0,
        );
        assert!(s.compat_warning.as_ref().unwrap().contains("v9"));
    }

    #[test]
    fn ingest_objects() {
        let mut s = RosState::new(vec![]);
        // what dn_ros/nodes/autonomy_node.py publishes today (no detector -> empty list)
        s.ingest(
            topics::OBJECTS,
            &encode_string(
                r#"{"iface": 1, "stamp": 1796856047.2, "frame": "dn_local", "objects": []}"#,
            ),
            1.0,
        );
        let o = &s.objects.as_ref().unwrap().value;
        assert_eq!(o.frame, "dn_local");
        assert!(o.objects.is_empty());
        // with hypotheses (dn_demo.autonomy.AutonomyCore.objects format)
        s.ingest(
            topics::OBJECTS,
            &encode_string(
                r#"{"iface": 1, "stamp": 2.0, "frame": "dn_local", "objects": [
                {"id": 3, "class": "teddy_bear", "position": [2.1, 0.4, 0.3], "confidence": 0.82,
                 "confirmed": false, "n_detections": 4},
                {"id": 4, "class": "teddy_bear", "position": [-1.0, 2.5, 0.8], "confidence": 0.97,
                 "confirmed": true, "n_detections": 9}]}"#,
            ),
            2.0,
        );
        let o = &s.objects.as_ref().unwrap();
        assert_eq!(o.t, 2.0);
        let h = &o.value.objects;
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].class_name, "teddy_bear");
        assert_eq!(h[0].position, vec![2.1, 0.4, 0.3]);
        assert!(
            (h[0].confidence - 0.82).abs() < 1e-12 && !h[0].confirmed && h[0].n_detections == 4
        );
        assert!(h[1].confirmed && h[1].id == 4);
        assert_eq!(s.topics[topics::OBJECTS].errors, 0);
    }
}
