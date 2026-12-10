//! A GCS session: the configured links for one profile (MAVLink, ROS/Zenoh, sim control) plus the
//! recorder - or a replay of a recorded session. Shared by the desktop app and the CLI.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde_json::json;

use crate::config::{Config, Profile};
use crate::map::{FloorPlan, Pose2};
use crate::mav::transport::mem;
use crate::mav::{LinkOptions, LinkThread, MavLink};
use crate::record::{Player, Recorder, Recording};
use crate::ros::RosState;
use crate::simctl::SimCtl;
use crate::util::{expand_home, Level};

#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    pub record: Option<bool>,
    pub replay: Option<PathBuf>,
    /// override the profile's MAVLink endpoint
    pub mavlink: Option<String>,
    /// override zenoh endpoints (empty vec = off)
    pub zenoh: Option<Vec<String>>,
    pub simctl: Option<String>,
}

pub struct Session {
    pub cfg: Config,
    pub profile_name: String,
    pub profile: Profile,
    pub mav: MavLink,
    _mav_thread: LinkThread,
    #[cfg(feature = "zenoh")]
    pub ros: Option<crate::ros::RosLink>,
    pub ros_state: Arc<Mutex<RosState>>,
    pub sim: Option<SimCtl>,
    pub recorder: Option<Recorder>,
    pub player: Option<Player>,
    pub floorplan: Option<FloorPlan>,
}

impl Session {
    pub fn open(cfg: Config, profile: Option<&str>, opts: SessionOptions) -> Result<Self> {
        let (profile_name, mut profile) = cfg.profile(profile)?;
        if let Some(m) = &opts.mavlink {
            profile.mavlink = m.clone();
        }
        if let Some(z) = &opts.zenoh {
            profile.zenoh = z.clone();
        }
        if let Some(s) = &opts.simctl {
            profile.simctl = s.clone();
        }
        let floorplan = if profile.floorplan.is_empty() {
            None
        } else {
            let o = profile.floorplan_origin;
            FloorPlan::from_file(
                &expand_home(&profile.floorplan),
                Pose2 {
                    x: o[0],
                    y: o[1],
                    yaw: o[2],
                },
            )
            .ok()
        };
        if let Some(dir) = &opts.replay {
            return Self::open_replay(cfg, profile_name, profile, dir, floorplan);
        }
        let record = opts.record.unwrap_or(cfg.gcs.record) && !cfg.gcs.record_dir.is_empty();
        let recorder = if record {
            let meta = json!({"profile": profile_name, "mavlink": profile.mavlink, "zenoh": profile.zenoh,
                              "simctl": profile.simctl});
            match Recorder::create(&expand_home(&cfg.gcs.record_dir), &profile_name, meta) {
                Ok(r) => Some(r),
                Err(e) => {
                    log::warn!("recording disabled: {e:#}");
                    None
                }
            }
        } else {
            None
        };
        let sink = recorder.as_ref().and_then(|r| r.tlog_sink().ok());
        let auto = if profile.params_on_connect.is_empty() {
            Vec::new()
        } else {
            cfg.params(&profile.params_on_connect)
        };
        let (mav, thread) = MavLink::start(
            &profile.mavlink,
            LinkOptions {
                system_id: cfg.gcs.system_id,
                component_id: cfg.gcs.component_id,
                auto_params: auto,
            },
            sink,
        )?;
        if let Some(r) = &recorder {
            mav.event(Level::Info, &format!("recording to {}", r.dir.display()));
        }
        #[cfg(feature = "zenoh")]
        let (ros, ros_state) = if profile.zenoh.is_empty() {
            (None, Arc::new(Mutex::new(RosState::new(vec![]))))
        } else {
            let l = crate::ros::RosLink::start(profile.zenoh.clone(), &profile.zenoh_prefix);
            if let Some(r) = &recorder {
                if let Ok(s) = r.ros_sink() {
                    l.set_sink(Box::new(s));
                }
            }
            let st = l.state.clone();
            (Some(l), st)
        };
        #[cfg(not(feature = "zenoh"))]
        let ros_state = Arc::new(Mutex::new(RosState::new(vec![])));
        let sim = (!profile.simctl.is_empty()).then(|| SimCtl::start(&profile.simctl));
        Ok(Self {
            cfg,
            profile_name,
            profile,
            mav,
            _mav_thread: thread,
            #[cfg(feature = "zenoh")]
            ros,
            ros_state,
            sim,
            recorder,
            player: None,
            floorplan,
        })
    }

    fn open_replay(
        cfg: Config,
        profile_name: String,
        profile: Profile,
        dir: &Path,
        floorplan: Option<FloorPlan>,
    ) -> Result<Self> {
        let rec = Recording::load(dir)?;
        let (gcs_side, vehicle_side) = mem::pair();
        let (mav, thread) = MavLink::start_with(
            Box::new(gcs_side),
            &format!("replay:{}", dir.display()),
            LinkOptions::default(),
            None,
        );
        mav.event(
            Level::Info,
            &format!(
                "REPLAY of {} ({:.0} s, {} records)",
                dir.display(),
                rec.duration(),
                rec.records.len()
            ),
        );
        mav.send(crate::mav::LinkCmd::SticksEnabled(false));
        let ros_state = Arc::new(Mutex::new(RosState::new(vec![])));
        let tx = vehicle_side.tx.clone();
        let m2 = mav.clone();
        let player = Player::start(
            rec,
            move |b| {
                let _ = tx.send(b.to_vec());
            },
            ros_state.clone(),
            move || m2.now(),
        );
        Ok(Self {
            cfg,
            profile_name: format!("{profile_name} (replay)"),
            profile,
            mav,
            _mav_thread: thread,
            #[cfg(feature = "zenoh")]
            ros: None,
            ros_state,
            sim: None,
            recorder: None,
            player: Some(player),
            floorplan,
        })
    }

    pub fn is_replay(&self) -> bool {
        self.player.is_some()
    }

    /// Send an autonomy command (JSON) over the ROS link; false if there is no link.
    pub fn ros_command(&self, json: &str) -> bool {
        #[cfg(feature = "zenoh")]
        if let Some(r) = &self.ros {
            return r.send_command(json);
        }
        let _ = json;
        false
    }

    pub fn ros_now(&self) -> f64 {
        #[cfg(feature = "zenoh")]
        if let Some(r) = &self.ros {
            return r.now();
        }
        self.mav.now()
    }

    pub fn close(&self) {
        #[cfg(feature = "zenoh")]
        if let Some(r) = &self.ros {
            r.close();
        }
        if let Some(s) = &self.sim {
            s.stop();
        }
        if let Some(p) = &self.player {
            p.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}
