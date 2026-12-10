//! GCS configuration (TOML): link endpoints per profile ("sim" now, "real" later - the only
//! difference between flying the simulator and the drone), parameter profiles, recording, map.
//!
//! Lookup order: `--config <file>`, `$DN_GCS_CONFIG`, `~/.config/dn-gcs/gcs.toml`, built-in default
//! (`gcs/config/gcs.toml` compiled into the binary).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

pub const DEFAULT_TOML: &str = include_str!("../../../config/gcs.toml");

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub gcs: GcsSection,
    /// default profile name when none is given on the command line
    #[serde(default = "default_profile")]
    pub default_profile: String,
    pub profiles: BTreeMap<String, Profile>,
    #[serde(default)]
    pub param_profiles: BTreeMap<String, BTreeMap<String, f32>>,
}

fn default_profile() -> String {
    "sim".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GcsSection {
    /// session recordings (MAVLink .tlog + ROS/Zenoh status jsonl); empty = off
    #[serde(default = "default_record_dir")]
    pub record_dir: String,
    #[serde(default = "yes")]
    pub record: bool,
    /// play a sound on new warnings/errors
    #[serde(default)]
    pub sound: bool,
    #[serde(default = "default_sysid")]
    pub system_id: u8,
    #[serde(default = "default_compid")]
    pub component_id: u8,
    /// take-off altitude offered in the UI (m above home)
    #[serde(default = "default_tko")]
    pub takeoff_alt: f32,
}

fn default_record_dir() -> String {
    "~/dn_runs/gcs/recordings".into()
}
fn yes() -> bool {
    true
}
fn default_sysid() -> u8 {
    255
}
fn default_compid() -> u8 {
    190
}
fn default_tko() -> f32 {
    1.3
}

impl Default for GcsSection {
    fn default() -> Self {
        Self {
            record_dir: default_record_dir(),
            record: true,
            sound: false,
            system_id: 255,
            component_id: 190,
            takeoff_alt: 1.3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)]
    pub description: String,
    /// MAVLink endpoint: `udpout:host:port` (we talk first, e.g. PX4 SITL instance 0 GCS port 18570),
    /// `udpin:addr:port` (listen, reply to the last sender, e.g. a WiFi/telemetry bridge sending to
    /// 14550), `tcpout:host:port`, `serial:/dev/ttyUSB0:57600`.
    pub mavlink: String,
    /// Zenoh endpoints of the zenoh-bridge-ros2dds on the vehicle/sim (e.g. `tcp/127.0.0.1:7447`);
    /// empty = ROS link off.
    #[serde(default)]
    pub zenoh: Vec<String>,
    /// optional key prefix if the bridge runs with a namespace (`-n /drone1` -> "drone1")
    #[serde(default)]
    pub zenoh_prefix: String,
    /// sim control API base URL (demo supervisor), empty = no sim panels
    #[serde(default)]
    pub simctl: String,
    /// parameter profile written on every (re)connect (PX4 SITL under Pegasus starts without saved
    /// parameters); empty = none
    #[serde(default)]
    pub params_on_connect: String,
    /// floor plan for the map (JSON, see docs/GCS.md) when there is no simulator scene
    #[serde(default)]
    pub floorplan: String,
    /// pose of the floor plan origin in the PX4 local ENU frame: [x, y, yaw_rad]
    #[serde(default)]
    pub floorplan_origin: [f64; 3],
}

impl Config {
    pub fn parse(text: &str) -> Result<Self> {
        let cfg: Config = toml::from_str(text).context("parsing GCS config")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn builtin() -> Self {
        Self::parse(DEFAULT_TOML).expect("built-in config is valid")
    }

    /// Load with the documented lookup order; returns the config and where it came from.
    pub fn load(explicit: Option<&Path>) -> Result<(Self, String)> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = explicit {
            let text =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            return Ok((Self::parse(&text)?, p.display().to_string()));
        }
        if let Ok(p) = std::env::var("DN_GCS_CONFIG") {
            candidates.push(PathBuf::from(p));
        }
        candidates.push(crate::util::expand_home("~/.config/dn-gcs/gcs.toml"));
        for p in candidates {
            if p.exists() {
                let text = std::fs::read_to_string(&p)
                    .with_context(|| format!("reading {}", p.display()))?;
                return Ok((Self::parse(&text)?, p.display().to_string()));
            }
        }
        Ok((Self::builtin(), "built-in default".into()))
    }

    pub fn validate(&self) -> Result<()> {
        if !self.profiles.contains_key(&self.default_profile) {
            return Err(anyhow!(
                "default_profile {:?} is not defined",
                self.default_profile
            ));
        }
        for (name, p) in &self.profiles {
            crate::mav::transport::Endpoint::parse(&p.mavlink)
                .with_context(|| format!("profile {name}: mavlink endpoint"))?;
            if !p.params_on_connect.is_empty()
                && !self.param_profiles.contains_key(&p.params_on_connect)
            {
                return Err(anyhow!(
                    "profile {name}: unknown param profile {:?}",
                    p.params_on_connect
                ));
            }
        }
        Ok(())
    }

    pub fn profile(&self, name: Option<&str>) -> Result<(String, Profile)> {
        let n = name.unwrap_or(&self.default_profile).to_string();
        let p = self.profiles.get(&n).cloned().ok_or_else(|| {
            anyhow!(
                "unknown profile {n:?}; known: {:?}",
                self.profiles.keys().collect::<Vec<_>>()
            )
        })?;
        Ok((n, p))
    }

    pub fn params(&self, profile: &str) -> Vec<(String, f32)> {
        self.param_profiles
            .get(profile)
            .map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_config_has_sim_and_real_profiles() {
        let c = Config::builtin();
        let (_, sim) = c.profile(Some("sim")).unwrap();
        let (_, real) = c.profile(Some("real")).unwrap();
        assert_eq!(sim.mavlink, "udpout:127.0.0.1:18570@24570");
        assert!(!sim.zenoh.is_empty() && !sim.simctl.is_empty());
        assert!(real.simctl.is_empty(), "no sim control on the real drone");
        // the indoor profile equals the web GCS profile
        let p = c.params("indoor");
        assert_eq!(p.len(), crate::px4::INDOOR_PROFILE.len());
        for (k, v) in crate::px4::INDOOR_PROFILE {
            assert!(p.iter().any(|(n, x)| n == k && (x - v).abs() < 1e-6), "{k}");
        }
    }

    #[test]
    fn rejects_bad_endpoint_and_unknown_fields() {
        let bad = r#"
            default_profile = "x"
            [profiles.x]
            mavlink = "carrier-pigeon:1"
        "#;
        assert!(Config::parse(bad).is_err());
        let unknown = r#"
            default_profile = "x"
            [profiles.x]
            mavlink = "udpin:0.0.0.0:14550"
            typo_field = 1
        "#;
        assert!(Config::parse(unknown).is_err());
    }
}
