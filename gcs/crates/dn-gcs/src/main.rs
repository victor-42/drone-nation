//! DroneNation desktop GCS (egui). One app for the simulator and the real drone: only the profile
//! (link endpoints) differs. Protocol/state logic lives in dn-gcs-core.

mod app;
mod input;
mod map_view;
mod navball;
mod panels;
mod sound;
mod style;

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use dn_gcs_core::config::Config;
use dn_gcs_core::session::{Session, SessionOptions};

#[derive(Parser, Debug)]
#[command(name = "dn-gcs", version, about = "DroneNation ground control station")]
struct Args {
    /// config file (default: $DN_GCS_CONFIG, ~/.config/dn-gcs/gcs.toml, built-in)
    #[arg(long)]
    config: Option<PathBuf>,
    /// profile from the config: sim | real | ...
    #[arg(long)]
    profile: Option<String>,
    /// override the MAVLink endpoint (udpout:host:port, udpin:addr:port, tcpout:host:port, serial:/dev/x:baud)
    #[arg(long)]
    mavlink: Option<String>,
    /// override the Zenoh endpoint ("none" = no ROS link)
    #[arg(long)]
    zenoh: Option<String>,
    /// override the sim control URL ("none" = off)
    #[arg(long)]
    simctl: Option<String>,
    /// do not record this session
    #[arg(long)]
    no_record: bool,
    /// replay a recorded session directory instead of connecting
    #[arg(long)]
    replay: Option<PathBuf>,
    /// window size WxH
    #[arg(long, default_value = "1680x1020")]
    size: String,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let a = Args::parse();
    let (cfg, cfg_src) = Config::load(a.config.as_deref())?;
    let none_or = |s: &Option<String>| {
        s.as_ref().map(|v| {
            if v == "none" {
                String::new()
            } else {
                v.clone()
            }
        })
    };
    let opts = SessionOptions {
        record: if a.no_record { Some(false) } else { None },
        replay: a.replay.clone(),
        mavlink: a.mavlink.clone(),
        zenoh: none_or(&a.zenoh).map(|z| if z.is_empty() { vec![] } else { vec![z] }),
        simctl: none_or(&a.simctl),
    };
    let session = Session::open(cfg, a.profile.as_deref(), opts)?;
    let (w, h) = a
        .size
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse::<f32>().ok()?, h.parse::<f32>().ok()?)))
        .unwrap_or((1680.0, 1020.0));
    let title = format!("DroneNation GCS · {}", session.profile_name);
    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([w, h])
            .with_title(title.clone()),
        ..Default::default()
    };
    eframe::run_native(
        &title,
        native,
        Box::new(move |cc| Ok(Box::new(app::GcsApp::new(cc, session, cfg_src)))),
    )
    .map_err(|e| anyhow::anyhow!("GUI: {e}"))?;
    Ok(())
}
