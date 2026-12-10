//! DroneNation ground control station core (GUI-free, unit-tested).
//!
//! Two links, identical for the simulator and the real drone (only the addresses differ, see
//! [`config`]):
//! * [`mav`] - MAVLink straight to PX4 (flight-critical: arm, modes, take-off/land, virtual sticks,
//!   telemetry, parameters). Works alone; the GCS stays fully flyable without the ROS link.
//! * [`ros`] - ROS 2 autonomy information/control over Zenoh (`zenoh-bridge-ros2dds` on the drone/sim
//!   side), interface version [`ros::interface::INTERFACE_VERSION`] (docs/GCS_INTERFACE.md). Never
//!   flight-critical.
//!
//! Plus the sim-only control API client ([`simctl`]), the map model ([`map`]), health / control
//! authority derivation ([`health`]) and session recording / replay ([`record`]).
//!
//! Frames: everything shown on the map is the PX4 local frame expressed in ENU (origin = EKF origin =
//! take-off spot), as in ADR 0001; NED/FRD only appears inside [`mav::state`] when decoding MAVLink.

pub mod config;
pub mod health;
pub mod map;
pub mod mav;
pub mod navball;
pub mod px4;
pub mod record;
pub mod ros;
pub mod session;
pub mod simctl;
pub mod sticks;
pub mod util;
pub mod waypoints;

pub use config::{Config, Profile};
