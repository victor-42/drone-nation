//! ROS 2 side of the GCS (autonomy information and control over Zenoh; never flight-critical).

pub mod cdr;
pub mod interface;
#[cfg(feature = "zenoh")]
pub mod link;
pub mod state;

#[cfg(feature = "zenoh")]
pub use link::RosLink;
pub use state::RosState;

/// Receives every ROS message (topic, CDR payload) - the session recorder.
pub trait RosSink: Send {
    fn message(&mut self, topic: &str, payload: &[u8]);
}
