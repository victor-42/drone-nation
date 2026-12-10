//! MAVLink framing on top of a byte stream / datagrams: exact frame boundaries (so the raw bytes can
//! be written to a .tlog unchanged), CRC validation via the `mavlink` crate, resync on garbage.

use mavlink::common::MavMessage;
use mavlink::peek_reader::PeekReader;
use mavlink::{MavHeader, MavlinkVersion, Message};

pub const MAGIC_V1: u8 = 0xFE;
pub const MAGIC_V2: u8 = 0xFD;

#[derive(Debug, Clone)]
pub struct Frame {
    pub version: MavlinkVersion,
    pub header: MavHeader,
    pub msg_id: u32,
    /// None if the id is not part of the common dialect (still recorded raw)
    pub msg: Option<MavMessage>,
    pub raw: Vec<u8>,
}

#[derive(Debug, Default)]
pub struct Deframer {
    buf: Vec<u8>,
    pub crc_errors: u64,
    pub unknown: u64,
    pub bytes: u64,
}

impl Deframer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append bytes and return all complete frames.
    pub fn push(&mut self, data: &[u8]) -> Vec<Frame> {
        self.bytes += data.len() as u64;
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        loop {
            let Some(start) = self
                .buf
                .iter()
                .position(|b| *b == MAGIC_V1 || *b == MAGIC_V2)
            else {
                self.buf.clear();
                break;
            };
            if start > 0 {
                self.buf.drain(..start);
            }
            let (total, msg_id, version) = match self.buf[0] {
                MAGIC_V2 => {
                    if self.buf.len() < 10 {
                        break;
                    }
                    let len = self.buf[1] as usize;
                    let signed = self.buf[2] & 0x01 != 0;
                    let id = (self.buf[7] as u32)
                        | ((self.buf[8] as u32) << 8)
                        | ((self.buf[9] as u32) << 16);
                    (
                        12 + len + if signed { 13 } else { 0 },
                        id,
                        MavlinkVersion::V2,
                    )
                }
                _ => {
                    if self.buf.len() < 6 {
                        break;
                    }
                    (
                        8 + self.buf[1] as usize,
                        self.buf[5] as u32,
                        MavlinkVersion::V1,
                    )
                }
            };
            if self.buf.len() < total {
                break;
            }
            let known = MavMessage::default_message_from_id(msg_id).is_some();
            if !known {
                // cannot check the CRC without CRC_EXTRA: skip the whole frame
                self.unknown += 1;
                self.buf.drain(..total);
                continue;
            }
            let candidate = &self.buf[..total];
            let mut rd = PeekReader::new(candidate);
            match mavlink::read_any_raw_message::<MavMessage, _>(&mut rd) {
                Ok(raw) if raw.message_id() == msg_id => {
                    let header = MavHeader {
                        system_id: raw.system_id(),
                        component_id: raw.component_id(),
                        sequence: raw.sequence(),
                    };
                    let msg = MavMessage::parse(version, msg_id, raw.payload()).ok();
                    out.push(Frame {
                        version,
                        header,
                        msg_id,
                        msg,
                        raw: candidate.to_vec(),
                    });
                    self.buf.drain(..total);
                }
                _ => {
                    self.crc_errors += 1;
                    self.buf.drain(..1);
                }
            }
        }
        out
    }
}

/// Serialize one message as a MAVLink 2 frame.
pub fn serialize(header: MavHeader, msg: &MavMessage) -> Vec<u8> {
    let mut v = Vec::with_capacity(64);
    mavlink::write_versioned_msg(&mut v, MavlinkVersion::V2, header, msg).expect("write to Vec");
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use mavlink::common::*;

    fn hb() -> MavMessage {
        MavMessage::HEARTBEAT(HEARTBEAT_DATA {
            custom_mode: crate::px4::encode(3, 0),
            mavtype: MavType::MAV_TYPE_QUADROTOR,
            autopilot: MavAutopilot::MAV_AUTOPILOT_PX4,
            base_mode: MavModeFlag::MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            system_status: MavState::MAV_STATE_STANDBY,
            mavlink_version: 3,
        })
    }

    #[test]
    fn frames_split_across_chunks_with_garbage() {
        let h = MavHeader {
            system_id: 1,
            component_id: 1,
            sequence: 7,
        };
        let a = serialize(h, &hb());
        let b = serialize(
            MavHeader { sequence: 8, ..h },
            &MavMessage::ATTITUDE(ATTITUDE_DATA {
                roll: 0.1,
                ..Default::default()
            }),
        );
        let mut stream = vec![0x00, 0xFD, 0x01]; // garbage incl. a fake magic
        stream.extend(&a);
        stream.extend(&b);
        let mut d = Deframer::new();
        let mut frames = Vec::new();
        for chunk in stream.chunks(5) {
            frames.extend(d.push(chunk));
        }
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].raw, a);
        assert_eq!(frames[0].header.sequence, 7);
        assert!(
            matches!(frames[1].msg, Some(MavMessage::ATTITUDE(ref x)) if (x.roll - 0.1).abs() < 1e-6)
        );
    }

    #[test]
    fn corrupted_frame_is_dropped() {
        let mut a = serialize(
            MavHeader {
                system_id: 1,
                component_id: 1,
                sequence: 0,
            },
            &hb(),
        );
        let n = a.len();
        a[n - 1] ^= 0xFF;
        let mut d = Deframer::new();
        assert!(d.push(&a).is_empty());
        assert!(d.crc_errors >= 1);
        let ok = serialize(
            MavHeader {
                system_id: 1,
                component_id: 1,
                sequence: 1,
            },
            &hb(),
        );
        assert_eq!(d.push(&ok).len(), 1);
    }
}
