//! MAVLink telemetry logs (.tlog, QGroundControl/pymavlink format): each record is an 8-byte
//! big-endian timestamp in microseconds since the Unix epoch followed by one raw MAVLink frame.

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use super::frame::{Deframer, Frame};
use super::link::FrameSink;

pub struct TlogWriter {
    w: BufWriter<File>,
    pub frames: u64,
    last_flush: std::time::Instant,
}

impl TlogWriter {
    pub fn create(path: &Path) -> io::Result<Self> {
        Ok(Self {
            w: BufWriter::new(File::create(path)?),
            frames: 0,
            last_flush: std::time::Instant::now(),
        })
    }

    pub fn write(&mut self, t_us: u64, raw: &[u8]) -> io::Result<()> {
        self.w.write_all(&t_us.to_be_bytes())?;
        self.w.write_all(raw)?;
        self.frames += 1;
        if self.last_flush.elapsed().as_secs_f64() > 1.0 {
            self.w.flush()?;
            self.last_flush = std::time::Instant::now();
        }
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.w.flush()
    }
}

impl FrameSink for TlogWriter {
    fn frame(&mut self, raw: &[u8], _outgoing: bool) {
        let _ = self.write(crate::util::unix_us(), raw);
    }
}

impl Drop for TlogWriter {
    fn drop(&mut self) {
        let _ = self.w.flush();
    }
}

/// Read a whole .tlog into (timestamp_us, frame) records.
pub fn read_tlog(path: &Path) -> io::Result<Vec<(u64, Frame)>> {
    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    Ok(parse_tlog(&data))
}

pub fn parse_tlog(data: &[u8]) -> Vec<(u64, Frame)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 8 < data.len() {
        let t = u64::from_be_bytes(data[i..i + 8].try_into().unwrap());
        i += 8;
        let magic = data[i];
        let total = match magic {
            0xFD if i + 3 <= data.len() => {
                12 + data[i + 1] as usize + if data[i + 2] & 1 != 0 { 13 } else { 0 }
            }
            0xFE if i + 2 <= data.len() => 8 + data[i + 1] as usize,
            _ => break, // corrupt: stop (records are not self-synchronising)
        };
        if i + total > data.len() {
            break;
        }
        let mut d = Deframer::new();
        for f in d.push(&data[i..i + total]) {
            out.push((t, f));
        }
        i += total;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mav::frame::serialize;
    use mavlink::common::*;
    use mavlink::MavHeader;

    #[test]
    fn tlog_roundtrip() {
        let dir = std::env::temp_dir().join(format!("dn_gcs_tlog_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.tlog");
        {
            let mut w = TlogWriter::create(&p).unwrap();
            for i in 0..5u8 {
                let m = MavMessage::ATTITUDE(ATTITUDE_DATA {
                    roll: i as f32,
                    ..Default::default()
                });
                w.write(
                    1_000_000 + i as u64,
                    &serialize(
                        MavHeader {
                            system_id: 1,
                            component_id: 1,
                            sequence: i,
                        },
                        &m,
                    ),
                )
                .unwrap();
            }
        }
        let recs = read_tlog(&p).unwrap();
        assert_eq!(recs.len(), 5);
        assert_eq!(recs[3].0, 1_000_003);
        assert!(matches!(recs[4].1.msg, Some(MavMessage::ATTITUDE(ref a)) if a.roll == 4.0));
        std::fs::remove_dir_all(&dir).ok();
    }
}
