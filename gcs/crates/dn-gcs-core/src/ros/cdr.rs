//! Minimal OMG CDR (XCDR1, little endian) for the few ROS 2 message types the GCS uses over Zenoh:
//! std_msgs/String and nav_msgs/OccupancyGrid. zenoh-bridge-ros2dds forwards the DDS payload
//! unchanged: a 4-byte encapsulation header (0x00 0x01 = CDR_LE) followed by the data, with
//! alignment relative to the end of that header.

use anyhow::{bail, Result};

pub const ENCAP_CDR_LE: [u8; 4] = [0x00, 0x01, 0x00, 0x00];

pub struct CdrReader<'a> {
    data: &'a [u8],
    pos: usize,
    le: bool,
}

impl<'a> CdrReader<'a> {
    pub fn new(payload: &'a [u8]) -> Result<Self> {
        if payload.len() < 4 {
            bail!("CDR payload too short");
        }
        let le = match (payload[0], payload[1]) {
            (0x00, 0x01) | (0x00, 0x03) => true,
            (0x00, 0x00) | (0x00, 0x02) => false,
            other => bail!("unsupported CDR encapsulation {other:?}"),
        };
        Ok(Self {
            data: &payload[4..],
            pos: 0,
            le,
        })
    }

    fn align(&mut self, n: usize) {
        let r = self.pos % n;
        if r != 0 {
            self.pos += n - r;
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!(
                "CDR: unexpected end (need {n} at {} of {})",
                self.pos,
                self.data.len()
            );
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub fn u32(&mut self) -> Result<u32> {
        self.align(4);
        let b: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(if self.le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    pub fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub fn f64(&mut self) -> Result<f64> {
        self.align(8);
        let b: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(f64::from_bits(if self.le {
            u64::from_le_bytes(b)
        } else {
            u64::from_be_bytes(b)
        }))
    }

    pub fn string(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        let b = b.strip_suffix(&[0]).unwrap_or(b);
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    pub fn bytes_seq(&mut self) -> Result<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }
}

#[derive(Default)]
pub struct CdrWriter {
    buf: Vec<u8>,
}

impl CdrWriter {
    pub fn new() -> Self {
        Self {
            buf: ENCAP_CDR_LE.to_vec(),
        }
    }
    fn align(&mut self, n: usize) {
        while (self.buf.len() - 4) % n != 0 {
            self.buf.push(0);
        }
    }
    pub fn u32(&mut self, v: u32) {
        self.align(4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i32(&mut self, v: i32) {
        self.u32(v as u32)
    }
    pub fn f32(&mut self, v: f32) {
        self.u32(v.to_bits())
    }
    pub fn f64(&mut self, v: f64) {
        self.align(8);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn string(&mut self, s: &str) {
        self.u32(s.len() as u32 + 1);
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
    }
    pub fn bytes_seq(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }
    pub fn finish(self) -> Vec<u8> {
        self.buf
    }
}

/// std_msgs/String
pub fn encode_string(s: &str) -> Vec<u8> {
    let mut w = CdrWriter::new();
    w.string(s);
    w.finish()
}

pub fn decode_string(payload: &[u8]) -> Result<String> {
    CdrReader::new(payload)?.string()
}

/// nav_msgs/OccupancyGrid (row-major, x fastest; -1 unknown, 0..100 occupancy probability).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Grid {
    pub frame_id: String,
    pub stamp: f64,
    pub resolution: f32,
    pub width: u32,
    pub height: u32,
    /// origin of cell (0, 0) corner in the frame: x, y, yaw
    pub origin: [f64; 3],
    pub data: Vec<i8>,
}

impl Grid {
    pub fn get(&self, ix: u32, iy: u32) -> Option<i8> {
        if ix < self.width && iy < self.height {
            self.data.get((iy * self.width + ix) as usize).copied()
        } else {
            None
        }
    }
}

pub fn decode_occupancy_grid(payload: &[u8]) -> Result<Grid> {
    let mut r = CdrReader::new(payload)?;
    // std_msgs/Header
    let sec = r.i32()?;
    let nsec = r.u32()?;
    let frame_id = r.string()?;
    // nav_msgs/MapMetaData
    let _load_sec = r.i32()?;
    let _load_nsec = r.u32()?;
    let resolution = r.f32()?;
    let width = r.u32()?;
    let height = r.u32()?;
    let px = r.f64()?;
    let py = r.f64()?;
    let _pz = r.f64()?;
    let (qx, qy, qz, qw) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?);
    let data = r.bytes_seq()?.iter().map(|b| *b as i8).collect::<Vec<_>>();
    if data.len() != (width as usize) * (height as usize) {
        bail!(
            "OccupancyGrid: {} cells for {}x{}",
            data.len(),
            width,
            height
        );
    }
    let yaw = (2.0 * (qw * qz + qx * qy)).atan2(1.0 - 2.0 * (qy * qy + qz * qz));
    Ok(Grid {
        frame_id,
        stamp: sec as f64 + nsec as f64 * 1e-9,
        resolution,
        width,
        height,
        origin: [px, py, yaw],
        data,
    })
}

pub fn encode_occupancy_grid(g: &Grid) -> Vec<u8> {
    let mut w = CdrWriter::new();
    w.i32(g.stamp.floor() as i32);
    w.u32(((g.stamp - g.stamp.floor()) * 1e9) as u32);
    w.string(&g.frame_id);
    w.i32(0);
    w.u32(0);
    w.f32(g.resolution);
    w.u32(g.width);
    w.u32(g.height);
    w.f64(g.origin[0]);
    w.f64(g.origin[1]);
    w.f64(0.0);
    let h = g.origin[2] / 2.0;
    w.f64(0.0);
    w.f64(0.0);
    w.f64(h.sin());
    w.f64(h.cos());
    let bytes: Vec<u8> = g.data.iter().map(|v| *v as u8).collect();
    w.bytes_seq(&bytes);
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_roundtrip_and_known_bytes() {
        // what rclpy/FastDDS puts on the wire for std_msgs/String(data="hi")
        let wire = [0x00, 0x01, 0x00, 0x00, 3, 0, 0, 0, b'h', b'i', 0];
        assert_eq!(decode_string(&wire).unwrap(), "hi");
        assert_eq!(encode_string("hi"), wire.to_vec());
        let j = r#"{"op":"goto","x":1.5}"#;
        assert_eq!(decode_string(&encode_string(j)).unwrap(), j);
    }

    #[test]
    fn occupancy_grid_roundtrip_with_alignment() {
        let g = Grid {
            frame_id: "dn_local".into(), // odd length -> exercises padding before the f64s
            stamp: 12.5,
            resolution: 0.2,
            width: 3,
            height: 2,
            origin: [-20.0, -19.5, 0.0],
            data: vec![-1, 0, 100, 0, -1, 50],
        };
        let back = decode_occupancy_grid(&encode_occupancy_grid(&g)).unwrap();
        assert_eq!(back.width, 3);
        assert_eq!(back.data, g.data);
        assert_eq!(back.origin[0], -20.0);
        assert!((back.stamp - 12.5).abs() < 1e-6);
        assert_eq!(back.get(2, 0), Some(100));
        assert_eq!(back.get(3, 0), None);
        assert!(decode_occupancy_grid(&encode_string("x")).is_err());
    }
}
