//! Map model. The map frame of the GCS is the PX4 local frame in ENU (origin = EKF origin = take-off
//! spot), identical in the simulator and on the drone. Everything is drawn in it:
//! * vehicle (MAVLink LOCAL_POSITION_NED), trajectory, home,
//! * autonomy layers (occupancy / coverage grids, path, goal, candidates, object hypotheses - already
//!   in the PX4 local frame),
//! * a background from a [`MapSource`]: a metric floor plan (sim scene, or a floor-plan file later)
//!   placed into the local frame by a 2D pose ([`Pose2`]).
//!
//! Extension point for geo-referenced maps (NOT implemented): a [`RasterSource`] returns image tiles
//! with their corners in the local frame for the current view; a geo implementation would convert
//! lat/lon tiles with the EKF origin (GPS_GLOBAL_ORIGIN) + a local tangent plane. The UI draws
//! whatever tiles the active raster source returns, under the vector layers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 2D rigid transform: p_local = R(yaw) * p_plan + (x, y).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Pose2 {
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
}

impl Pose2 {
    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let (c, s) = (self.yaw.cos(), self.yaw.sin());
        [c * p[0] - s * p[1] + self.x, s * p[0] + c * p[1] + self.y]
    }
    pub fn inverse(&self, p: [f64; 2]) -> [f64; 2] {
        let (c, s) = (self.yaw.cos(), self.yaw.sin());
        let (dx, dy) = (p[0] - self.x, p[1] - self.y);
        [c * dx + s * dy, -s * dx + c * dy]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    /// top height (furniture: low items are drawn lighter)
    #[serde(default)]
    pub z1: Option<f64>,
    #[serde(default)]
    pub kind: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Marker {
    pub x: f64,
    pub y: f64,
    pub label: String,
}

/// Correction from "scene minus spawn" to PX4's actual local frame: the local position of the take-off
/// spot (HOME_POSITION, set where the vehicle rested before take-off). PX4's local origin is the EKF
/// origin - in SITL the first (noisy) GPS fix, measured 0.4 m away from the take-off spot in SIH - so a sim
/// scene point p maps to `p - spawn + home_shift(home)` (ADR 0001 assumes home = origin). Zero without
/// a home position.
pub fn home_shift(home_enu: Option<[f32; 3]>) -> [f64; 2] {
    home_enu
        .filter(|h| h[0].is_finite() && h[1].is_finite())
        .map(|h| [h[0] as f64, h[1] as f64])
        .unwrap_or([0.0, 0.0])
}

/// Metric floor plan in its own frame.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct FloorPlan {
    pub name: String,
    /// [x0, y0, x1, y1]
    pub extent: Option<[f64; 4]>,
    pub walls: Vec<Rect>,
    pub furniture: Vec<Rect>,
    /// ground-truth objects (sim scene only: operator view, never given to the autonomy)
    pub objects: Vec<Marker>,
    /// plan frame -> PX4 local frame
    pub to_local: Pose2,
}

impl FloorPlan {
    /// The same plan shifted by `d` in the local frame (see [`home_shift`]).
    pub fn shifted(&self, d: [f64; 2]) -> Self {
        let mut f = self.clone();
        f.to_local.x += d[0];
        f.to_local.y += d[1];
        f
    }

    /// From the simulator scene JSON (dn_sim.scenes.export.scene_to_dict, served by the sim control
    /// API). The scene frame's PX4 local origin is the spawn point (session `spawn`).
    pub fn from_scene_json(v: &Value) -> Option<Self> {
        let rects = |key: &str| -> Vec<Rect> {
            v[key]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|r| serde_json::from_value::<Rect>(r.clone()).ok())
                        .collect()
                })
                .unwrap_or_default()
        };
        let extent = v["extent"].as_array().and_then(|e| {
            let f: Vec<f64> = e.iter().filter_map(|x| x.as_f64()).collect();
            (f.len() == 4).then(|| [f[0], f[1], f[2], f[3]])
        });
        let objects = v["objects"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|o| {
                        let p = o["position"].as_array()?;
                        Some(Marker {
                            x: p.first()?.as_f64()?,
                            y: p.get(1)?.as_f64()?,
                            label: o["class"].as_str().unwrap_or("object").to_string(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let spawn = v["session"]["spawn"].as_array();
        let to_local = match spawn {
            Some(s) if s.len() >= 2 => Pose2 {
                x: -s[0].as_f64().unwrap_or(0.0),
                y: -s[1].as_f64().unwrap_or(0.0),
                yaw: 0.0,
            },
            _ => Pose2::default(),
        };
        let name = format!(
            "scene seed {} ({})",
            v["seed"]
                .as_i64()
                .map(|s| s.to_string())
                .unwrap_or("?".into()),
            v["split"].as_str().unwrap_or("?")
        );
        if extent.is_none() && v["walls"].as_array().is_none() {
            return None;
        }
        Some(Self {
            name,
            extent,
            walls: rects("walls"),
            furniture: rects("furniture"),
            objects,
            to_local,
        })
    }

    /// Floor-plan file (same JSON layout as a scene: extent, walls, furniture, optional objects),
    /// placed with an explicit pose (config `floorplan_origin`).
    pub fn from_file(path: &std::path::Path, origin: Pose2) -> anyhow::Result<Self> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let mut fp = Self::from_scene_json(&v)
            .ok_or_else(|| anyhow::anyhow!("{}: no walls/extent", path.display()))?;
        fp.to_local = origin;
        fp.name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(fp)
    }

    /// Free distance from `p` (local frame) along `heading` (ENU yaw, rad) until a wall or furniture
    /// taller than `min_top` m (metres, capped at `max`). Used by the CLI's scripted flight to pick
    /// a safe direction; not an autonomy input.
    pub fn clearance_along(&self, p: [f64; 2], heading: f64, min_top: f64, max: f64) -> f64 {
        let o = self.to_local.inverse(p);
        let h = heading - self.to_local.yaw;
        let d = [h.cos(), h.sin()];
        let mut best = max;
        let blocks = self.walls.iter().chain(
            self.furniture
                .iter()
                .filter(|r| r.z1.unwrap_or(10.0) >= min_top),
        );
        for r in blocks {
            // slab method
            let (mut t0, mut t1) = (0.0f64, best);
            let mut hit = true;
            for (a, lo, hi) in [
                (0usize, r.x0.min(r.x1), r.x0.max(r.x1)),
                (1, r.y0.min(r.y1), r.y0.max(r.y1)),
            ] {
                if d[a].abs() < 1e-12 {
                    if o[a] < lo || o[a] > hi {
                        hit = false;
                        break;
                    }
                } else {
                    let (mut ta, mut tb) = ((lo - o[a]) / d[a], (hi - o[a]) / d[a]);
                    if ta > tb {
                        std::mem::swap(&mut ta, &mut tb);
                    }
                    t0 = t0.max(ta);
                    t1 = t1.min(tb);
                    if t0 > t1 {
                        hit = false;
                        break;
                    }
                }
            }
            if hit {
                best = best.min(t0);
            }
        }
        best
    }

    /// Bounding box in the local frame.
    pub fn local_bounds(&self) -> Option<[f64; 4]> {
        let e = self.extent?;
        let pts = [[e[0], e[1]], [e[2], e[1]], [e[2], e[3]], [e[0], e[3]]]
            .map(|p| self.to_local.apply(p));
        Some([
            pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
            pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
            pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
            pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
        ])
    }
}

/// Source of the vector background (floor plan).
pub trait MapSource: Send {
    fn name(&self) -> String;
    fn floorplan(&self) -> Option<&FloorPlan>;
}

pub struct StaticPlan(pub FloorPlan);

impl MapSource for StaticPlan {
    fn name(&self) -> String {
        self.0.name.clone()
    }
    fn floorplan(&self) -> Option<&FloorPlan> {
        Some(&self.0)
    }
}

/// A raster tile placed in the local frame (future geo-referenced engines).
pub struct Tile {
    /// corners in the local frame: bottom-left, bottom-right, top-right, top-left
    pub corners: [[f64; 2]; 4],
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub key: String,
}

/// Interface for a future tile/geo map engine (not implemented in this round).
pub trait RasterSource: Send {
    fn name(&self) -> String;
    /// tiles covering `view` ([x0, y0, x1, y1] in the local frame) at roughly `px_per_m`
    fn tiles(&mut self, view: [f64; 4], px_per_m: f64) -> Vec<Tile>;
}

/// Pan/zoom view: screen = centre_px + scale * (R * (p - centre)) with y up on the map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    pub center: [f64; 2],
    /// pixels per metre
    pub scale: f64,
}

impl Default for View {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0],
            scale: 25.0,
        }
    }
}

impl View {
    pub fn to_screen(&self, p: [f64; 2], size: [f64; 2], origin: [f64; 2]) -> [f64; 2] {
        [
            origin[0] + size[0] / 2.0 + self.scale * (p[0] - self.center[0]),
            origin[1] + size[1] / 2.0 - self.scale * (p[1] - self.center[1]),
        ]
    }
    pub fn to_world(&self, s: [f64; 2], size: [f64; 2], origin: [f64; 2]) -> [f64; 2] {
        [
            self.center[0] + (s[0] - origin[0] - size[0] / 2.0) / self.scale,
            self.center[1] - (s[1] - origin[1] - size[1] / 2.0) / self.scale,
        ]
    }
    /// Zoom by `factor` keeping the world point under the cursor fixed.
    pub fn zoom_at(&mut self, factor: f64, cursor: [f64; 2], size: [f64; 2], origin: [f64; 2]) {
        let w = self.to_world(cursor, size, origin);
        self.scale = (self.scale * factor).clamp(2.0, 400.0);
        let w2 = self.to_world(cursor, size, origin);
        self.center[0] += w[0] - w2[0];
        self.center[1] += w[1] - w2[1];
    }
    pub fn pan_px(&mut self, d: [f64; 2]) {
        self.center[0] -= d[0] / self.scale;
        self.center[1] += d[1] / self.scale;
    }
    pub fn fit(&mut self, b: [f64; 4], size: [f64; 2], margin_m: f64) {
        let w = (b[2] - b[0] + 2.0 * margin_m).max(1.0);
        let h = (b[3] - b[1] + 2.0 * margin_m).max(1.0);
        self.scale = (size[0] / w).min(size[1] / h).clamp(2.0, 400.0);
        self.center = [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0];
    }
    /// Visible area in the local frame.
    pub fn bounds(&self, size: [f64; 2]) -> [f64; 4] {
        let hw = size[0] / 2.0 / self.scale;
        let hh = size[1] / 2.0 / self.scale;
        [
            self.center[0] - hw,
            self.center[1] - hh,
            self.center[0] + hw,
            self.center[1] + hh,
        ]
    }
}

/// Vehicle trajectory (local frame), decimated by distance.
#[derive(Debug, Clone, Default)]
pub struct Trail {
    pub points: Vec<[f64; 3]>,
    pub max: usize,
}

impl Trail {
    pub fn new(max: usize) -> Self {
        Self {
            points: Vec::new(),
            max,
        }
    }
    pub fn push(&mut self, p: [f64; 3]) {
        if let Some(l) = self.points.last() {
            let d = ((p[0] - l[0]).powi(2) + (p[1] - l[1]).powi(2) + (p[2] - l[2]).powi(2)).sqrt();
            if d < 0.05 {
                return;
            }
        }
        self.points.push(p);
        if self.points.len() > self.max {
            let n = self.points.len() - self.max;
            self.points.drain(..n);
        }
    }
    pub fn clear(&mut self) {
        self.points.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn scene_to_local_frame() {
        let v = json!({"seed": 3, "split": "train", "extent": [0.0, 0.0, 10.0, 8.0],
            "walls": [{"x0": 0.0, "y0": 0.0, "x1": 10.0, "y1": 0.1}],
            "furniture": [{"x0": 1.0, "y0": 1.0, "x1": 2.0, "y1": 2.0, "z0": 0.0, "z1": 0.8, "kind": "table", "room": 0}],
            "objects": [{"id": 0, "class": "teddy_bear", "position": [5.0, 4.0, 0.3]}],
            "session": {"spawn": [2.0, 3.0, 0.06]}});
        let fp = FloorPlan::from_scene_json(&v).unwrap();
        assert_eq!(fp.walls.len(), 1);
        assert_eq!(fp.furniture[0].z1, Some(0.8));
        assert_eq!(fp.objects[0].label, "teddy_bear");
        // the spawn point is the PX4 local origin
        assert_eq!(fp.to_local.apply([2.0, 3.0]), [0.0, 0.0]);
        assert_eq!(fp.local_bounds().unwrap(), [-2.0, -3.0, 8.0, 5.0]);
        // PX4's EKF origin 0.4 m off the take-off spot: home (local) = (-0.4, 0.1) -> scene spawn maps there
        let sh = home_shift(Some([-0.4, 0.1, 0.0]));
        let p = fp.shifted(sh).to_local.apply([2.0, 3.0]);
        assert!((p[0] + 0.4).abs() < 1e-6 && (p[1] - 0.1).abs() < 1e-6);
        assert_eq!(home_shift(None), [0.0, 0.0]);
        assert_eq!(home_shift(Some([f32::NAN, 0.0, 0.0])), [0.0, 0.0]);
        // clearance: from the local origin (scene 2,3) south hits the wall at y 0.1 -> 2.9 m;
        // the 0.8 m table is ignored for min_top 1.0 but blocks for min_top 0.5
        let south = -std::f64::consts::FRAC_PI_2;
        assert!((fp.clearance_along([0.0, 0.0], south, 1.0, 10.0) - 2.9).abs() < 1e-9);
        assert_eq!(fp.clearance_along([0.0, 0.0], 0.0, 1.0, 10.0), 10.0);
        let sw = (-1.0f64).atan2(-1.0); // towards the table at scene (1..2, 1..2)
        assert!(fp.clearance_along([0.0, 0.0], sw, 0.5, 10.0) < 1.5);
        assert!(fp.clearance_along([0.0, 0.0], sw, 1.0, 10.0) > 2.0);
    }

    #[test]
    fn sim_scene_bears_parse() {
        // real output of dn_sim.scenes.export.scene_to_dict for seed 3 / train (+ session), i.e. what
        // /simctl/v1/scene serves; kept in sync by tests/test_scene_objects.py
        let v: Value =
            serde_json::from_str(include_str!("../tests/fixtures/scene_seed3_train.json")).unwrap();
        let fp = FloorPlan::from_scene_json(&v).unwrap();
        assert_eq!(fp.name, "scene seed 3 (train)");
        assert_eq!(fp.objects.len(), 3);
        assert!(fp.objects.iter().all(|o| o.label == "teddy_bear"));
        let src = v["objects"].as_array().unwrap();
        for (m, o) in fp.objects.iter().zip(src) {
            assert_eq!(m.x, o["position"][0].as_f64().unwrap());
            assert_eq!(m.y, o["position"][1].as_f64().unwrap());
        }
        // local = scene - spawn (bear 2 of the fixture)
        let s = &v["session"]["spawn"];
        let (bx, by) = (src[2]["position"][0].as_f64().unwrap(), src[2]["position"][1].as_f64().unwrap());
        let l = fp.to_local.apply([fp.objects[2].x, fp.objects[2].y]);
        assert!((l[0] - (bx - s[0].as_f64().unwrap())).abs() < 1e-3);
        assert!((l[1] - (by - s[1].as_f64().unwrap())).abs() < 1e-3);
        // objects without a usable position are skipped, a scene without objects has none
        let v2 = json!({"extent": [0.0, 0.0, 1.0, 1.0], "walls": [],
            "objects": [{"id": 0, "class": "teddy_bear", "position": [1.0]}, {"id": 1, "position": [0.5, 0.5, 0.1]}]});
        let fp2 = FloorPlan::from_scene_json(&v2).unwrap();
        assert_eq!(fp2.objects.len(), 1);
        assert_eq!(fp2.objects[0].label, "object");
        let v3 = json!({"extent": [0.0, 0.0, 1.0, 1.0], "walls": []});
        assert!(FloorPlan::from_scene_json(&v3).unwrap().objects.is_empty());
    }

    #[test]
    fn pose_and_view_roundtrip() {
        let p = Pose2 {
            x: 1.0,
            y: -2.0,
            yaw: 0.7,
        };
        let q = p.inverse(p.apply([3.0, 4.0]));
        assert!((q[0] - 3.0).abs() < 1e-9 && (q[1] - 4.0).abs() < 1e-9);
        let mut v = View::default();
        let size = [800.0, 600.0];
        let o = [10.0, 20.0];
        let s = v.to_screen([2.0, 1.0], size, o);
        assert!(s[1] < o[1] + 300.0, "y up on screen");
        let w = v.to_world(s, size, o);
        assert!((w[0] - 2.0).abs() < 1e-9 && (w[1] - 1.0).abs() < 1e-9);
        let before = v.to_world([100.0, 100.0], size, o);
        v.zoom_at(2.0, [100.0, 100.0], size, o);
        let after = v.to_world([100.0, 100.0], size, o);
        assert!((before[0] - after[0]).abs() < 1e-9 && (before[1] - after[1]).abs() < 1e-9);
        v.fit([-2.0, -3.0, 8.0, 5.0], size, 1.0);
        let b = v.bounds(size);
        assert!(b[0] <= -2.0 && b[2] >= 8.0 && b[1] <= -3.0 && b[3] >= 5.0);
        let mut t = Trail::new(3);
        for i in 0..10 {
            t.push([i as f64, 0.0, 0.0]);
        }
        t.push([9.01, 0.0, 0.0]);
        assert_eq!(t.points.len(), 3);
    }
}
