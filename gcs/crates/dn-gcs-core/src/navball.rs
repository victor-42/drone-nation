//! Navball (attitude sphere) math, GUI-free so it can be unit-tested.
//!
//! Conventions (ADR 0001, docs/GCS_INTERFACE.md):
//! * World frame for the navball is **NED** (x north, y east, z down) - the frame MAVLink ATTITUDE is
//!   expressed in. ENU vectors from the GCS state (position/velocity/goal) are converted with
//!   [`enu_to_ned`] (`[e, n, u] -> [n, e, -u]`).
//! * Body frame is **FRD** (x forward, y right, z down). ATTITUDE roll/pitch/yaw are the ZYX Euler
//!   angles body -> NED: roll right positive, pitch nose-up positive, yaw clockwise from north
//!   (= compass heading).
//! * Screen (navball) coordinates: the unit sphere seen **from behind the aircraft looking forward**,
//!   orthographic projection: `x` right (= body +y, right wing), `y` up (= body -z), `depth` = body
//!   +x (forward). Points with `depth >= 0` are on the visible (front) hemisphere; `x² + y² <= 1`.
//!
//! Resulting instrument behaviour (same as a real aircraft attitude indicator: the aircraft symbol
//! is fixed, sky/ground move opposite to the aircraft):
//! * pitch up by θ: the horizon point straight ahead moves **down** to `y = -sin θ`;
//! * roll right by φ: the horizon rotates **counter-clockwise** on screen - its right end goes up
//!   (`y = +sin φ` at the right rim), its left end goes down (the right wing points into the ground);
//! * the horizon point under the centre is the compass heading (N = 0°, E = 90°); with heading N the
//!   east point is at the right rim.

/// Body attitude: ZYX Euler angles body(FRD) -> world(NED), radians (MAVLink ATTITUDE).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Attitude {
    pub roll: f64,
    pub pitch: f64,
    pub yaw: f64,
}

/// A projected point on the navball.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenPoint {
    /// right, in sphere radii (-1..1)
    pub x: f64,
    /// up, in sphere radii (-1..1)
    pub y: f64,
    /// forward component (body +x); visible hemisphere if >= 0
    pub depth: f64,
}

impl ScreenPoint {
    pub fn visible(&self) -> bool {
        self.depth >= 0.0
    }

    /// Position for a marker: the point itself if visible, otherwise clamped to the rim (radius 1)
    /// in the same screen direction (straight behind -> bottom of the rim). Returns (x, y, visible).
    pub fn marker(&self) -> (f64, f64, bool) {
        if self.visible() {
            return (self.x, self.y, true);
        }
        let r = (self.x * self.x + self.y * self.y).sqrt();
        if r < 1e-9 {
            (0.0, -1.0, false)
        } else {
            (self.x / r, self.y / r, false)
        }
    }
}

/// Row-major 3x3 rotation matrix.
pub type Mat3 = [[f64; 3]; 3];

impl Attitude {
    pub fn new(roll: f64, pitch: f64, yaw: f64) -> Self {
        Self { roll, pitch, yaw }
    }

    /// From MAVLink ATTITUDE values (f32 radians).
    pub fn from_mavlink(roll: f32, pitch: f32, yaw: f32) -> Self {
        Self::new(roll as f64, pitch as f64, yaw as f64)
    }

    /// Rotation body(FRD) -> world(NED): R = Rz(yaw) * Ry(pitch) * Rx(roll).
    /// Columns are the body axes (forward, right, down) expressed in NED.
    pub fn body_to_ned(&self) -> Mat3 {
        let (sr, cr) = self.roll.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    }

    /// World (NED) direction -> body (FRD): Rᵀ·d.
    pub fn ned_to_body(&self, d: [f64; 3]) -> [f64; 3] {
        let r = self.body_to_ned();
        [
            r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2],
            r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2],
            r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2],
        ]
    }

    /// Body (FRD) direction -> world (NED): R·b.
    pub fn body_to_ned_vec(&self, b: [f64; 3]) -> [f64; 3] {
        let r = self.body_to_ned();
        [
            r[0][0] * b[0] + r[0][1] * b[1] + r[0][2] * b[2],
            r[1][0] * b[0] + r[1][1] * b[1] + r[1][2] * b[2],
            r[2][0] * b[0] + r[2][1] * b[1] + r[2][2] * b[2],
        ]
    }

    /// Project a world direction (NED, any length > 0) onto the navball.
    pub fn project_ned(&self, d: [f64; 3]) -> ScreenPoint {
        let n = norm(d);
        let d = if n > 1e-12 {
            [d[0] / n, d[1] / n, d[2] / n]
        } else {
            [1.0, 0.0, 0.0]
        };
        let b = self.ned_to_body(d);
        ScreenPoint {
            x: b[1],
            y: -b[2],
            depth: b[0],
        }
    }

    /// Project a world direction given in ENU.
    pub fn project_enu(&self, d: [f64; 3]) -> ScreenPoint {
        self.project_ned(enu_to_ned(d))
    }

    /// Project a sphere grid point: compass azimuth (rad, 0 = north, clockwise) and elevation
    /// (rad, + above the horizon).
    pub fn project_azel(&self, azimuth: f64, elevation: f64) -> ScreenPoint {
        self.project_ned(azel_to_ned(azimuth, elevation))
    }

    /// Inverse of the projection for a point on the visible hemisphere: screen (x right, y up,
    /// x²+y² <= 1) -> world direction (NED, unit). Used to colour the sky/ground fill.
    pub fn unproject(&self, x: f64, y: f64) -> [f64; 3] {
        let depth = (1.0 - x * x - y * y).max(0.0).sqrt();
        self.body_to_ned_vec([depth, x, -y])
    }

    /// Compass heading in degrees 0..360 (0 = N, 90 = E).
    pub fn heading_deg(&self) -> f64 {
        self.yaw.to_degrees().rem_euclid(360.0)
    }
}

/// Unit NED vector for a compass azimuth (rad, CW from north) and elevation (rad, up positive).
pub fn azel_to_ned(azimuth: f64, elevation: f64) -> [f64; 3] {
    let (se, ce) = elevation.sin_cos();
    let (sa, ca) = azimuth.sin_cos();
    [ce * ca, ce * sa, -se]
}

/// ENU `[east, north, up]` -> NED `[north, east, down]`.
pub fn enu_to_ned(v: [f64; 3]) -> [f64; 3] {
    [v[1], v[0], -v[2]]
}

/// NED `[north, east, down]` -> ENU `[east, north, up]`.
pub fn ned_to_enu(v: [f64; 3]) -> [f64; 3] {
    [v[1], v[0], -v[2]]
}

pub fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Below this speed the prograde marker is hidden (direction is noise).
pub const PROGRADE_MIN_SPEED: f64 = 0.2;
/// Below this distance the goal marker is hidden.
pub const GOAL_MIN_DIST: f64 = 0.1;

/// Prograde direction (NED unit vector) from a velocity in ENU (as in `VehicleState::velocity_enu`,
/// i.e. LOCAL_POSITION_NED converted). None below [`PROGRADE_MIN_SPEED`].
pub fn prograde_from_enu_velocity(v_enu: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm(v_enu);
    if n.is_nan() || n < PROGRADE_MIN_SPEED {
        return None;
    }
    let d = enu_to_ned(v_enu);
    Some([d[0] / n, d[1] / n, d[2] / n])
}

/// Direction (NED unit vector) from the vehicle position to the autonomy goal, both PX4 local ENU.
/// A 2-element goal (x, y) gives a horizontal direction. None when the goal is malformed or closer
/// than [`GOAL_MIN_DIST`].
pub fn goal_direction_enu(position_enu: [f64; 3], goal_enu: &[f64]) -> Option<[f64; 3]> {
    if goal_enu.len() < 2 || goal_enu.iter().any(|g| !g.is_finite()) {
        return None;
    }
    let gz = goal_enu.get(2).copied().unwrap_or(position_enu[2]);
    let d = [
        goal_enu[0] - position_enu[0],
        goal_enu[1] - position_enu[1],
        gz - position_enu[2],
    ];
    let n = norm(d);
    if n.is_nan() || n < GOAL_MIN_DIST {
        return None;
    }
    let d = enu_to_ned(d);
    Some([d[0] / n, d[1] / n, d[2] / n])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    const EPS: f64 = 1e-9;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn deg(d: f64) -> f64 {
        d.to_radians()
    }

    #[test]
    fn level_heading_north_puts_north_horizon_at_centre() {
        let a = Attitude::default();
        let p = a.project_azel(0.0, 0.0);
        assert!(close(p.x, 0.0) && close(p.y, 0.0) && close(p.depth, 1.0));
        // east on the right rim, west on the left rim, up at the top, south behind
        let e = a.project_azel(FRAC_PI_2, 0.0);
        assert!(close(e.x, 1.0) && close(e.y, 0.0) && e.visible());
        let w = a.project_azel(-FRAC_PI_2, 0.0);
        assert!(close(w.x, -1.0) && close(w.y, 0.0));
        let up = a.project_ned([0.0, 0.0, -1.0]);
        assert!(close(up.x, 0.0) && close(up.y, 1.0));
        assert!(!a.project_azel(PI, 0.0).visible());
        // +10 deg pitch-ladder mark above the centre
        let l10 = a.project_azel(0.0, deg(10.0));
        assert!(close(l10.y, deg(10.0).sin()) && close(l10.x, 0.0));
    }

    #[test]
    fn pitch_up_moves_horizon_down() {
        let a = Attitude::new(0.0, deg(20.0), 0.0);
        let p = a.project_azel(0.0, 0.0);
        assert!(close(p.x, 0.0));
        assert!(close(p.y, -deg(20.0).sin()), "y {}", p.y);
        assert!(p.y < 0.0);
        // the +20 deg ladder mark is now at the centre
        let l20 = a.project_azel(0.0, deg(20.0));
        assert!(close(l20.x, 0.0) && close(l20.y, 0.0));
        // pitch down: horizon moves up
        let b = Attitude::new(0.0, deg(-15.0), 0.0);
        assert!(close(b.project_azel(0.0, 0.0).y, deg(15.0).sin()));
    }

    #[test]
    fn roll_right_rotates_horizon_counter_clockwise() {
        // right wing down: the horizon's right end rises, its left end sinks (sky/ground rotate
        // opposite to the aircraft, like a real attitude indicator)
        let phi = deg(30.0);
        let a = Attitude::new(phi, 0.0, 0.0);
        let right = a.project_azel(FRAC_PI_2, 0.0); // east, right of the nose at heading N
        let left = a.project_azel(-FRAC_PI_2, 0.0);
        assert!(close(right.x, phi.cos()) && close(right.y, phi.sin()));
        assert!(right.y > 0.0 && left.y < 0.0);
        assert!(close(left.x, -phi.cos()) && close(left.y, -phi.sin()));
        // the horizon still passes through the centre (only roll)
        let c = a.project_azel(0.0, 0.0);
        assert!(close(c.x, 0.0) && close(c.y, 0.0));
        // screen angle of the horizon line = +phi (counter-clockwise)
        let ang = (right.y - left.y).atan2(right.x - left.x);
        assert!(close(ang, phi));
        // the zenith (top of the sky) tilts to the left of the top of the ball
        let up = a.project_ned([0.0, 0.0, -1.0]);
        assert!(up.x < 0.0 && close(up.x, -phi.sin()) && close(up.y, phi.cos()));
    }

    #[test]
    fn heading_east_puts_east_horizon_at_centre() {
        let a = Attitude::new(0.0, 0.0, FRAC_PI_2);
        let e = a.project_azel(FRAC_PI_2, 0.0);
        assert!(close(e.x, 0.0) && close(e.y, 0.0) && close(e.depth, 1.0));
        // north is now on the left rim, south on the right
        let n = a.project_azel(0.0, 0.0);
        assert!(close(n.x, -1.0) && close(n.y, 0.0));
        let s = a.project_azel(PI, 0.0);
        assert!(close(s.x, 1.0));
        assert!(close(a.heading_deg(), 90.0));
        assert!(close(
            Attitude::new(0.0, 0.0, -FRAC_PI_2).heading_deg(),
            270.0
        ));
    }

    #[test]
    fn unproject_inverts_project() {
        let a = Attitude::new(deg(17.0), deg(-23.0), deg(141.0));
        for &(az, el) in &[(0.3, 0.1), (2.5, -0.4), (2.3, 0.0), (-1.0, 1.2)] {
            let p = a.project_azel(az, el);
            if !p.visible() {
                continue;
            }
            let d = a.unproject(p.x, p.y);
            let t = azel_to_ned(az, el);
            for i in 0..3 {
                assert!((d[i] - t[i]).abs() < 1e-9, "{d:?} vs {t:?}");
            }
        }
        // centre of the ball is the nose direction
        let nose = a.unproject(0.0, 0.0);
        let p = a.project_ned(nose);
        assert!(close(p.x, 0.0) && close(p.y, 0.0));
    }

    #[test]
    fn rotation_is_orthonormal() {
        let r = Attitude::new(0.4, -0.7, 2.0).body_to_ned();
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| r[k][i] * r[k][j]).sum();
                assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < EPS);
            }
        }
    }

    #[test]
    fn enu_ned_velocity_conversion() {
        // LOCAL_POSITION_NED vx (north) = 1, vy (east) = 2, vz (down) = 3 -> ENU as in mav/core.rs
        let (vx, vy, vz) = (1.0, 2.0, 3.0);
        let enu = [vy, vx, -vz];
        assert_eq!(enu_to_ned(enu), [vx, vy, vz]);
        assert_eq!(ned_to_enu([vx, vy, vz]), enu);
        // climbing in ENU (+z up) is negative NED down
        assert_eq!(enu_to_ned([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0]);
    }

    #[test]
    fn prograde_markers() {
        let level = Attitude::default();
        // flying north (ENU +y) at level flight, heading N: prograde at the centre
        let d = prograde_from_enu_velocity([0.0, 2.0, 0.0]).unwrap();
        let p = level.project_ned(d);
        assert!(close(p.x, 0.0) && close(p.y, 0.0) && p.visible());
        // heading E, flying east (ENU +x): centre again
        let east = Attitude::new(0.0, 0.0, FRAC_PI_2);
        let p = east.project_ned(prograde_from_enu_velocity([1.5, 0.0, 0.0]).unwrap());
        assert!(close(p.x, 0.0) && close(p.y, 0.0));
        // climbing forward at 45 deg: marker above centre
        let p = level.project_ned(prograde_from_enu_velocity([0.0, 1.0, 1.0]).unwrap());
        assert!(close(p.y, 0.5f64.sqrt()) && p.y > 0.0);
        // sliding right: marker right of centre
        let p = level.project_ned(prograde_from_enu_velocity([1.0, 0.0, 0.0]).unwrap());
        assert!(close(p.x, 1.0));
        // hidden when (almost) stationary
        assert!(prograde_from_enu_velocity([0.1, 0.1, 0.0]).is_none());
        assert!(prograde_from_enu_velocity([f64::NAN, 0.0, 0.0]).is_none());
        // flying backwards: behind, clamped to the rim
        let p = level.project_ned(prograde_from_enu_velocity([0.0, -1.0, 0.0]).unwrap());
        assert!(!p.visible());
        let (x, y, vis) = p.marker();
        assert!(!vis && close((x * x + y * y).sqrt(), 1.0));
    }

    #[test]
    fn goal_markers() {
        let level = Attitude::default();
        let pos = [1.0, 2.0, 1.5];
        // goal straight left (west at heading N) -> left edge
        let d = goal_direction_enu(pos, &[-4.0, 2.0, 1.5]).unwrap();
        let p = level.project_ned(d);
        assert!(close(p.x, -1.0) && close(p.y, 0.0), "{p:?}");
        // goal straight ahead (north) -> centre
        let p = level.project_ned(goal_direction_enu(pos, &[1.0, 12.0, 1.5]).unwrap());
        assert!(close(p.x, 0.0) && close(p.y, 0.0));
        // 2-element goal: horizontal direction
        let p = level.project_ned(goal_direction_enu(pos, &[1.0, 7.0]).unwrap());
        assert!(close(p.y, 0.0) && close(p.depth, 1.0));
        // goal below and ahead -> below centre
        let p = level.project_ned(goal_direction_enu(pos, &[1.0, 3.0, 0.5]).unwrap());
        assert!(p.y < 0.0 && close(p.y, -0.5f64.sqrt()));
        // reached / malformed
        assert!(goal_direction_enu(pos, &[1.0, 2.0, 1.5]).is_none());
        assert!(goal_direction_enu(pos, &[1.0]).is_none());
        // goal behind (south) with heading N -> not visible, rim marker
        let p = level.project_ned(goal_direction_enu(pos, &[1.0, -5.0, 1.5]).unwrap());
        assert!(!p.visible());
        assert_eq!(p.marker(), (0.0, -1.0, false));
    }

    #[test]
    fn combined_roll_pitch_keeps_rim_inside_unit_disk() {
        let a = Attitude::new(deg(35.0), deg(12.0), deg(250.0));
        for i in 0..72 {
            let p = a.project_azel(deg(i as f64 * 5.0), 0.0);
            assert!(p.x * p.x + p.y * p.y <= 1.0 + EPS);
        }
        // heading under the centre at the horizon: with pitch the horizon point at azimuth=heading
        // stays on the vertical centre line when roll is 0
        let b = Attitude::new(0.0, deg(12.0), deg(250.0));
        let p = b.project_azel(deg(250.0), 0.0);
        assert!(close(p.x, 0.0) && p.y < 0.0);
    }
}
