//! Virtual sticks: keyboard and gamepad -> MANUAL_CONTROL axes (same mapping as the web GCS).
//! Output: x forward, y right, r yaw right in [-1, 1]; z thrust in [0, 1] with 0.5 = hold altitude.

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Keys {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub yaw_left: bool,
    pub yaw_right: bool,
    pub up: bool,
    pub down: bool,
    /// full stick instead of 75 %
    pub boost: bool,
}

impl Keys {
    pub fn any(&self) -> bool {
        self.forward
            || self.back
            || self.left
            || self.right
            || self.yaw_left
            || self.yaw_right
            || self.up
            || self.down
    }
}

/// Keyboard: W/S forward/back, A/D left/right, Q/E yaw, R/F (or arrows) up/down, Shift = full stick.
pub fn from_keys(k: &Keys) -> [f32; 4] {
    let f = if k.boost { 1.0 } else { 0.75 };
    let b = |v: bool| if v { 1.0f32 } else { 0.0 };
    [
        f * (b(k.forward) - b(k.back)),
        f * (b(k.right) - b(k.left)),
        0.5 + 0.35 * (b(k.up) - b(k.down)),
        f * (b(k.yaw_right) - b(k.yaw_left)),
    ]
}

pub const DEADZONE: f32 = 0.08;

fn dz(v: f32) -> f32 {
    if v.abs() < DEADZONE {
        0.0
    } else {
        v.clamp(-1.0, 1.0)
    }
}

/// Gamepad in mode 2 (axes up/right positive, as gilrs reports them): left stick = throttle (up) /
/// yaw, right stick = pitch (up = forward) / roll.
pub fn from_gamepad(left_x: f32, left_y: f32, right_x: f32, right_y: f32) -> [f32; 4] {
    [dz(right_y), dz(right_x), 0.5 + 0.5 * dz(left_y), dz(left_x)]
}

pub fn is_neutral(s: &[f32; 4]) -> bool {
    s[0] == 0.0 && s[1] == 0.0 && (s[2] - 0.5).abs() < 1e-6 && s[3] == 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_mapping_matches_web_gcs() {
        assert_eq!(from_keys(&Keys::default()), [0.0, 0.0, 0.5, 0.0]);
        let k = Keys {
            forward: true,
            right: true,
            up: true,
            ..Default::default()
        };
        assert_eq!(from_keys(&k), [0.75, 0.75, 0.85, 0.0]);
        let k = Keys {
            back: true,
            yaw_left: true,
            down: true,
            boost: true,
            ..Default::default()
        };
        let s = from_keys(&k);
        assert_eq!([s[0], s[3]], [-1.0, -1.0]);
        assert!((s[2] - 0.15).abs() < 1e-6);
    }

    #[test]
    fn gamepad_deadzone_and_mode2() {
        assert!(is_neutral(&from_gamepad(0.05, -0.05, 0.02, 0.07)));
        let s = from_gamepad(0.5, 1.0, -0.3, 0.9);
        assert_eq!(s, [0.9, -0.3, 1.0, 0.5]);
    }
}
