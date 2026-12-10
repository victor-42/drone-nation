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

// ---------------------------------------------------------------------------------- keyboard state

/// The keys of the keyboard stick mapping (GUI-toolkit independent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StickKey {
    W,
    S,
    A,
    D,
    Q,
    E,
    R,
    F,
    Up,
    Down,
}

/// Keyboard sticks fall back to neutral when no key press / auto-repeat event arrived for this long while
/// a stick key is still considered down. A held key auto-repeats (X11 default: first repeat after 500 ms,
/// then every 30 ms), so a real hold keeps refreshing; a lost key-up (no further events) is cut off here.
pub const KEY_WATCHDOG_S: f64 = 0.6;

/// Keyboard stick state machine: which stick keys are held, fed with the GUI's key events.
///
/// Safety rules (a missed key-up once kept a full stick for 40 s):
/// * a key is held only between its press and its release, AND only while the GUI toolkit still reports
///   it down (`tick`'s `os_down`), AND only while key events keep arriving (`KEY_WATCHDOG_S`);
/// * the release is matched by the logical key AND by the physical key that pressed it (a modifier
///   pressed/released in between can change the logical key of the release);
/// * window focus loss, a focused text field or switching keyboard sticks off release everything.
#[derive(Debug, Default, Clone)]
pub struct KeyboardState {
    down: std::collections::BTreeMap<StickKey, f64>,
    /// physical key -> logical stick key it pressed
    by_physical: std::collections::BTreeMap<StickKey, StickKey>,
    last_event: f64,
    /// number of watchdog cut-offs (a stick key still down without key events for > KEY_WATCHDOG_S)
    pub watchdog_trips: u64,
}

impl KeyboardState {
    pub fn new() -> Self {
        Self::default()
    }

    /// A key event. `key` = the logical key (None if it is no stick key), `physical` = the physical key.
    pub fn on_key(
        &mut self,
        key: Option<StickKey>,
        physical: Option<StickKey>,
        pressed: bool,
        now: f64,
    ) {
        if pressed {
            // any press / auto-repeat refreshes the watchdog (only the last pressed key auto-repeats)
            self.last_event = now;
            if let Some(k) = key {
                self.down.insert(k, now);
                if let Some(p) = physical {
                    self.by_physical.insert(p, k);
                }
            }
        } else {
            if let Some(k) = key {
                self.down.remove(&k);
            }
            if let Some(p) = physical {
                if let Some(k) = self.by_physical.remove(&p) {
                    self.down.remove(&k);
                }
            }
        }
    }

    pub fn release_all(&mut self) {
        self.down.clear();
        self.by_physical.clear();
    }

    pub fn any_down(&self) -> bool {
        !self.down.is_empty()
    }

    /// Per frame: drop keys the toolkit no longer reports down, apply the watchdog. Returns the held keys
    /// as stick `Keys` (`boost` = Shift) and whether the watchdog cut off just now.
    pub fn tick(
        &mut self,
        now: f64,
        shift: bool,
        os_down: impl Fn(StickKey) -> bool,
    ) -> (Keys, bool) {
        self.down.retain(|k, _| os_down(*k));
        let mut tripped = false;
        if !self.down.is_empty() && now - self.last_event > KEY_WATCHDOG_S {
            self.release_all();
            self.watchdog_trips += 1;
            tripped = true;
        }
        let h = |k: StickKey| self.down.contains_key(&k);
        let keys = Keys {
            forward: h(StickKey::W),
            back: h(StickKey::S),
            left: h(StickKey::A),
            right: h(StickKey::D),
            yaw_left: h(StickKey::Q),
            yaw_right: h(StickKey::E),
            up: h(StickKey::R) || h(StickKey::Up),
            down: h(StickKey::F) || h(StickKey::Down),
            boost: shift,
        };
        (keys, tripped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_down(_: StickKey) -> bool {
        true
    }

    #[test]
    fn press_release_gives_stick_then_neutral() {
        let mut k = KeyboardState::new();
        k.on_key(Some(StickKey::D), Some(StickKey::D), true, 0.0);
        let (keys, _) = k.tick(0.05, true, all_down);
        assert_eq!(from_keys(&keys), [0.0, 1.0, 0.5, 0.0]);
        k.on_key(Some(StickKey::D), Some(StickKey::D), false, 0.3);
        let (keys, trip) = k.tick(0.35, true, all_down);
        assert!(is_neutral(&from_keys(&keys)) && !trip);
    }

    #[test]
    fn shift_changes_nothing_but_the_deflection() {
        // Shift held around the key, released before or after the key: same release handling
        for shift_released_first in [false, true] {
            let mut k = KeyboardState::new();
            k.on_key(Some(StickKey::D), Some(StickKey::D), true, 0.0);
            assert_eq!(from_keys(&k.tick(0.1, true, all_down).0)[1], 1.0);
            let shift = !shift_released_first;
            assert_eq!(
                from_keys(&k.tick(0.2, shift, all_down).0)[1],
                if shift { 1.0 } else { 0.75 }
            );
            k.on_key(Some(StickKey::D), Some(StickKey::D), false, 0.3);
            assert!(is_neutral(&from_keys(&k.tick(0.31, false, all_down).0)));
        }
    }

    #[test]
    fn release_matched_by_physical_key() {
        // the release arrives with another (or no) logical key, e.g. a layout/modifier change in between
        let mut k = KeyboardState::new();
        k.on_key(Some(StickKey::D), Some(StickKey::D), true, 0.0);
        k.on_key(None, Some(StickKey::D), false, 0.2);
        assert!(!k.any_down());
        let (keys, _) = k.tick(0.25, false, all_down);
        assert!(is_neutral(&from_keys(&keys)));
    }

    #[test]
    fn toolkit_key_up_releases() {
        let mut k = KeyboardState::new();
        k.on_key(Some(StickKey::W), Some(StickKey::W), true, 0.0);
        let (keys, _) = k.tick(0.1, false, |_| false);
        assert!(!keys.any() && !k.any_down());
    }

    #[test]
    fn watchdog_cuts_a_lost_key_up() {
        let mut k = KeyboardState::new();
        k.on_key(Some(StickKey::D), Some(StickKey::D), true, 0.0);
        // a real hold auto-repeats: still deflected after 1.3 s
        let mut t = 0.0;
        while t < 1.3 {
            t += 0.03;
            k.on_key(Some(StickKey::D), Some(StickKey::D), true, t);
            assert!(k.tick(t, true, all_down).0.right);
        }
        // the key-up is lost and no events arrive: neutral within the watchdog time, and it stays neutral
        let (keys, trip) = k.tick(t + 0.5, true, all_down);
        assert!(keys.right && !trip);
        let (keys, trip) = k.tick(t + KEY_WATCHDOG_S + 0.05, true, all_down);
        assert!(!keys.any() && trip);
        assert_eq!(k.watchdog_trips, 1);
        let (keys, trip) = k.tick(t + 40.0, true, all_down);
        assert!(!keys.any() && !trip);
        // a new press works again
        k.on_key(Some(StickKey::D), Some(StickKey::D), true, t + 41.0);
        assert!(k.tick(t + 41.05, false, all_down).0.right);
    }

    #[test]
    fn first_autorepeat_delay_does_not_trip() {
        // X11 default: first auto-repeat 500 ms after the press
        let mut k = KeyboardState::new();
        k.on_key(Some(StickKey::W), Some(StickKey::W), true, 0.0);
        assert!(k.tick(0.52, false, all_down).0.forward);
        k.on_key(Some(StickKey::W), Some(StickKey::W), true, 0.53);
        assert!(k.tick(0.9, false, all_down).0.forward);
    }

    #[test]
    fn two_keys_one_repeating_keeps_both() {
        // only the last pressed key auto-repeats; it refreshes the other held key too
        let mut k = KeyboardState::new();
        k.on_key(Some(StickKey::W), Some(StickKey::W), true, 0.0);
        k.on_key(Some(StickKey::D), Some(StickKey::D), true, 0.2);
        let mut t = 0.2;
        while t < 2.0 {
            t += 0.03;
            k.on_key(Some(StickKey::D), Some(StickKey::D), true, t);
        }
        let (keys, _) = k.tick(t, false, all_down);
        assert!(keys.forward && keys.right);
        k.on_key(Some(StickKey::W), Some(StickKey::W), false, t);
        let (keys, _) = k.tick(t + 0.01, false, all_down);
        assert!(!keys.forward && keys.right);
    }

    #[test]
    fn release_all_on_focus_loss() {
        let mut k = KeyboardState::new();
        k.on_key(Some(StickKey::Q), Some(StickKey::Q), true, 0.0);
        k.on_key(Some(StickKey::R), Some(StickKey::R), true, 0.0);
        k.release_all();
        let (keys, trip) = k.tick(0.1, false, all_down);
        assert!(!keys.any() && !trip);
    }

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
