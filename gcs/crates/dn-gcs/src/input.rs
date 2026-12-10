//! Virtual sticks from the keyboard (egui input) and a gamepad (gilrs).

use dn_gcs_core::sticks::{from_gamepad, from_keys, Keys};
use egui::Key;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    None,
    Keyboard,
    Gamepad,
}

pub struct Input {
    pub keyboard: bool,
    pub gamepad: bool,
    pub source: Source,
    pub sticks: [f32; 4],
    pub gamepad_name: Option<String>,
    pad_moved: bool,
    #[cfg(feature = "gamepad")]
    gilrs: Option<gilrs::Gilrs>,
    pub gamepad_error: Option<String>,
}

impl Input {
    pub fn new() -> Self {
        #[cfg(feature = "gamepad")]
        let (gilrs, err) = match gilrs::Gilrs::new() {
            Ok(g) => (Some(g), None),
            Err(e) => (None, Some(format!("gamepad support unavailable: {e}"))),
        };
        #[cfg(not(feature = "gamepad"))]
        let err = Some("built without gamepad support".to_string());
        Self {
            keyboard: false,
            gamepad: true,
            source: Source::None,
            sticks: [0.0, 0.0, 0.5, 0.0],
            gamepad_name: None,
            pad_moved: false,
            #[cfg(feature = "gamepad")]
            gilrs,
            gamepad_error: err,
        }
    }

    /// Returns Some(sticks) when a source is active this frame (then they are sent), None otherwise
    /// (the link falls back to neutral after 0.5 s, like the web GCS).
    /// Priority: keyboard with a stick key held > a gamepad that has moved a stick > keyboard neutral.
    /// HID devices that only claim to be joysticks (e.g. a keyboard's "System Control" interface, seen
    /// on the workstation) are ignored, and a pad only counts after one of its axes moved.
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<[f32; 4]> {
        let mut out = None;
        self.source = Source::None;
        let keys = if self.keyboard && !ctx.wants_keyboard_input() {
            Some(ctx.input(|i| Keys {
                forward: i.key_down(Key::W),
                back: i.key_down(Key::S),
                left: i.key_down(Key::A),
                right: i.key_down(Key::D),
                yaw_left: i.key_down(Key::Q),
                yaw_right: i.key_down(Key::E),
                up: i.key_down(Key::R) || i.key_down(Key::ArrowUp),
                down: i.key_down(Key::F) || i.key_down(Key::ArrowDown),
                boost: i.modifiers.shift,
            }))
        } else {
            None
        };
        let key_held = keys
            .as_ref()
            .map(|k| {
                k.forward
                    || k.back
                    || k.left
                    || k.right
                    || k.yaw_left
                    || k.yaw_right
                    || k.up
                    || k.down
            })
            .unwrap_or(false);
        #[cfg(feature = "gamepad")]
        if let Some(g) = self.gilrs.as_mut() {
            while let Some(ev) = g.next_event() {
                if let gilrs::EventType::AxisChanged(_, v, _) = ev.event {
                    if v.abs() > 0.3 {
                        self.pad_moved = true;
                    }
                }
            }
            let pad = g
                .gamepads()
                .find(|(_, p)| p.is_connected() && is_real_gamepad(p.name()));
            self.gamepad_name = pad.as_ref().map(|(_, p)| p.name().to_string());
            if self.gamepad && self.pad_moved && !key_held {
                if let Some((_, p)) = pad {
                    use gilrs::Axis;
                    let s = from_gamepad(
                        p.value(Axis::LeftStickX),
                        p.value(Axis::LeftStickY),
                        p.value(Axis::RightStickX),
                        p.value(Axis::RightStickY),
                    );
                    out = Some(s);
                    self.source = Source::Gamepad;
                }
            }
        }
        if out.is_none() {
            if let Some(k) = keys {
                out = Some(from_keys(&k));
                self.source = Source::Keyboard;
            }
        }
        self.sticks = out.unwrap_or([0.0, 0.0, 0.5, 0.0]);
        out
    }
}

/// Joystick-class HID interfaces of keyboards/mice are not gamepads.
pub fn is_real_gamepad(name: &str) -> bool {
    let n = name.to_lowercase();
    ![
        "keyboard",
        "system control",
        "consumer control",
        "mouse",
        "keychron",
    ]
    .iter()
    .any(|w| n.contains(w))
}

#[cfg(test)]
mod tests {
    #[test]
    fn keyboard_hid_is_not_a_gamepad() {
        assert!(!super::is_real_gamepad(
            "Keychron Keychron K5 Version 2 System Control"
        ));
        assert!(super::is_real_gamepad("Xbox Wireless Controller"));
    }
}
