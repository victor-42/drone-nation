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
            #[cfg(feature = "gamepad")]
            gilrs,
            gamepad_error: err,
        }
    }

    /// Returns Some(sticks) when a source is active this frame (then they are sent), None otherwise
    /// (the link falls back to neutral after 0.5 s, like the web GCS).
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<[f32; 4]> {
        let mut out = None;
        self.source = Source::None;
        #[cfg(feature = "gamepad")]
        if let Some(g) = self.gilrs.as_mut() {
            while g.next_event().is_some() {}
            let pad = g.gamepads().find(|(_, p)| p.is_connected());
            self.gamepad_name = pad.as_ref().map(|(_, p)| p.name().to_string());
            if self.gamepad {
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
        if out.is_none() && self.keyboard && !ctx.wants_keyboard_input() {
            let k = ctx.input(|i| Keys {
                forward: i.key_down(Key::W),
                back: i.key_down(Key::S),
                left: i.key_down(Key::A),
                right: i.key_down(Key::D),
                yaw_left: i.key_down(Key::Q),
                yaw_right: i.key_down(Key::E),
                up: i.key_down(Key::R) || i.key_down(Key::ArrowUp),
                down: i.key_down(Key::F) || i.key_down(Key::ArrowDown),
                boost: i.modifiers.shift,
            });
            out = Some(from_keys(&k));
            self.source = Source::Keyboard;
        }
        self.sticks = out.unwrap_or([0.0, 0.0, 0.5, 0.0]);
        out
    }
}
