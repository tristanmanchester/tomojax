//! Sends a pointer script to a Wayland compositor through the wlroots virtual-pointer
//! protocol, as a hand on a mouse would, for timing Studio's real window:
//!
//!     WAYLAND_DISPLAY=wayland-2 cargo run --release --example wayland_input -- \
//!         script.json 1440x900
//!
//! The script is a list of timed events, in seconds and output pixels:
//! `{"t": 1.0, "type": "move", "x": 700, "y": 450}`,
//! `{"t": 1.0, "type": "drag", "x": 700, "y": 450, "dx": 200, "dy": 0, "dur": 0.5}` (with
//! `"button": "middle"` to pan) and `{"t": 1.0, "type": "wheel", "x": 700, "y": 450, "dy": 120}`
//! (120 a notch, positive rolling towards you). Linux only; the compositor must offer
//! `zwlr_virtual_pointer_manager_v1` (Hyprland, Sway and other wlroots compositors do).
#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux::run() {
        eprintln!("wayland_input: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("wayland_input runs on Linux only");
}

#[cfg(target_os = "linux")]
mod linux {
    use std::time::{Duration, Instant};

    use serde_json::Value;
    use wayland_client::protocol::{wl_pointer, wl_registry, wl_seat};
    use wayland_client::{Connection, Dispatch, QueueHandle, globals::GlobalListContents};
    use wayland_protocols_wlr::virtual_pointer::v1::client::{
        zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1 as Manager,
        zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1 as Pointer,
    };

    const LEFT: u32 = 0x110;
    const MIDDLE: u32 = 0x112;

    struct State;

    impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
        fn event(
            _: &mut Self,
            _: &wl_registry::WlRegistry,
            _: wl_registry::Event,
            _: &GlobalListContents,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }
    wayland_client::delegate_noop!(State: ignore wl_seat::WlSeat);
    wayland_client::delegate_noop!(State: Manager);
    wayland_client::delegate_noop!(State: Pointer);

    /// One pointer action at a time from the start of the script.
    enum Step {
        Move([f64; 2]),
        Button(u32, bool),
        Wheel(f64),
    }

    fn steps(script: &[Value]) -> Result<Vec<(f64, Step)>, String> {
        let mut steps = Vec::new();
        for event in script {
            let number = |key: &str| event[key].as_f64().unwrap_or(0.);
            let (t, at) = (number("t"), [number("x"), number("y")]);
            match event["type"].as_str() {
                Some("move") => steps.push((t, Step::Move(at))),
                Some("wheel") => {
                    steps.push((t, Step::Move(at)));
                    steps.push((t, Step::Wheel(number("dy"))));
                }
                Some("drag") => {
                    let button = if event["button"] == "middle" {
                        MIDDLE
                    } else {
                        LEFT
                    };
                    let (d, dur) = ([number("dx"), number("dy")], number("dur").max(0.01));
                    steps.push((t, Step::Move(at)));
                    steps.push((t, Step::Button(button, true)));
                    // Mouse reports arrive about every 8 ms.
                    let moves = (dur / 0.008).ceil() as usize;
                    for i in 1..=moves {
                        let f = i as f64 / moves as f64;
                        let to = [at[0] + d[0] * f, at[1] + d[1] * f];
                        steps.push((t + dur * f, Step::Move(to)));
                    }
                    steps.push((t + dur, Step::Button(button, false)));
                }
                other => return Err(format!("unknown event type {other:?}")),
            }
        }
        steps.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(steps)
    }

    pub fn run() -> Result<(), String> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let [script, extent] = args.as_slice() else {
            return Err("usage: wayland_input SCRIPT.json WIDTHxHEIGHT".into());
        };
        let script: Vec<Value> =
            serde_json::from_slice(&std::fs::read(script).map_err(|e| format!("{script}: {e}"))?)
                .map_err(|e| e.to_string())?;
        let (w, h) = extent
            .split_once('x')
            .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
            .ok_or("the extent is WIDTHxHEIGHT in output pixels")?;
        let connection = Connection::connect_to_env().map_err(|e| e.to_string())?;
        let (globals, mut queue) =
            wayland_client::globals::registry_queue_init::<State>(&connection)
                .map_err(|e| e.to_string())?;
        let qh = queue.handle();
        let seat: wl_seat::WlSeat = globals.bind(&qh, 1..=1, ()).map_err(|e| e.to_string())?;
        let manager: Manager = globals
            .bind(&qh, 1..=2, ())
            .map_err(|_| "the compositor offers no virtual pointer")?;
        let pointer = manager.create_virtual_pointer(Some(&seat), &qh, ());
        let start = Instant::now();
        for (t, step) in steps(&script)? {
            if let Some(wait) = Duration::from_secs_f64(t).checked_sub(start.elapsed()) {
                std::thread::sleep(wait);
            }
            let time = start.elapsed().as_millis() as u32;
            match step {
                Step::Move([x, y]) => pointer.motion_absolute(time, x as u32, y as u32, w, h),
                Step::Button(button, down) => pointer.button(
                    time,
                    button,
                    if down {
                        wl_pointer::ButtonState::Pressed
                    } else {
                        wl_pointer::ButtonState::Released
                    },
                ),
                Step::Wheel(dy) => {
                    // One notch is 15 scroll units and one discrete step.
                    let notches = dy / 120.;
                    pointer.axis_source(wl_pointer::AxisSource::Wheel);
                    pointer.axis_discrete(
                        time,
                        wl_pointer::Axis::VerticalScroll,
                        notches * 15.,
                        notches.round() as i32,
                    );
                }
            }
            pointer.frame();
            connection.flush().map_err(|e| e.to_string())?;
        }
        pointer.destroy();
        queue.roundtrip(&mut State).map_err(|e| e.to_string())?;
        Ok(())
    }
}
