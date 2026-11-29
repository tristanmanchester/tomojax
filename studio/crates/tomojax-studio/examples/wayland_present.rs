//! A reference for Studio's latency log: a plain Wayland window that redraws a CPU buffer on
//! every frame callback and reports, through `wp_presentation`, how long each commit took to
//! reach the screen. Whatever it measures belongs to the compositor, since the window does no
//! GPU work of its own:
//!
//!     WAYLAND_DISPLAY=wayland-1 cargo run --release --example wayland_present -- full 4
//!
//! `full` repaints and damages the whole window each frame, as turning the 3D view does;
//! `small` damages a 64-pixel square, as moving a crosshair does. The second argument is the
//! number of seconds to run. Prints one JSON line. Linux only.
#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux::run() {
        eprintln!("wayland_present: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("wayland_present runs on Linux only");
}

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::HashMap;
    use std::os::fd::AsFd;
    use std::os::unix::fs::FileExt;

    use wayland_client::protocol::{
        wl_buffer, wl_callback, wl_compositor, wl_registry, wl_shm, wl_shm_pool, wl_surface,
    };
    use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, globals::GlobalListContents};
    use wayland_protocols::wp::presentation_time::client::{
        wp_presentation::{self, WpPresentation},
        wp_presentation_feedback::{self, WpPresentationFeedback},
    };
    use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

    const W: i32 = 1200;
    const H: i32 = 800;

    fn monotonic_ns() -> i128 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `t` is a valid timespec for clock_gettime to fill.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
        t.tv_sec as i128 * 1_000_000_000 + t.tv_nsec as i128
    }

    #[derive(Default)]
    struct State {
        configured: bool,
        closed: bool,
        frame_due: bool,
        clock: Option<u32>,
        commits: HashMap<u32, i128>,
        latencies: Vec<f64>,
        callbacks: Vec<i128>,
        discarded: usize,
    }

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
    wayland_client::delegate_noop!(State: ignore wl_compositor::WlCompositor);
    wayland_client::delegate_noop!(State: ignore wl_surface::WlSurface);
    wayland_client::delegate_noop!(State: ignore wl_shm::WlShm);
    wayland_client::delegate_noop!(State: ignore wl_shm_pool::WlShmPool);
    wayland_client::delegate_noop!(State: ignore wl_buffer::WlBuffer);

    impl Dispatch<xdg_wm_base::XdgWmBase, ()> for State {
        fn event(
            _: &mut Self,
            base: &xdg_wm_base::XdgWmBase,
            event: xdg_wm_base::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_wm_base::Event::Ping { serial } = event {
                base.pong(serial);
            }
        }
    }
    impl Dispatch<xdg_surface::XdgSurface, ()> for State {
        fn event(
            state: &mut Self,
            surface: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                surface.ack_configure(serial);
                state.configured = true;
            }
        }
    }
    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for State {
        fn event(
            state: &mut Self,
            _: &xdg_toplevel::XdgToplevel,
            event: xdg_toplevel::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_toplevel::Event::Close = event {
                state.closed = true;
            }
        }
    }
    impl Dispatch<wl_callback::WlCallback, ()> for State {
        fn event(
            state: &mut Self,
            _: &wl_callback::WlCallback,
            event: wl_callback::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wl_callback::Event::Done { .. } = event {
                state.frame_due = true;
                state.callbacks.push(monotonic_ns());
            }
        }
    }
    impl Dispatch<WpPresentation, ()> for State {
        fn event(
            state: &mut Self,
            _: &WpPresentation,
            event: wp_presentation::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wp_presentation::Event::ClockId { clk_id } = event {
                state.clock = Some(clk_id);
            }
        }
    }
    impl Dispatch<WpPresentationFeedback, ()> for State {
        fn event(
            state: &mut Self,
            feedback: &WpPresentationFeedback,
            event: wp_presentation_feedback::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            let id = feedback.id().protocol_id();
            match event {
                wp_presentation_feedback::Event::Presented {
                    tv_sec_hi,
                    tv_sec_lo,
                    tv_nsec,
                    ..
                } => {
                    let seconds = ((tv_sec_hi as i128) << 32) | tv_sec_lo as i128;
                    let at = seconds * 1_000_000_000 + tv_nsec as i128;
                    if let Some(commit) = state.commits.remove(&id) {
                        state.latencies.push((at - commit) as f64 / 1e6);
                    }
                }
                wp_presentation_feedback::Event::Discarded => {
                    state.commits.remove(&id);
                    state.discarded += 1;
                }
                _ => {}
            }
        }
    }

    pub fn run() -> Result<(), String> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let full = args.first().is_none_or(|a| a == "full");
        let seconds: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4.);
        let connection = Connection::connect_to_env().map_err(|e| e.to_string())?;
        let (globals, mut queue) =
            wayland_client::globals::registry_queue_init::<State>(&connection)
                .map_err(|e| e.to_string())?;
        let qh = queue.handle();
        let error = |e: wayland_client::globals::BindError| e.to_string();
        let compositor: wl_compositor::WlCompositor =
            globals.bind(&qh, 4..=6, ()).map_err(error)?;
        let shm: wl_shm::WlShm = globals.bind(&qh, 1..=1, ()).map_err(error)?;
        let base: xdg_wm_base::XdgWmBase = globals.bind(&qh, 1..=5, ()).map_err(error)?;
        let presentation: WpPresentation = globals.bind(&qh, 1..=1, ()).map_err(error)?;
        let surface = compositor.create_surface(&qh, ());
        let xdg = base.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg.get_toplevel(&qh, ());
        toplevel.set_title("Presentation reference".into());
        surface.commit();
        let mut state = State::default();
        while !state.configured {
            queue
                .blocking_dispatch(&mut state)
                .map_err(|e| e.to_string())?;
        }
        if state.clock != Some(libc::CLOCK_MONOTONIC as u32) {
            return Err(format!(
                "presentation clock {:?} is not CLOCK_MONOTONIC",
                state.clock
            ));
        }
        let frame = (W * H * 4) as usize;
        let file = tempfile::tempfile().map_err(|e| e.to_string())?;
        file.set_len(2 * frame as u64).map_err(|e| e.to_string())?;
        let pool = shm.create_pool(file.as_fd(), 2 * frame as i32, &qh, ());
        let buffers: Vec<_> = (0..2)
            .map(|i| {
                pool.create_buffer(
                    i * frame as i32,
                    W,
                    H,
                    W * 4,
                    wl_shm::Format::Xrgb8888,
                    &qh,
                    (),
                )
            })
            .collect();
        let start = monotonic_ns();
        let mut n = 0usize;
        state.frame_due = true;
        while !state.closed && (monotonic_ns() - start) as f64 / 1e9 < seconds {
            if state.frame_due {
                state.frame_due = false;
                let shade = (n % 200) as u8 + 30;
                let pixels = vec![shade; if full { frame } else { 64 * 4 }];
                let offset = (n % 2) * frame;
                if full {
                    file.write_all_at(&pixels, offset as u64)
                        .map_err(|e| e.to_string())?;
                } else {
                    for row in 0..64 {
                        let at = offset + (row * W as usize) * 4;
                        file.write_all_at(&pixels, at as u64)
                            .map_err(|e| e.to_string())?;
                    }
                }
                surface.attach(Some(&buffers[n % 2]), 0, 0);
                if full {
                    surface.damage_buffer(0, 0, W, H);
                } else {
                    surface.damage_buffer(0, 0, 64, 64);
                }
                surface.frame(&qh, ());
                let feedback = presentation.feedback(&surface, &qh, ());
                surface.commit();
                connection.flush().map_err(|e| e.to_string())?;
                state
                    .commits
                    .insert(feedback.id().protocol_id(), monotonic_ns());
                n += 1;
            }
            queue
                .blocking_dispatch(&mut state)
                .map_err(|e| e.to_string())?;
        }
        let mut latencies = state.latencies.clone();
        latencies.sort_by(f64::total_cmp);
        let at = |q: f64| {
            latencies
                .get(((latencies.len() as f64 - 1.) * q) as usize)
                .copied()
        };
        let intervals: Vec<f64> = state
            .callbacks
            .windows(2)
            .map(|w| (w[1] - w[0]) as f64 / 1e6)
            .collect();
        let mut sorted = intervals.clone();
        sorted.sort_by(f64::total_cmp);
        println!(
            "{}",
            serde_json::json!({
                "damage": if full { "full" } else { "small" },
                "frames": n,
                "presented": latencies.len(),
                "discarded": state.discarded,
                "commit_to_present_ms": {"p10": at(0.1), "median": at(0.5), "p90": at(0.9)},
                "frame_callback_interval_ms": sorted.get(sorted.len() / 2),
            })
        );
        toplevel.destroy();
        xdg.destroy();
        surface.destroy();
        let _ = queue.roundtrip(&mut state);
        Ok(())
    }
}
