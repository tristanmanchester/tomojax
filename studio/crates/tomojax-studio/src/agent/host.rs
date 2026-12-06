//! `tomojax-studio --no-window`: Studio with no screen. The same state, view, keys and
//! compositor run on a timer and draw off screen, and an agent drives it through the same
//! tools as a window. It ends on SIGTERM or SIGINT, closing the project as a window would.
use super::{AgentCompositor, Server};
use crate::AppState;
use rune::render::{Gpu, OFFSCREEN_FORMAT, Offscreen, Renderer};
use rune::{Compositor, Env, Frame, Runtime};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Frames while something moves or an agent waits; otherwise the state is polled this often.
const BUSY: Duration = Duration::from_millis(16);
const IDLE: Duration = Duration::from_millis(100);

pub(crate) fn run(size: (f32, f32), scale: f32) -> i32 {
    if let Err(error) = studio_core::connection::process::handle_signals() {
        eprintln!("Studio could not watch for its stop signal: {error}");
        return 1;
    }
    let woken = Arc::new((Mutex::new(false), Condvar::new()));
    let wake: rune::Waker = {
        let woken = woken.clone();
        Arc::new(move || {
            if let Ok(mut flag) = woken.0.lock() {
                *flag = true;
                woken.1.notify_all();
            }
        })
    };
    let (mut server, bridge) = match Server::start(wake.clone()) {
        Ok(started) => started,
        Err(error) => {
            eprintln!("Studio could not listen for agents: {error}");
            return 1;
        }
    };
    if let Err(problem) = server.publish() {
        eprintln!("{problem}");
        return 1;
    }
    eprintln!(
        "TomoJAX Studio is running without a window. Agents connect at {}",
        server.url()
    );
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let text =
        rune::text::TextSystem::for_window(crate::ui::tokens::FONTS, crate::ui::tokens::FAMILIES);
    let mut rt = Runtime::with_text(
        AppState::init(),
        crate::ui::view,
        size,
        Env::new(false, scale),
        text,
    );
    rt.poll = Some(crate::poll);
    rt.on_key = Some(crate::key);
    rt.set_live_waker(wake.clone());
    // Nobody watches the motion; actions and pictures settle at once.
    rt.set_system_reduced_motion(true);
    crate::setup(&mut rt.state, wake);
    rt.state.asking.access = Some(server.access());
    let (w, h) = (
        (size.0 * scale).round() as u32,
        (size.1 * scale).round() as u32,
    );
    let target = Offscreen::new(&gpu.device, w, h);
    let mut compositor = AgentCompositor::new(Some(bridge));
    let mut last = Instant::now();
    while studio_core::connection::process::active().is_ok() {
        let dt = last.elapsed().as_secs_f64();
        last = Instant::now();
        let started = Instant::now();
        rt.frame(dt);
        let update_ms = started.elapsed().as_secs_f64() * 1000.;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut frame = Frame {
                device: &gpu.device,
                queue: &gpu.queue,
                encoder: &mut encoder,
                target: &target.view,
                format: OFFSCREEN_FORMAT,
                size: (w, h),
                dt,
                update_ms,
                rt: &mut rt,
                ui: &mut renderer,
            };
            compositor.render(&mut frame);
        }
        gpu.queue.submit([encoder.finish()]);
        let wait = if compositor.animating() { BUSY } else { IDLE };
        if let Ok(flag) = woken.0.lock()
            && let Ok((mut flag, _)) = woken.1.wait_timeout_while(flag, wait, |f| !*f)
        {
            *flag = false;
        }
    }
    rt.state.shutdown();
    drop(server);
    0
}
