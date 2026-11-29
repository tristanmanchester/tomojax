//! Input-to-photon latency of the viewer. When `TOMOJAX_STUDIO_LATENCY` names a file, Studio
//! appends a JSON line for each scroll, drag, zoom or view key: the milliseconds from the
//! event's arrival in the window to the compositor's report that the first frame showing its
//! result reached the screen, and to that frame's encoding. A slice step counts once the new
//! slice's pixels are drawn. Platforms that report no presentation time (X11, some Wayland
//! compositors) give the encoding time alone. Without the variable nothing is recorded.
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write;

use rune::time::Instant;

use crate::AppState;
use crate::ui::model::PlaneKind;

/// What a frame must show to answer an input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Shows {
    /// Any frame drawn after the input: a zoom, a pan, a turn of the 3D view.
    Change,
    /// The image `index` in slot `slot`, once its pixels have arrived.
    Image { slot: u32, index: usize },
}

struct Input {
    kind: &'static str,
    at: Instant,
    shows: Shows,
}

/// When a frame's work started, its encoding finished and its present call returned.
#[derive(Clone, Copy)]
struct Frame {
    started: Option<Instant>,
    encoded: Instant,
    returned: Option<Instant>,
    /// The 3D picture's framebuffer size, and whether it was a moving one.
    picture: Option<((u32, u32), bool)>,
}

#[cfg(test)]
impl Frame {
    fn at(encoded: Instant) -> Self {
        Self {
            started: None,
            encoded,
            returned: None,
            picture: None,
        }
    }
}

struct Recorder {
    file: std::fs::File,
    /// When recording began: each line gives its input's time since.
    began: Instant,
    waiting: Vec<Input>,
    /// The frame last encoded, by sequence number.
    encoded: Option<(u64, Frame)>,
    /// Inputs a drawn frame answered, by frame, until it is presented.
    in_flight: HashMap<u64, (Frame, Vec<Input>)>,
}

thread_local! {
    static RECORDER: RefCell<Option<Recorder>> = RefCell::new(
        std::env::var_os("TOMOJAX_STUDIO_LATENCY").and_then(|path| {
            let file = std::fs::OpenOptions::new().create(true).append(true).open(path).ok()?;
            Some(Recorder {
                file,
                began: Instant::now(),
                waiting: Vec::new(),
                encoded: None,
                in_flight: HashMap::new(),
            })
        })
    );
}

fn recording() -> bool {
    RECORDER.with_borrow(Option::is_some)
}

/// Notes an input of `kind` that arrived at `at` and is answered by a frame that `shows`.
pub(crate) fn input(kind: &'static str, at: Option<Instant>, shows: impl FnOnce() -> Shows) {
    let Some(at) = at else {
        return;
    };
    RECORDER.with_borrow_mut(|recorder| {
        if let Some(recorder) = recorder {
            recorder.waiting.push(Input {
                kind,
                at,
                shows: shows(),
            });
        }
    });
}

/// The image the main pane shows for `view` after a step.
pub(crate) fn image(state: &AppState, view: PlaneKind) -> Shows {
    let display = &state.ui.display;
    let index = match view {
        PlaneKind::Projection => display.projection_index,
        PlaneKind::Sinogram => display.sinogram_row,
        PlaneKind::Volume => return Shows::Change,
        plane => display.indices[plane.axis().unwrap_or(0)],
    };
    Shows::Image {
        slot: view.mark(),
        index,
    }
}

/// Adds the frame hooks that record latency, when it is being recorded.
pub(crate) fn install(app: rune::App<AppState>) -> rune::App<AppState> {
    // The 3D view keeps its frames within the display's refresh, whether or not this records.
    let app = app.on_frame_encoded(|frame| {
        tomojax_studio::volume::set_refresh(frame.refresh_hz());
        if frame.outcome() == rune::FrameOutcome::Drawn {
            RECORDER.with_borrow_mut(|r| {
                if let Some(r) = r {
                    let times = Frame {
                        started: frame.started(),
                        encoded: frame.at(),
                        returned: frame.present_returned(),
                        picture: None,
                    };
                    r.encoded = Some((frame.seq(), times));
                }
            });
        }
    });
    if !recording() {
        return app;
    }
    app.on_frame_drawn(|runtime| {
        let imaging = &runtime.state.imaging;
        let shown = |shows: Shows| match shows {
            Shows::Change => true,
            Shows::Image { slot, index } => imaging.plane(slot).is_some_and(|p| p.index == index),
        };
        RECORDER.with_borrow_mut(|r| {
            if let Some(r) = r {
                drawn(r, &shown, tomojax_studio::volume::drawn_picture());
            }
        });
    })
    .on_frame_presented(|frame| {
        RECORDER.with_borrow_mut(|r| {
            if let Some(r) = r {
                presented(r, frame.seq(), frame.presented_at());
            }
        });
    })
}

/// Moves the inputs this frame answers, by what it `shown`, onto it.
fn drawn(
    recorder: &mut Recorder,
    shown: &dyn Fn(Shows) -> bool,
    picture: Option<((u32, u32), bool)>,
) {
    let Some((seq, encoded)) = recorder.encoded else {
        return;
    };
    let (answered, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut recorder.waiting)
        .into_iter()
        .partition(|input| shown(input.shows));
    // An image the user stepped past is never shown; drop it after a while.
    recorder.waiting = waiting
        .into_iter()
        .filter(|input| {
            encoded
                .encoded
                .saturating_duration_since(input.at)
                .as_secs()
                < 5
        })
        .collect();
    if !answered.is_empty() {
        recorder
            .in_flight
            .entry(seq)
            .or_insert((Frame { picture, ..encoded }, Vec::new()))
            .1
            .extend(answered);
    }
    // Without presentation reports, frames are written once they are encoded.
    if recorder.in_flight.len() > 8 {
        let oldest = *recorder.in_flight.keys().min().unwrap_or(&seq);
        presented(recorder, oldest, None);
    }
}

fn presented(recorder: &mut Recorder, seq: u64, at: Option<Instant>) {
    let Some((frame, inputs)) = recorder.in_flight.remove(&seq) else {
        return;
    };
    let ms = |from: Instant, to: Instant| to.saturating_duration_since(from).as_secs_f64() * 1e3;
    for input in inputs {
        let present = at.map(|at| ms(input.at, at));
        let line = serde_json::json!({
            "input": input.kind,
            "t": ms(recorder.began, input.at) / 1e3,
            "start_ms": frame.started.map(|t| ms(input.at, t)),
            "encode_ms": ms(input.at, frame.encoded),
            "submit_ms": frame.returned.map(|t| ms(input.at, t)),
            "picture": frame.picture.map(|((w, h), moving)| serde_json::json!({
                "size": [w, h], "moving": moving
            })),
            "present_ms": present,
        });
        let _ = writeln!(recorder.file, "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_slice_step_is_timed_to_the_frame_that_shows_the_new_slice() {
        let log = tempfile::NamedTempFile::new().unwrap();
        let mut recorder = Recorder {
            file: log.reopen().unwrap(),
            began: Instant::now(),
            waiting: Vec::new(),
            encoded: None,
            in_flight: HashMap::new(),
        };
        let t0 = Instant::now();
        let after = |ms: u64| t0 + Duration::from_millis(ms);
        let slice = Shows::Image { slot: 1, index: 7 };
        for (kind, shows) in [("scroll", slice), ("drag", Shows::Change)] {
            recorder.waiting.push(Input {
                kind,
                at: t0,
                shows,
            });
        }
        // The next frame shows the turn at once; the new slice is still being read.
        recorder.encoded = Some((1, Frame::at(after(5))));
        drawn(&mut recorder, &|shows| shows == Shows::Change, None);
        recorder.encoded = Some((2, Frame::at(after(21))));
        drawn(&mut recorder, &|_| true, None);
        presented(&mut recorder, 2, Some(after(40)));
        presented(&mut recorder, 1, Some(after(24)));
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(log.path())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let found = |kind: &str| lines.iter().find(|l| l["input"] == kind).unwrap().clone();
        assert_eq!(found("drag")["encode_ms"], 5.);
        assert_eq!(found("drag")["present_ms"], 24.);
        assert_eq!(found("scroll")["encode_ms"], 21.);
        assert_eq!(found("scroll")["present_ms"], 40.);
    }
}
