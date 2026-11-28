//! Closing while an inline solve may be saving its checkpoint. The window stays open and
//! responsive, says what it is waiting for and closes by itself when the worker has finished;
//! "Quit now" stops waiting. Nothing here blocks the interface thread: `step_closing` looks at
//! the worker once per frame.
use super::*;
use crate::ui::model::ClosingView;
use studio_core::engine::Closing;

pub(crate) struct WindowClosing {
    closing: Closing,
    started: Instant,
    /// Quit the app when done, rather than close the window (a quit asked for it).
    quit: bool,
    saving: Vec<String>,
}

impl AppState {
    /// A close or quit the user asked for. True keeps the window open while a running inline
    /// solve may still save its checkpoint; false closes it now, as when nothing is running.
    pub fn request_close(&mut self, quit: bool, tx: &mut rune::Tx) -> bool {
        if let Some(closing) = &mut self.window_closing {
            // Asking again neither stacks nor waits: the panel already offers Quit now.
            closing.quit |= quit;
            return true;
        }
        let saving: Vec<String> = self.project.as_ref().map_or_else(Vec::new, |project| {
            project
                .document
                .jobs
                .iter()
                .filter(|job| {
                    matches!(job.status, JobStatus::Running | JobStatus::Paused)
                        && job
                            .script
                            .as_ref()
                            .is_some_and(|s| s.launcher.as_deref() == Some("inline"))
                })
                .map(|job| job.name.clone())
                .collect()
        });
        if saving.is_empty() || self.engine.as_ref().is_none() {
            return false;
        }
        // What is committed is saved before anything waits, so a kill or logout during the
        // wait loses nothing else.
        self.save_workspace();
        let Some(engine) = self.engine.as_mut() else {
            return false;
        };
        let (closing, events) = engine.begin_close(Duration::from_secs(3));
        for event in events {
            self.engine_event(event);
        }
        self.window_closing = Some(WindowClosing {
            closing,
            started: Instant::now(),
            quit,
            saving,
        });
        self.refresh_closing();
        tx.wake_after(Duration::from_millis(16));
        true
    }

    /// Follows a deferred close; closes the window (or quits) once the worker has gone.
    pub fn step_closing(&mut self, tx: &mut rune::Tx) -> bool {
        let Some(closing) = &mut self.window_closing else {
            return false;
        };
        let (events, done) = match self.engine.as_mut() {
            Some(engine) => engine.close_step(&mut closing.closing),
            None => (vec![], true),
        };
        for event in events {
            self.engine_event(event);
        }
        if done {
            let quit = self.window_closing.take().is_some_and(|c| c.quit);
            // The worker has gone; `shutdown` has nothing left to wait for.
            self.engine = session::Session::Closed;
            if quit {
                tx.quit();
            } else {
                tx.close_window();
            }
        } else {
            tx.wake_after(Duration::from_millis(100));
        }
        self.refresh_closing();
        true
    }

    /// Stops waiting for the checkpoint and closes.
    pub(super) fn quit_now(&mut self) {
        if let Some(closing) = &mut self.window_closing {
            closing.closing.now();
        }
    }

    fn refresh_closing(&mut self) {
        self.model.closing = self.window_closing.as_ref().map(|c| ClosingView {
            jobs: c.saving.clone(),
            saving: c.closing.saving,
            seconds: c.started.elapsed().as_secs(),
        });
    }
}
