//! Zoom out, the zoom level, zoom in and fit, over a dark image.
use super::*;

pub(super) fn zoom_controls(state: &AppState) -> El {
    row()
        .gap(10.)
        .items_center()
        .child(tinted_icon_button(
            "zoom-out",
            "Zoom out",
            Icon::Minus,
            true,
            canvas_muted(),
            |s, tx| {
                s.dispatch(
                    UiAction::Zoom {
                        factor: wheel::ZOOM_STEP.recip(),
                        at: [0.5; 2],
                    },
                    tx,
                )
            },
        ))
        .child(
            number(
                format!("{:.0}%", state.shown_zoom() * 100.),
                11.,
                canvas_muted(),
            )
            .min_w(34.),
        )
        .child(tinted_icon_button(
            "zoom-in",
            "Zoom in",
            Icon::Plus,
            true,
            canvas_muted(),
            |s, tx| {
                s.dispatch(
                    UiAction::Zoom {
                        factor: wheel::ZOOM_STEP,
                        at: [0.5; 2],
                    },
                    tx,
                )
            },
        ))
        .child(tinted_icon_button(
            "fit-image",
            "Fit image",
            Icon::Fit,
            true,
            canvas_muted(),
            |s, tx| s.dispatch(UiAction::FitView, tx),
        ))
}
