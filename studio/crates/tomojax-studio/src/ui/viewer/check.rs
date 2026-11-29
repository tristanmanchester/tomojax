//! Compare the measured and predicted detector images at a point on the angle plot.
use rune::{El, Phase, Shape, canvas, col, el, row};

use super::super::{controls::*, model::*, tokens::*};
use crate::{AppState, previews::PreviewKind, protocol::Product};

fn series(state: &AppState) -> (&[f64], &[f64]) {
    match state.checked_product() {
        Some(Product::VolumeCheck { angles, rms, .. }) => (angles, rms),
        _ => (&[], &[]),
    }
}

pub(super) fn view(state: &AppState) -> El {
    let (angles, rms) = series(state);
    let index = state.check.index;
    let mut panels = row().grow(1.).min_h(120.).gap(8.);
    for (mark, title, empty) in [
        (50, "Measured", "The measured view shows here."),
        (
            51,
            "Predicted",
            "The volume projected onto the detector shows here.",
        ),
        (
            52,
            "Measured − predicted",
            "Where the two differ shows here.",
        ),
    ] {
        let mut pane = col()
            .grow(1.)
            .min_w(0.)
            .radius(8.)
            .fill(canvas_bg())
            .padding(10.)
            .gap(8.)
            .child(strong(title, 13., canvas_ink()));
        let mut area = el().grow(1.).w_full().center();
        if !angles.is_empty()
            && let Some(data) = state.imaging.plane(mark).filter(|p| p.index == index)
        {
            area = area.child(
                el().aspect_fit(data.aspect())
                    .effect(mark)
                    .fill(canvas_bg())
                    .role("image")
                    .label(title),
            );
        } else if let crate::imaging::ImagingStatus::Error(error) = state.imaging.status(mark) {
            area = area.child(label(error.clone(), 12., canvas_ink()).wrap().max_w(260.));
        } else {
            area = area.child(label(empty, 11.5, canvas_muted()).wrap().max_w(220.));
        }
        pane = pane.child(area);
        if mark == 52 {
            pane = pane.child(legend(state.check_reach()).h(25.));
        } else {
            pane = pane.child(el().h(25.));
        }
        panels = panels.child(pane);
    }
    let status = match angles.get(index).zip(rms.get(index)) {
        Some((angle, rms)) => {
            let text = format!(
                "View {} of {} · {angle:.2}° · difference {rms:.4}",
                index + 1,
                angles.len()
            );
            let spans = vec![rune::Span::new(5, text.len()).mono()];
            rune::rich(text, spans)
                .font(type_style(12., 400.))
                .color(ink())
        }
        None => {
            let message = state.previews.status(PreviewKind::Check).message;
            label(
                if message.is_empty() {
                    "Waiting for the measurements…".to_owned()
                } else {
                    message
                },
                12.,
                muted(),
            )
        }
    };
    col()
        .key("volume-check")
        .grow(1.)
        .w_full()
        .gap(10.)
        .child(status.wrap().w_full())
        .child(panels)
        .child(
            row()
                .gap(8.)
                .items_center()
                .child(strong("Difference by view", 13., ink()))
                .child(label(
                    "by angle · click a view to show it above",
                    11.5,
                    muted(),
                )),
        )
        .child(plot(angles, rms, index))
}

fn legend(reach: Option<f32>) -> El {
    let mut bar = row().h(7.).w_full();
    for i in 0..32 {
        bar = bar.child(el().grow(1.).h_full().fill(color(
            crate::imaging::residual_color(i as f32 / 31.).map(|c| (255. * c).round() as u8),
        )));
    }
    // The ends are labelled once the comparison has measured how far they reach.
    let (low, high) = reach.map_or_else(Default::default, |r| {
        (format!("−{r:.3}"), format!("{r:.3}"))
    });
    col().gap(3.).child(bar).child(
        row()
            .justify_between()
            .child(number(low, 10., canvas_muted()))
            .child(number("0", 10., canvas_muted()))
            .child(number(high, 10., canvas_muted())),
    )
}

fn plot(angles: &[f64], rms: &[f64], index: usize) -> El {
    let current = index;
    let last = angles.len().saturating_sub(1);
    let low = angles.iter().copied().reduce(f64::min).unwrap_or(0.);
    let high = angles.iter().copied().reduce(f64::max).unwrap_or(0.);
    let peak = rms.iter().copied().fold(0., f64::max).max(f64::EPSILON);
    let xs: Vec<_> = angles
        .iter()
        .map(|a| ((a - low) / (high - low).max(f64::EPSILON)) as f32)
        .collect();
    let mut shape = Shape::new().view_box(500., 80.);
    if let Some(&x) = xs.get(index) {
        shape = shape.stroke(vec![[500. * x, 0.], [500. * x, 80.]], 1., warning());
    }
    if xs.len() > 1 {
        shape = shape.stroke(
            xs.iter()
                .zip(rms)
                .map(|(x, y)| [500. * x, 77. - (y / peak) as f32 * 74.])
                .collect::<Vec<_>>(),
            1.5,
            axis(0),
        );
    }
    col()
        .fill(canvas_bg())
        .radius(8.)
        .padding(8.)
        .child(
            canvas(shape)
                .key("check-angle-plot")
                .w_full()
                .h(90.)
                .role("slider")
                .label("Select a measured view by angle")
                .focusable(!angles.is_empty())
                .disabled(angles.is_empty())
                .focus_ring(1.5, 0., forest())
                .range_value(index as f64, 0., last as f64)
                .range_step(1.)
                .on_step(move |s: &mut AppState, steps, tx| {
                    let i = current.saturating_add_signed(steps as isize).min(last);
                    s.dispatch(UiAction::CheckView(i), tx)
                })
                .on_step_limit(move |s: &mut AppState, end, tx| {
                    let i = if end { last } else { 0 };
                    s.dispatch(UiAction::CheckView(i), tx)
                })
                .on_drag(move |s: &mut AppState, d, tx| {
                    if matches!(d.phase, Phase::Down | Phase::Move)
                        && let Some(i) = nearest(&xs, d.x / d.w.max(1.))
                    {
                        s.dispatch(UiAction::CheckView(i), tx);
                    }
                }),
        )
        .child(if angles.is_empty() {
            label(
                "One point per compared view, once they are compared.",
                11.,
                canvas_muted(),
            )
        } else {
            row()
                .justify_between()
                .child(number(format!("{low:.1}°"), 11., canvas_muted()))
                .child(number(format!("{high:.1}°"), 11., canvas_muted()))
        })
}

fn nearest(xs: &[f32], target: f32) -> Option<usize> {
    xs.iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
        .map(|(i, _)| i)
}

fn score_text(state: &AppState, omitted: bool) -> String {
    let kind = if omitted {
        PreviewKind::Omitted
    } else {
        PreviewKind::Score
    };
    state
        .previews
        .current(kind)
        .and_then(|p| match &p.output.value {
            Product::OmittedScore {
                views,
                rms,
                relative_l2,
            } => Some(format!(
                "{views} omitted {} · RMS {rms:.4}{}",
                if *views == 1 { "view" } else { "views" },
                relative_l2
                    .map(|x| format!(" · {:.2}%", 100. * x))
                    .unwrap_or_default()
            )),
            Product::Evaluation { scores } => scores
                .first()?
                .get("relative_l2")?
                .as_f64()
                .map(|s| format!("Relative prediction error {:.2}%", 100. * s)),
            _ => None,
        })
        .unwrap_or_else(|| state.previews.status(kind).message)
}

pub(crate) fn inspector(state: &AppState) -> El {
    let (_, rms) = series(state);
    let omitted = state.volume_has_omissions();
    let score_text = score_text(state, omitted);
    let recipe = state.has_volume_recipe();
    let explanation = if !recipe {
        "The project needs the recorded recipe to rerun or score this volume."
    } else if omitted {
        "Score this volume on the views left out of its recipe."
    } else {
        "Refit the recorded recipe with every fifth view held back, then score its predictions on those views."
    };
    let mut overall = col().gap(7.).w_full();
    if rms.is_empty() {
        overall = overall.child(help("Scores appear once the views are compared."));
    } else {
        let mean = rms.iter().sum::<f64>() / rms.len() as f64;
        overall = overall
            .child(property("Mean difference", format!("{mean:.4}")))
            .child(property("Views compared", rms.len().to_string()));
    }
    col()
        .w_full()
        .gap(18.)
        .child(section("Overall", overall))
        .child(separator())
        .child(disagreements(state, rms))
        .child(separator())
        .child(section(
            "Held-out views",
            col()
                .gap(8.)
                .w_full()
                .child(help(explanation))
                .child(action_button(
                    "check-score",
                    "Score on held-out views",
                    false,
                    recipe && !rms.is_empty(),
                    UiAction::ScoreVolume,
                ))
                .child(number(score_text, 11.5, ink()).wrap().w_full()),
        ))
}

/// The worst view, stepping through views, flagging them and leaving them out.
fn disagreements(state: &AppState, rms: &[f64]) -> El {
    let recipe = state.has_volume_recipe();
    let worst = rms
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i);
    let i = state.check.index;
    let n = state.check.flags.len();
    let worst_label = worst.map_or_else(
        || "Show the worst view".into(),
        |view| format!("Show the worst view, {}", view + 1),
    );
    let flag = if state.check.flags.contains(&i) {
        "Unflag this view"
    } else {
        "Flag this view"
    };
    let nav = row()
        .gap(6.)
        .child(
            action_button(
                "check-back",
                "Previous",
                false,
                i > 0,
                UiAction::CheckView(i.saturating_sub(1)),
            )
            .grow(1.),
        )
        .child(
            action_button(
                "check-next",
                "Next",
                false,
                i + 1 < rms.len(),
                UiAction::CheckView(i + 1),
            )
            .grow(1.),
        );
    section(
        "Where it disagrees",
        col()
            .gap(8.)
            .w_full()
            .child(action_button(
                "check-worst",
                &worst_label,
                false,
                worst.is_some(),
                UiAction::CheckView(worst.unwrap_or(0)),
            ))
            .child(nav)
            .child(action_button(
                "check-flag",
                flag,
                false,
                i < rms.len(),
                UiAction::FlagView,
            ))
            .child(action_button(
                "check-variant",
                &if n == 0 {
                    "Leave flagged views out, as a new variant".to_owned()
                } else {
                    format!(
                        "Leave {n} flagged {} out, as a new variant",
                        if n == 1 { "view" } else { "views" }
                    )
                },
                false,
                recipe && n > 0 && n < rms.len(),
                UiAction::CheckVariant,
            )),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn check_plot_selects_by_angle_in_acquisition_order() {
        assert_eq!(nearest(&[1., 0., 0.2], 0.15), Some(2));
        assert_eq!(nearest(&[], 0.5), None);
    }
}
