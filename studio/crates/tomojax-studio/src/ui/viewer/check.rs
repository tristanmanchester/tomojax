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
    for (mark, title) in [
        (50, "Measured"),
        (51, "Predicted"),
        (52, "Measured − predicted"),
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
            area = area.child(label(error.clone(), 12., canvas_ink()));
        }
        pane = pane.child(area);
        if mark == 52 {
            pane = pane.child(legend(state.check_reach()).h(25.));
        } else {
            pane = pane.child(el().h(25.));
        }
        panels = panels.child(pane);
    }
    let status = angles.get(index).zip(rms.get(index)).map_or_else(
        || {
            let status = state.previews.status(PreviewKind::Check).message;
            if status.is_empty() {
                "Waiting for the measurements…".into()
            } else {
                status
            }
        },
        |(angle, rms)| {
            format!(
                "View {} of {}   ·   {angle:.2}°   ·   RMS difference {rms:.4}",
                index + 1,
                angles.len()
            )
        },
    );
    col()
        .key("volume-check")
        .grow(1.)
        .w_full()
        .gap(10.)
        .child(number(status, 13., ink()).wrap().w_full())
        .child(panels)
        .child(strong("Root mean square difference by angle", 14., ink()))
        .child(plot(angles, rms, index))
}

fn legend(reach: Option<f32>) -> El {
    let mut bar = row().h(7.).w_full();
    for i in 0..32 {
        bar = bar.child(el().grow(1.).h_full().fill(color(
            crate::imaging::residual_color(i as f32 / 31.).map(|c| (255. * c).round() as u8),
        )));
    }
    let end = reach
        .map(|r| format!("{r:.3}"))
        .unwrap_or_else(|| "…".into());
    col().gap(3.).child(bar).child(
        row()
            .justify_between()
            .child(number(format!("−{end}"), 10., canvas_muted()))
            .child(number("0", 10., canvas_muted()))
            .child(number(end, 10., canvas_muted())),
    )
}

fn plot(angles: &[f64], rms: &[f64], index: usize) -> El {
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
                .on_drag(move |s: &mut AppState, d, tx| {
                    if matches!(d.phase, Phase::Down | Phase::Move)
                        && let Some(i) = nearest(&xs, d.x / d.w.max(1.))
                    {
                        s.dispatch(UiAction::CheckView(i), tx);
                    }
                }),
        )
        .child(
            row()
                .justify_between()
                .child(number(format!("{low:.1}°"), 11., canvas_muted()))
                .child(number(format!("{high:.1}°"), 11., canvas_muted())),
        )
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
    let worst = rms
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i);
    let i = state.check.index;
    let n = state.check.flags.len();
    let omitted = state.volume_has_omissions();
    let score_text = score_text(state, omitted);
    let worst_label = worst.map_or_else(
        || "Show the worst view".into(),
        |view| format!("Show the worst view, {}", view + 1),
    );
    let flag = if state.check.flags.contains(&i) {
        "Unflag this view"
    } else {
        "Flag this view"
    };
    let recipe = state.has_volume_recipe();
    let explanation = if !recipe {
        "The project needs the recorded recipe to rerun or score this volume."
    } else if omitted {
        "Score this volume on the views left out of its recipe."
    } else {
        "Refit the recorded recipe with every fifth view held back, then score its predictions on those views."
    };
    let nav = row()
        .gap(6.)
        .child(action_button(
            "check-back",
            "Previous",
            false,
            i > 0,
            UiAction::CheckView(i.saturating_sub(1)),
        ))
        .child(action_button(
            "check-next",
            "Next",
            false,
            i + 1 < rms.len(),
            UiAction::CheckView(i + 1),
        ));
    col()
        .w_full()
        .gap(12.)
        .child(help(
            "Compare the measured detector signal with what this volume predicts.",
        ))
        .child(strong("Where it disagrees", 15., ink()))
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
            &format!("Leave out flagged views ({n})"),
            false,
            recipe && n > 0 && n < rms.len(),
            UiAction::CheckVariant,
        ))
        .child(separator())
        .child(strong("Held-out views", 15., ink()))
        .child(help(explanation))
        .child(action_button(
            "check-score",
            "Score on held-out views",
            false,
            recipe && !rms.is_empty(),
            UiAction::ScoreVolume,
        ))
        .child(number(score_text, 12., ink()).wrap().w_full())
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
