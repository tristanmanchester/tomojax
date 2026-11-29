//! Image-led exploration. The compositor owns all scientific pixels and GPU work.
pub(super) mod check;
mod drag;
mod empty;
pub(super) mod fit;
mod footer;
mod keyboard;
mod labels;
mod marks;
mod segments;
mod volume;
mod zoom;
pub(crate) use volume::shows_volume;
pub(super) mod wheel;
use empty::empty_project;
use fit::{Fit, drawn};
use footer::image_footer;
use labels::{axes_label, plane_title};
use marks::{cursor_lines, curtain, measurements};
use rune::{El, PointerButton, Shape, canvas, col, el, row};
use segments::{Segment, canvas_segments};
use zoom::zoom_controls;

use super::{controls::*, model::*, tokens::*};
use crate::AppState;

pub fn workspace(state: &AppState) -> El {
    if state.model.assets.is_empty() {
        return empty_project(state);
    }
    if state.ui.workspace == Workspace::Compare {
        return compare(state);
    }
    let mut center = col()
        .key("image-workspace")
        .w_full()
        .h_full()
        .min_w(0.)
        .min_h(0.)
        .padding(20.)
        .gap(14.);
    center = center.child(heading(state));
    if state.stack_question()
        && let Some(count) = state
            .stack_asset()
            .and_then(|a| a.inspection["image_count"].as_u64())
    {
        center = center.child(help(format!("Image {} of {count}", count / 2 + 1)));
    }
    if shows_volume(state) {
        if let Some(origin) = super::steps::result_strip(state) {
            center = center.child(origin);
        }
        return center.child(volume::body(state));
    }
    if super::steps::shows_recipe(state) {
        if let Some(banner) = super::steps::variant_banner(state) {
            center = center.child(banner);
        }
        center = center.child(super::steps::strip(state));
    }
    // A recipe step's preview speaks up only while it works or when it fails.
    if let Some(preview) = &state.model.preview
        && (!super::steps::shows_recipe(state)
            || preview.phase != crate::previews::PreviewPhase::Ready)
    {
        center = center.child(super::preview::status_bar(state));
    }
    let kind = state.ui.main_view;
    let mut main = col()
        .grow(1.)
        .min_w(0.)
        .min_h(180.)
        .radius(10.)
        .clip_rounded(10.)
        .fill(canvas_bg());
    main = main.child(image_toolbar(state, kind)).child(image(
        state,
        kind,
        if state.preview_curtain() {
            12
        } else if kind == PlaneKind::Volume {
            8
        } else {
            9
        },
        true,
    ));
    main = main.child(image_footer(state, kind, true));
    // While the scan's run is going, its live preview takes the image's place.
    let running = super::steps::shows_recipe(state)
        && studio_core::recipe::Step::ALL
            .into_iter()
            .any(|s| state.step_state(s) == crate::app::recipe::StepState::Running);
    if running && (state.live.frame().is_some() || state.live.loading()) {
        center = center.child(
            col()
                .key("live-run")
                .grow(1.)
                .min_h(180.)
                .w_full()
                .padding(16.)
                .radius(10.)
                .fill(paper())
                .border(1., line())
                .child(super::progress::live(state, false)),
        );
        return center;
    }
    center = center.child(main);
    // A recipe step switches its own views; elsewhere the linked views sit under the image.
    if !super::steps::shows_recipe(state)
        && let Some(strip) = linked_views(state, kind)
    {
        center = center.child(strip);
    }
    center
}

/// Thumbnails of the other views of the item, when it has more than one.
fn linked_views(state: &AppState, kind: PlaneKind) -> Option<El> {
    let candidates = if state
        .model
        .planes
        .get(&PlaneKind::Axial)
        .is_some_and(|p| p.available)
    {
        vec![
            PlaneKind::Axial,
            PlaneKind::Coronal,
            PlaneKind::Sagittal,
            PlaneKind::Projection,
            PlaneKind::Sinogram,
        ]
    } else {
        vec![PlaneKind::Projection, PlaneKind::Sinogram]
    };
    let mut strip = row()
        .key("linked-views")
        .gap(10.)
        .h(142.)
        .min_h(112.)
        .w_full();
    let mut count = 0;
    for thumb in candidates {
        if state.model.planes.get(&thumb).is_none_or(|p| !p.available) {
            continue;
        }
        count += 1;
        let selected = thumb == kind;
        strip = strip.child(
            col()
                .key(format!("thumbnail-{thumb:?}"))
                .role("button")
                .label(format!("Explore {} view", plane_title(state, thumb)))
                .focusable(true)
                .focus_selected(selected)
                .grow(1.)
                .min_w(0.)
                .h_full()
                .radius(7.)
                .clip_rounded(7.)
                .fill(canvas_bg())
                .focus_ring(2., 2., forest())
                .border(if selected { 2. } else { 0. }, forest())
                .on_press_tx(move |s: &mut AppState, tx| {
                    s.dispatch(UiAction::SetMainView(thumb), tx)
                })
                .child(image(state, thumb, thumb.mark(), false))
                .child(
                    col()
                        .h(39.)
                        .w_full()
                        .px(10.)
                        .justify_center()
                        .fill(sage())
                        .child(
                            strong(plane_title(state, thumb), 11., forest())
                                .shrink()
                                .min_w(0.)
                                .truncate()
                                .help(axes_label(state, thumb)),
                        )
                        .child(number(
                            state.model.planes.get(&thumb).map_or(String::new(), |p| {
                                format!("{} / {}", p.index + 1, p.count)
                            }),
                            11.,
                            muted(),
                        )),
                ),
        );
    }
    (count > 1).then_some(strip)
}

/// What the heading says under an item's name: its method, size, voxel pitch.
fn details(state: &AppState, asset: &AssetView) -> Vec<String> {
    let mut details = Vec::new();
    if let Some(method) = asset.method.as_deref().map(crate::operations::method_name)
        && !asset.name.split(" · ").any(|part| part == method)
    {
        details.push(method);
    }
    let dimensions = [PlaneKind::Sagittal, PlaneKind::Coronal, PlaneKind::Axial]
        .map(|plane| state.model.planes.get(&plane).map_or(0, |p| p.count));
    if asset.kind == AssetKind::Volume && dimensions.iter().all(|&n| n > 0) {
        details.push(format!(
            "{} × {} × {} voxels",
            dimensions[0], dimensions[1], dimensions[2]
        ));
    } else if asset.kind == AssetKind::Scan
        && let [views, rows, columns] = asset.shape[..]
    {
        // Projection stacks are (view, v, u), as `tomojax inspect` reports them. A raw
        // stack's views leave out the flats and darks its image key marks.
        let stored = state.shows_stored_frames();
        let views = state
            .recipe_scan()
            .and_then(|scan| scan.inspection.pointer("/flats_darks/sample_count"))
            .and_then(serde_json::Value::as_u64)
            .filter(|_| !stored)
            .map_or(views, |samples| samples as usize);
        let frames = match (stored, views == 1) {
            (true, true) => "frame",
            (true, false) => "frames",
            (false, true) => "view",
            (false, false) => "views",
        };
        details.push(format!("{views} {frames} of {rows} × {columns} pixels"));
    } else if !asset.shape.is_empty() {
        details.push(
            asset
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(" × "),
        );
    }
    if let Some([x, y, z]) = asset.voxel_pitch {
        let pitch = if x == y && y == z {
            compact_number(x)
        } else {
            format!(
                "{} × {} × {}",
                compact_number(x),
                compact_number(y),
                compact_number(z)
            )
        };
        // "128 × 128 × 128 voxels of 1 mm": the grid and its pitch read as one fact.
        let unit = unit_name(&asset.units);
        match details.last_mut() {
            Some(grid) if grid.ends_with(" voxels") => {
                grid.push_str(&format!(" of {pitch} {unit}"))
            }
            _ => details.push(format!("Voxels of {pitch} {unit}")),
        }
    }
    if asset.simulated {
        details.push("simulated".into());
    }
    details
}

fn heading(state: &AppState) -> El {
    let Some(asset) = state.model.active() else {
        return col()
            .min_h(60.)
            .child(strong("Select a scan or result", 23., ink()));
    };
    let details = details(state, asset);
    let mut title = row().w_full().gap(14.).items_center().child(
        col()
            .gap(6.)
            .grow(1.)
            .min_w(0.)
            .child(strong(&asset.name, 24., ink()).truncate().help(&asset.name))
            .child(
                label(details.join("  ·  "), 11.5, muted())
                    .truncate()
                    .help(&asset.description),
            ),
    );
    if super::steps::shows_recipe(state) {
        title = title.child(super::steps::recipe_chip(state));
    }
    if shows_volume(state) {
        title = title.child(volume::modes(state));
    }
    if asset.missing {
        title = title.child(
            action_button(
                "relink-active",
                "Reconnect file…",
                false,
                true,
                UiAction::RelinkAsset(asset.id.clone()),
            )
            .child(icon(Icon::Link, 14., muted())),
        );
    } else if !asset.status.is_empty() {
        title = title.child(
            row()
                .gap(7.)
                .items_center()
                .child(status_dot(forest()))
                .child(label(&asset.status, 11., forest())),
        );
    }
    title.min_h(58.)
}

/// The views a recipe step is judged in, in place of thumbnails. Correct always offers all
/// three; other steps offer what exists, and the one shown.
fn step_views(state: &AppState, step: studio_core::recipe::Step, kind: PlaneKind) -> Option<El> {
    use studio_core::recipe::Step;
    let views: &[(PlaneKind, &str)] = match step {
        Step::Load => &[
            (PlaneKind::Projection, "Frames"),
            (PlaneKind::Sinogram, "Sinogram"),
        ],
        Step::Align => &[
            (PlaneKind::Axial, "Result"),
            (PlaneKind::Sinogram, "Sinogram"),
            (PlaneKind::Projection, "Frames"),
        ],
        _ => &[
            (PlaneKind::Axial, "Slice"),
            (PlaneKind::Sinogram, "Sinogram"),
            (PlaneKind::Projection, "Frames"),
        ],
    };
    let views: Vec<_> = views
        .iter()
        .filter(|(plane, _)| {
            step == Step::Correct
                || *plane == kind
                || state.model.planes.get(plane).is_some_and(|p| p.available)
        })
        .map(|&(plane, title)| {
            Segment::new(
                format!("view-{}", title.to_lowercase()),
                title,
                plane == kind,
                UiAction::SetMainView(plane),
            )
        })
        .collect();
    (views.len() > 1).then(|| canvas_segments(views))
}

fn image_toolbar(state: &AppState, kind: PlaneKind) -> El {
    let step = super::steps::shows_recipe(state)
        .then(|| state.current_step())
        .flatten();
    // While the curtain is up, the hint takes the place of the axis names.
    let caption = if state.preview_curtain() {
        "drag the line to compare".to_owned()
    } else {
        axes_label(state, kind)
    };
    let mut toolbar = row()
        .h(42.)
        .w_full()
        .px(14.)
        .gap(10.)
        .items_center()
        .fill(canvas_bg())
        .child(strong(plane_title(state, kind), 12., canvas_ink()))
        .child(
            label(caption, 11., canvas_muted())
                .grow(1.)
                .min_w(0.)
                .truncate(),
        );
    let volume_available = state
        .model
        .planes
        .get(&PlaneKind::Volume)
        .is_some_and(|p| p.available);
    if let Some(step) = step
        && let Some(views) = step_views(state, step, kind)
    {
        toolbar = toolbar.child(views);
    }
    // A volume's modes sit beside its name.
    if volume_available && !shows_volume(state) {
        let volume = kind == PlaneKind::Volume;
        toolbar = toolbar.child(canvas_segments(vec![
            Segment::new(
                "show-volume",
                "3D",
                volume,
                UiAction::SetMainView(PlaneKind::Volume),
            ),
            Segment::new(
                "show-slice",
                "Slice",
                !volume,
                UiAction::SetMainView(PlaneKind::Axial),
            ),
        ]));
    }
    toolbar
        .child(tinted_icon_button(
            "undo-view",
            "Undo display change",
            Icon::Undo,
            state.model.can_undo,
            canvas_muted(),
            |s, tx| s.dispatch(UiAction::Undo, tx),
        ))
        .child(tinted_icon_button(
            "redo-view",
            "Redo display change",
            Icon::Redo,
            state.model.can_redo,
            canvas_muted(),
            |s, tx| s.dispatch(UiAction::Redo, tx),
        ))
        .child(zoom_controls(state))
}

pub fn image(state: &AppState, kind: PlaneKind, mark: u32, interactive: bool) -> El {
    let comparison = state.ui.workspace == Workspace::Compare && matches!(mark, 6 | 7 | 10 | 12);
    let info = if comparison {
        state.model.comparison_planes[usize::from(mark == 7)].as_ref()
    } else {
        state.model.planes.get(&kind)
    };
    let available = info.is_some_and(|p| p.available)
        && (mark != 10 || state.difference_ready())
        && (mark != 12 || state.split_ready());
    let mut area = el()
        .key(format!("canvas-area-{mark}"))
        .grow(1.)
        .min_w(0.)
        .min_h(0.)
        .w_full()
        .center()
        .fill(canvas_bg())
        .clip_rounded(0.);
    if !available
        && interactive
        && let Some(old) = state.pending_preview_plane()
    {
        let update = state
            .model
            .preview
            .as_ref()
            .map(|p| {
                p.center.map_or_else(
                    || format!("Updating slice {}…", p.index + 1),
                    |c| format!("Updating center {c:+.2} px…"),
                )
            })
            .unwrap_or_default();
        return area
            .child(
                el().aspect_fit(old.aspect())
                    .effect(11)
                    .fill(canvas_bg())
                    .child(el().w_full().h_full().fill(canvas_bg().alpha(0.45))),
            )
            .child(
                label(update, 11., canvas_ink())
                    .padding(7.)
                    .fill(canvas_bg())
                    .pin(Some(10.), Some(10.), None, None),
            );
    }
    if !available {
        let message = if state.data_offline() {
            "Not connected"
        } else if state.model.preview.is_some() {
            "Waiting for preview…"
        } else if state.model.render_loading || (comparison && info.is_some()) {
            "Loading image…"
        } else if state.model.active().is_some_and(|a| a.missing) {
            "Scan file not found"
        } else if kind == PlaneKind::Volume {
            "No volume"
        } else {
            "Nothing selected"
        };
        return area.child(
            col()
                .center()
                .gap(12.)
                .padding(24.)
                .max_w(400.)
                .child(icon(
                    if kind == PlaneKind::Volume {
                        Icon::Cube
                    } else {
                        Icon::Layers
                    },
                    28.,
                    canvas_muted(),
                ))
                .child(
                    label(message, 13., canvas_muted())
                        .wrap()
                        .align(rune::Align::Center),
                ),
        );
    }
    let mut surface = el()
        .key(format!("scientific-canvas-{mark}"))
        .role("image")
        .label(format!("{} image", kind.title()))
        .effect(mark)
        .fill(canvas_bg());
    // The pane fills its area, so a zoomed image spreads over all of it.
    surface = surface.w_full().h_full();
    let fit = match info {
        Some(p) if kind != PlaneKind::Volume => Fit::new(
            rune::memo::layout_size(&format!("scientific-canvas-{mark}")),
            p.aspect(),
        ),
        _ => Fit::WHOLE,
    };
    surface = overlays(state, surface, kind, mark, fit, interactive, comparison);
    surface = drag::attach(state, surface, (kind, mark, fit), comparison, interactive);
    area = area.child(surface);
    if shows_volume(state)
        && kind.axis().is_some()
        && let Some(bar) = volume::scale_bar(state, kind, mark, fit, interactive)
    {
        area = area.child(bar);
    }
    if (interactive || shows_volume(state))
        && let Some(readout) = state.probe_text(mark, kind)
    {
        area = area.child(
            number(readout, 11., canvas_ink())
                .padding(6.)
                .fill(canvas_bg())
                .pin(Some(10.), None, None, Some(10.))
                .inert(),
        );
    }
    freshness(state, area, interactive)
}

fn overlays(
    state: &AppState,
    mut surface: El,
    kind: PlaneKind,
    mark: u32,
    fit: Fit,
    interactive: bool,
    comparison: bool,
) -> El {
    if mark == 12 {
        surface = surface.child(curtain(
            fit,
            state.ui.compare_split,
            state.ui.display.zoom,
            state.ui.display.pan,
        ));
    }
    if mark == 12 && !comparison {
        for (title, left, right) in [("Before", Some(8.), None), ("After", None, Some(8.))] {
            surface = surface.child(
                strong(title, 11., canvas_ink())
                    .padding(5.)
                    .fill(canvas_bg())
                    .pin(left, Some(8.), right, None)
                    .inert(),
            );
        }
    }
    if comparison {
        surface = surface.child(cursor_lines(
            fit,
            state.ui.compare_cursor,
            state.ui.display.zoom,
            state.ui.display.pan,
            [kind.axis().unwrap_or(0); 2],
        ));
    }
    if !comparison
        && state.model.preview.is_none()
        && state.ui.display.crosshair
        && kind.axis().is_some()
        && state
            .model
            .active()
            .is_some_and(|asset| asset.kind == AssetKind::Volume)
    {
        surface = surface.child(crosshair(state, fit, kind, interactive));
    }
    if !comparison && kind.axis().is_some() && state.model.preview.is_none() {
        surface = surface.child(measurements(state, fit, kind, interactive));
    }
    surface
}

fn freshness(state: &AppState, mut area: El, interactive: bool) -> El {
    if state.data_offline() {
        return area.child(
            label("Not connected", 12., canvas_ink())
                .padding(7.)
                .fill(canvas_bg())
                .pin(Some(12.), Some(10.), None, None),
        );
    }
    if interactive && state.model.render_loading {
        area = area.child(
            label("Refining preview…", 11., canvas_ink())
                .px(10.)
                .py(7.)
                .fill(canvas_bg().alpha(0.85))
                .radius(4.)
                .pin(Some(12.), Some(10.), None, None),
        );
    }
    area
}

fn crosshair(state: &AppState, fit: Fit, kind: PlaneKind, interactive: bool) -> El {
    let dims = [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
        .map(|plane| state.model.planes.get(&plane).map_or(0, |p| p.count));
    if dims.contains(&0) {
        return el().inert();
    }
    let fractions = std::array::from_fn::<_, 3, _>(|i| {
        (state.ui.display.indices[i] as f32 + 0.5) / dims[i] as f32
    });
    let Some(info) = state.model.planes.get(&kind) else {
        return el().inert();
    };
    let index = |name: &str| ["z", "y", "x"].iter().position(|&axis| axis == name);
    let (Some(x), Some(y)) = (index(&info.axes[1]), index(&info.axes[0])) else {
        return el().inert();
    };
    let zoom = if interactive {
        state.ui.display.zoom
    } else {
        1.
    };
    let pan = if interactive {
        state.ui.display.pan
    } else {
        [0.; 2]
    };
    cursor_lines(fit, [fractions[x], fractions[y]], zoom, pan, [x, y])
}
/// The Split curtain, in the same zoomed and panned frame as the image.
fn compare(state: &AppState) -> El {
    let left = state
        .model
        .assets
        .iter()
        .find(|a| Some(&a.id) == state.model.compare_left.as_ref());
    let right = state
        .model
        .assets
        .iter()
        .find(|a| Some(&a.id) == state.model.compare_right.as_ref());
    let main = col()
        .key("compare-workspace")
        .padding(20.)
        .gap(16.)
        .min_h(0.)
        .min_w(0.)
        .w_full()
        .h_full()
        .child(col().gap(6.).child(strong("Compare results", 24., ink())));
    let (Some(left), Some(right)) = (left, right) else {
        return main.child(
            el().grow(1.).min_h(0.).center().child(
                col()
                    .gap(16.)
                    .max_w(390.)
                    .center()
                    .child(icon(Icon::Compare, 36., forest()))
                    .child(strong("Choose two results", 20., ink()))
                    .child(help("Select two volumes in the list on the left."))
                    .child(action_button(
                        "compare-selection",
                        "Compare selection",
                        true,
                        state.model.selection_count() >= 2,
                        UiAction::CompareSelection,
                    )),
            ),
        );
    };
    let plane = state.ui.compare_plane;
    let mode = state.ui.compare_mode;
    let shared_grid = state.model.comparison_note.is_none();
    let planes = [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
        .into_iter()
        .map(|p| {
            Segment::new(
                format!("compare-plane-{}", p.title().to_lowercase()),
                p.title(),
                p == plane,
                UiAction::ComparePlane(p),
            )
        })
        .collect();
    let modes = [
        (CompareMode::Pair, "Side by side"),
        (CompareMode::Split, "Split"),
        (CompareMode::Difference, "Difference"),
    ]
    .into_iter()
    .map(|(m, title)| {
        Segment::new(
            format!("compare-mode-{}", title.to_lowercase().replace(' ', "-")),
            title,
            m == mode,
            UiAction::CompareMode(m),
        )
        .enabled(m == CompareMode::Pair || shared_grid)
    })
    .collect();
    let mut toolbar = row()
        .h(42.)
        .w_full()
        .px(14.)
        .gap(12.)
        .items_center()
        .fill(canvas_bg())
        .child(canvas_segments(planes))
        .child(spacer())
        .child(canvas_segments(modes))
        .child(zoom_controls(state));
    if let Some(note) = &state.model.comparison_note {
        toolbar = toolbar.child(
            label(note, 11., canvas_muted())
                .truncate()
                .max_w(260.)
                .help(note),
        );
    }
    let caption = |text: String| {
        row().h(36.).px(12.).gap(12.).items_center().child(
            strong(text, 12., canvas_ink())
                .truncate()
                .min_w(0.)
                .shrink(),
        )
    };
    let body = match mode {
        CompareMode::Pair => {
            let mut pair = row().gap(2.).grow(1.).min_h(0.).min_w(0.);
            for (asset, mark) in [(left, 6), (right, 7)] {
                pair = pair.child(
                    col()
                        .grow(1.)
                        .min_w(0.)
                        .min_h(0.)
                        .fill(canvas_bg())
                        .child(caption(asset.name.clone()).help(&asset.name))
                        .child(image(state, plane, mark, true)),
                );
            }
            pair
        }
        CompareMode::Split => col()
            .grow(1.)
            .min_h(0.)
            .min_w(0.)
            .fill(canvas_bg())
            .child(
                caption(left.name.clone()).child(spacer()).child(
                    strong(&right.name, 12., canvas_ink())
                        .truncate()
                        .min_w(0.)
                        .shrink(),
                ),
            )
            .child(image(state, plane, 12, true)),
        CompareMode::Difference => col()
            .grow(1.)
            .min_h(0.)
            .min_w(0.)
            .fill(canvas_bg())
            .child(caption(format!("{} − {}", left.name, right.name)))
            .child(image(state, plane, 10, true)),
    };
    main.child(
        col()
            .key("compare-canvas")
            .grow(1.)
            .min_h(0.)
            .min_w(0.)
            .radius(10.)
            .clip_rounded(10.)
            .fill(canvas_bg())
            .child(toolbar)
            .child(body)
            .child(image_footer(state, plane, true)),
    )
}
