use super::pixels::plane_view;
use super::*;
use crate::imaging::{DisplaySettings, ImagingStatus};
use crate::protocol::{ArrayDescriptor, Coordinates};
use crate::volume::RenderItem;

impl AppState {
    pub(super) fn default_view(&self) -> PlaneKind {
        if self.active_volume().is_some() {
            return PlaneKind::Axial;
        }
        [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
            .into_iter()
            .find(|plane| self.spatial_preview(*plane).is_some())
            .unwrap_or(PlaneKind::Projection)
    }
    pub(super) fn spatial_preview(&self, plane: PlaneKind) -> Option<&ArrayDescriptor> {
        let arrays = &self
            .model
            .active_asset
            .as_ref()
            .and_then(|id| self.project.as_ref()?.document.asset(id))?
            .arrays;
        let shows = |array: &&ArrayDescriptor| {
            let spatial = if array.shape.len() == 2 {
                true
            } else {
                array.shape.len() == 3
                    && array.axes.first().is_some_and(|axis| axis.name == "center")
            };
            spatial && registered_plane_kind(array) == Some(plane)
        };
        arrays.values().find(shows)
    }
    pub(super) fn slice_count(&self, axis: usize) -> usize {
        self.volume_dimensions()
            .map(|shape| shape[axis])
            .unwrap_or_else(|| {
                self.spatial_preview(
                    [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal][axis],
                )
                .map_or(1, |array| {
                    if array.shape.len() == 3 {
                        array.shape[0]
                    } else {
                        1
                    }
                })
            })
    }
    pub(super) fn active_volume(&self) -> Option<&ArrayDescriptor> {
        self.model
            .active_asset
            .as_ref()
            .and_then(|id| self.project.as_ref()?.document.asset(id)?.volume())
    }
    pub(super) fn volume_dimensions(&self) -> Option<[usize; 3]> {
        self.active_volume()?.zyx_shape()
    }
    /// Where asset `id`'s volume opens: its middle slices.
    fn middle_slices(&self, id: &str) -> [usize; 3] {
        let volume = self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(id)?.volume());
        volume
            .and_then(ArrayDescriptor::zyx_shape)
            .map_or([0; 3], |shape| shape.map(|n| n / 2))
    }
    pub(super) fn active_projections(&self) -> Option<&ArrayDescriptor> {
        let project = self.project.as_ref()?;
        let asset = project.document.asset(self.model.active_asset.as_ref()?)?;
        asset.projections().or_else(|| {
            asset
                .parent
                .as_ref()
                .and_then(|id| project.document.asset(id)?.projections())
        })
    }

    /// Makes `id` the asset being viewed and prepared: its view starts fresh (the
    /// previous asset's pixels, window, slices and sinogram row don't carry over;
    /// zoom and pan return to where this asset was left)
    /// and an Open & calibrate form takes its kind. Selection is the caller's.
    pub(super) fn activate(&mut self, id: String) {
        // Activating the active asset again keeps its view and drafts.
        if self.model.active_asset.as_ref() == Some(&id) {
            return;
        }
        self.ui.stack = Default::default();
        self.ui.rename_asset = None;
        self.switch_zoom_and_pan(&id);
        self.ui.display.indices = self.middle_slices(&id);
        self.model.active_asset = Some(id);
        self.image_key.clear();
        self.window.restore(None);
        self.center_sinogram = true;
        self.ui.main_view = self.default_view();
        if self.ui.operation == "open" {
            self.set_operation("open", None);
        }
        self.refresh_images();
    }

    /// The compared volumes, each with its stored axis for slice `axis`.
    fn compared_volumes(&self, axis: usize) -> Vec<Option<(ArrayDescriptor, usize)>> {
        self.model
            .compared
            .iter()
            .map(|id| {
                let descriptor = self
                    .project
                    .as_ref()?
                    .document
                    .asset(id)?
                    .volume()
                    .cloned()?;
                let stored = descriptor
                    .axes
                    .iter()
                    .position(|a| a.name == ["z", "y", "x"][axis])
                    .unwrap_or(0);
                Some((descriptor, stored))
            })
            .collect()
    }

    /// How many slices along `axis` the first compared volume has, from its registration
    /// (known before any image is read): the slider steps through those.
    pub(super) fn compared_count(&self, axis: usize) -> Option<usize> {
        let first = self.compared_volumes(axis).into_iter().next()??;
        Some(first.0.shape[first.1])
    }

    /// Each compared volume's slice at the first one's slice `index` along `axis`: the slice
    /// at the same place in the scan where both say where their slices are (a trial of a few
    /// slices beside the whole volume), otherwise the same slice number. `None` where a
    /// volume holds no slice there.
    pub(super) fn compared_slices(&self, axis: usize, index: usize) -> Vec<Option<usize>> {
        let volumes = self.compared_volumes(axis);
        let place = |volume: &(ArrayDescriptor, usize)| match &volume.0.axes[volume.1].coordinates {
            Coordinates::Uniform { origin, spacing } if *spacing != 0. => {
                Some((*origin, *spacing, volume.0.axes[volume.1].unit.clone()))
            }
            _ => None,
        };
        let first = volumes.first().cloned().flatten();
        let at = first.as_ref().and_then(place);
        volumes
            .iter()
            .map(|volume| {
                let volume = volume.as_ref()?;
                let count = volume.0.shape[volume.1];
                let slice = match (&at, place(volume)) {
                    (Some((origin, spacing, unit)), Some((own, step, own_unit)))
                        if *unit == own_unit =>
                    {
                        let position = origin + index as f64 * spacing;
                        let slice = ((position - own) / step).round();
                        (slice >= 0.).then_some(slice as usize)?
                    }
                    _ => index,
                };
                (slice < count).then_some(slice)
            })
            .collect()
    }

    /// Restores the rule between selection and the active asset after the
    /// selection changed: the active asset is one of the selected ones (the
    /// first in project order when it left), or nothing is active when nothing
    /// is selected.
    pub(super) fn settle_active(&mut self) {
        if self
            .model
            .active_asset
            .as_ref()
            .is_some_and(|id| self.model.selected_assets.contains(id))
        {
            return;
        }
        let next = if self.model.selected_assets.is_empty() {
            None
        } else {
            self.selected_inputs().first().cloned()
        };
        match next {
            Some(id) => self.activate(id),
            None => {
                self.model.active_asset = None;
                self.image_key.clear();
            }
        }
    }

    pub(super) fn refresh_registration(&mut self, id: &str, previous: &str, first: bool) {
        let Some(kind) = self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(id))
            .map(|a| a.kind.clone())
        else {
            return;
        };
        self.model
            .measurements
            .retain(|measurement| measurement.asset != id);
        if self.model.active_asset.as_deref() == Some(id) {
            if self.ui.operation == "open"
                && self.ui.parameter_choices.get("kind") == Some(&open_kind(previous))
            {
                self.ui
                    .parameter_choices
                    .insert("kind".into(), open_kind(&kind));
            }
            if first {
                self.ui.display.indices = self.middle_slices(id);
                self.ui.main_view = self.default_view();
            }
        }
        self.imaging.invalidate();
        self.image_key.clear();
        self.refresh_images();
    }

    pub(super) fn refresh_images(&mut self) {
        self.ensure_image_worker();
        if let Some(volume) = self.active_volume().cloned() {
            let volume = self.resolved(&volume);
            for axis in 0..3 {
                let name = ["z", "y", "x"][axis];
                let Some(stored) = volume.axes.iter().position(|a| a.name == name) else {
                    self.model.error = Some(format!("This volume has no {name} axis"));
                    continue;
                };
                let count = volume.shape.get(stored).copied().unwrap_or(1);
                let index = self.ui.display.indices[axis].min(count.saturating_sub(1));
                if self.ui.workspace != Workspace::Compare {
                    self.ui.display.indices[axis] = index;
                }
                if let Err(error) = self.view_plane(
                    (axis + 1) as u32,
                    volume.clone(),
                    stored,
                    index,
                    self.pane_edges[axis + 1],
                ) {
                    self.model.error = Some(error);
                }
            }
            self.request_native_volume(volume);
        } else {
            self.imaging.clear(8);
            for (axis, plane) in [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
                .into_iter()
                .enumerate()
            {
                if let Some(array) = self.spatial_preview(plane).cloned() {
                    let count = if array.shape.len() == 3 {
                        array.shape[0]
                    } else {
                        1
                    };
                    let index = self.ui.display.indices[axis].min(count.saturating_sub(1));
                    if self.ui.workspace != Workspace::Compare {
                        self.ui.display.indices[axis] = index;
                    }
                    if let Err(error) = self.view_plane(
                        plane.mark(),
                        self.resolved(&array),
                        0,
                        index,
                        self.pane_edges[axis + 1],
                    ) {
                        self.model.error = Some(error);
                    }
                } else {
                    self.imaging.clear(plane.mark());
                }
            }
            if self.ui.main_view == PlaneKind::Volume {
                self.ui.main_view = self.default_view();
            }
        }
        self.refresh_projection_views();
        self.refresh_compared();
        self.refresh_plane_model();
    }

    /// Ask for each compared result's slice at the shown place.
    fn refresh_compared(&mut self) {
        let plane_axis = self.ui.compare_plane.axis().unwrap_or(0);
        let compared = self.compared_volumes(plane_axis);
        // The slider steps through the first volume's slices.
        let index = self
            .compared_count(plane_axis)
            .map_or(self.ui.display.indices[plane_axis], |count| {
                self.ui.display.indices[plane_axis].min(count.saturating_sub(1))
            });
        // Keep the stored index on the shown slice, so the next step starts from it.
        if self.ui.workspace == Workspace::Compare && compared.iter().any(Option::is_some) {
            self.ui.display.indices[plane_axis] = index;
        }
        let slices = self.compared_slices(plane_axis, index);
        for place in 0..crate::ui::model::COMPARED {
            let slot = Self::compare_slot(place);
            let wanted = compared
                .get(place)
                .cloned()
                .flatten()
                .zip(slices.get(place).copied().flatten());
            if let Some(((descriptor, axis), slice)) = wanted {
                if let Err(error) = self.view_plane(
                    slot,
                    self.resolved(&descriptor),
                    axis,
                    slice,
                    self.pane_edges[slot as usize],
                ) {
                    self.model.error = Some(error);
                }
            } else {
                self.imaging.clear(slot);
            }
        }
    }

    pub(super) fn refresh_plane_model(&mut self) {
        self.model.planes.clear();
        for (slot, kind) in [
            (1, PlaneKind::Axial),
            (2, PlaneKind::Coronal),
            (3, PlaneKind::Sagittal),
            (4, PlaneKind::Projection),
            (5, PlaneKind::Sinogram),
        ] {
            if let Some(plane) = self.imaging.plane(slot) {
                self.model.planes.insert(kind, plane_view(plane));
            }
        }
        // Each compared result shows its slice at the requested place; one still reading it
        // shows nothing, so the panes never mix two places under one slice number.
        let axis = self.ui.compare_plane.axis().unwrap_or(0);
        let requested = self.ui.display.indices[axis];
        let slices = self.compared_slices(axis, requested);
        self.model.comparison_planes = slices
            .iter()
            .enumerate()
            .map(|(place, slice)| {
                let slice = (*slice)?;
                let plane = self.imaging.plane(Self::compare_slot(place))?;
                let view = plane_view(plane);
                Some(if view.index == slice {
                    view
                } else {
                    PlaneView {
                        index: slice,
                        count: view.count,
                        ..PlaneView::default()
                    }
                })
            })
            .collect();
        let compared = (0..self.model.compared.len()).map(Self::compare_slot);
        for slot in (1..=5).chain(compared.filter(|_| self.ui.workspace == Workspace::Compare)) {
            if let ImagingStatus::Error(error) = self.imaging.status(slot) {
                self.model.error = Some(error.clone());
            }
        }
        // From the registrations, so the slider's range is right before any result has
        // loaded.
        self.model.comparison_count = self.compared_count(axis).unwrap_or(0);
        self.model.comparison_index = requested;
        if let Some(volume) = self.imaging.volume(8) {
            self.model
                .planes
                .insert(PlaneKind::Volume, super::pixels::volume_view(volume));
        }
        let compared = (0..self.model.compared.len()).map(Self::compare_slot);
        self.model.render_loading = (1..=8).chain(compared).any(|slot| {
            matches!(
                self.imaging.status(slot),
                ImagingStatus::Loading | ImagingStatus::Refining
            )
        });
        if let ImagingStatus::Error(error) = self.imaging.status(8) {
            self.model.error = Some(error.clone());
        }
        self.refresh_difference();
        self.refresh_box();
        self.window.follow(self.current_window());
    }

    /// Difference's image: the first of its pair minus the second, on their shared grid.
    fn refresh_difference(&mut self) {
        let [a, b] = self.ui.compare_pair.map(Self::compare_slot);
        self.model.comparison_note = None;
        if self.ui.workspace != Workspace::Compare
            || self.ui.compare_mode != CompareMode::Difference
        {
            self.difference = None;
            return;
        }
        let (Some(first), Some(second)) = (self.imaging.plane(a), self.imaging.plane(b)) else {
            return;
        };
        let ids = [first.content_id(), second.content_id()];
        if self.difference.as_ref().is_none_or(|(old, _)| *old != ids) {
            self.difference = first
                .difference(second)
                .map(|plane| (ids, std::sync::Arc::new(plane)));
        }
        if self.difference.is_none() {
            self.model.comparison_note = Some(
                "These two results do not share a grid, so one cannot be taken from the other. \
                 Compare them side by side instead."
                    .into(),
            );
        }
    }

    pub(crate) fn difference_ready(&self) -> bool {
        self.difference.is_some()
    }
    /// The display window every compared result is drawn with: the one applied, or the
    /// first loaded result's own.
    pub(crate) fn compare_window(&self) -> Option<[f32; 2]> {
        self.window.applied().or_else(|| {
            (0..self.model.compared.len())
                .find_map(|place| self.imaging.plane(Self::compare_slot(place)))
                .map(|data| data.statistics.window)
        })
    }

    pub(crate) fn current_window(&self) -> Option<[f32; 2]> {
        if self.ui.workspace == Workspace::Compare {
            return self.compare_window();
        }
        self.window.applied().or_else(|| {
            if self.ui.main_view == PlaneKind::Volume {
                self.imaging.volume(8).map(|data| data.statistics.window)
            } else {
                self.imaging
                    .plane(self.ui.main_view.mark())
                    .map(|data| data.statistics.window)
            }
        })
    }
    pub fn render_items(&self) -> Vec<RenderItem> {
        let display = self.display_settings();
        let mut items = Vec::new();
        if let Some(frame) = self.live.frame() {
            for (axis, mark) in [("z", 40), ("y", 41), ("x", 42)] {
                if let Some(data) = frame.planes.get(axis) {
                    items.push(RenderItem::Plane {
                        mark,
                        data: data.clone(),
                        display: DisplaySettings {
                            colormap: display.colormap,
                            ..Default::default()
                        },
                    });
                }
            }
        }
        for slot in 1..=5 {
            if let Some(data) = self.imaging.plane(slot) {
                items.push(RenderItem::Plane {
                    mark: slot,
                    data: data.clone(),
                    display: DisplaySettings {
                        zoom: 1.,
                        pan: [0.; 2],
                        ..display.clone()
                    },
                });
            }
        }
        // Compared results share the zoom, pan and display window.
        for place in 0..self.model.compared.len() {
            let slot = Self::compare_slot(place);
            if let Some(data) = self.imaging.plane(slot) {
                items.push(RenderItem::Plane {
                    mark: slot,
                    data: data.clone(),
                    display: DisplaySettings {
                        window: self.compare_window(),
                        ..display.clone()
                    },
                });
            }
        }
        if let Some((_, data)) = &self.difference {
            // Symmetric about zero, in gray, so no change reads as mid-gray.
            let reach = data
                .statistics
                .min
                .abs()
                .max(data.statistics.max.abs())
                .max(f32::EPSILON);
            items.push(RenderItem::Plane {
                mark: 10,
                data: data.clone(),
                display: DisplaySettings {
                    window: Some([-reach, reach]),
                    colormap: crate::imaging::ColorMap::Gray,
                    invert: false,
                    ..display.clone()
                },
            });
        }
        if let Some(data) = self.imaging.plane(self.ui.main_view.mark()) {
            items.push(RenderItem::Plane {
                mark: 9,
                data: data.clone(),
                display: display.clone(),
            });
        }
        if let Some(data) = self.imaging.volume(8) {
            let settings = self.volume_settings(&display);
            items.push(RenderItem::Volume {
                mark: 8,
                data: data.clone(),
                settings,
            });
        }
        items
    }

    pub(super) fn crosshair(&mut self, plane: PlaneKind, position: [f32; 2]) {
        let uv = position;
        let Some(data) = self.imaging.plane(plane.mark()) else {
            return;
        };
        for (axis, index) in data.axes.iter().zip(data.displayed_index(uv)) {
            if let Some(i) = ["z", "y", "x"].iter().position(|name| *name == axis.name) {
                self.ui.display.indices[i] = index;
            }
        }
    }
    pub(super) fn data_uv(&self, position: [f32; 2]) -> [f32; 2] {
        self.display_settings()
            .source_uv(position)
            .map(|v| v.clamp(0., 1.))
    }

    pub(super) fn measure(
        &mut self,
        plane: PlaneKind,
        start: [f32; 2],
        end: [f32; 2],
        finished: bool,
    ) -> Result<(), String> {
        if plane.axis().is_none() {
            return Err("Measure on an axial, coronal or sagittal slice".into());
        }
        let points = [self.data_uv(start), self.data_uv(end)];
        let data = self
            .imaging
            .plane(plane.mark())
            .and_then(|p| {
                let layer = p.layer_at(points[0]);
                (layer.lossless && std::ptr::eq(layer, p.layer_at(points[1]))).then_some(layer)
            })
            .ok_or("Wait for the full-quality slice, then measure")?;
        let unclamped = points.map(|uv| data.texture_position(uv).map(|x| x - 0.5));
        let last = [data.shape[0], data.shape[1]].map(|n| n.saturating_sub(1) as f64);
        let pixels = unclamped.map(|p| [p[0].clamp(0., last[0]), p[1].clamp(0., last[1])]);
        let (name, value, detail) = match self.ui.inspect_tool {
            InspectTool::Distance => {
                let distance = data.distance(pixels[0], pixels[1])?;
                (
                    "Distance",
                    format!("{distance:.4} {}", crate::ui::unit_name(&data.axes[0].unit)),
                    "Measured between pixel centres".into(),
                )
            }
            InspectTool::Region => {
                if !finished {
                    self.model.measurements.retain(|m| m.id != "draft");
                    self.model.measurements.push(MeasurementView {
                        id: "draft".into(),
                        name: "Region".into(),
                        asset: self.model.active_asset.clone().unwrap_or_default(),
                        index: data.index,
                        plane,
                        tool: InspectTool::Region,
                        points,
                        value: "Release to measure".into(),
                        detail: "Statistics use the valid values in this slice".into(),
                    });
                    return Ok(());
                }
                let stats = super::plane_box::statistics(data, points)?;
                let Statistics {
                    sampled_pixels: n,
                    mean,
                    std,
                    min,
                    max,
                } = stats;
                (
                    "Region",
                    format!("μ {mean:.5} {}", crate::ui::unit_name(&data.value_unit)),
                    format!(
                        "{n} pixel{} · σ {:.5} · range {:.5}–{:.5}{}",
                        if n == 1 { "" } else { "s" },
                        std,
                        min,
                        max,
                        match (data.averaged, data.stride) {
                            (n @ 2.., _) => format!(" · means of {n} × {n} × {n} voxels"),
                            (_, n @ 2..) => format!(" · 1 in {n} pixels"),
                            _ => String::new(),
                        }
                    ),
                )
            }
            InspectTool::Navigate => return Ok(()),
        };
        self.model.measurements.retain(|m| m.id != "draft");
        self.model.measurements.push(MeasurementView {
            id: if finished {
                project::new_id("measurement")
            } else {
                "draft".into()
            },
            name: name.into(),
            asset: self.model.active_asset.clone().unwrap_or_default(),
            index: data.index,
            plane,
            tool: self.ui.inspect_tool,
            points,
            value,
            detail,
        });
        Ok(())
    }

    pub(super) fn capture_workspace(&self) -> project::Workspace {
        let mut draft_choices = self.ui.parameter_choices.clone();
        draft_choices.insert(
            "studio:compare_plane".into(),
            format!("{:?}", self.ui.compare_plane),
        );
        draft_choices.insert(
            "studio:compare_mode".into(),
            format!("{:?}", self.ui.compare_mode),
        );
        draft_choices.insert(
            "studio:corrections_json".into(),
            self.ui.corrections.json_mode.to_string(),
        );
        let mut draft_edits: std::collections::BTreeMap<_, _> = self
            .ui
            .parameter_edits
            .iter()
            .map(|(key, edit)| (key.clone(), edit.text.clone()))
            .chain(
                self.ui
                    .corrections
                    .fields
                    .iter()
                    .map(|(key, edit)| (format!("correction:{key}"), edit.text.clone())),
            )
            .collect();
        draft_choices.insert("studio:export_format".into(), self.ui.export_format.clone());
        if let Some(path) = &self.ui.export_path {
            draft_edits.insert(
                "studio:export_path".into(),
                path.to_string_lossy().into_owned(),
            );
        }
        draft_edits.extend(
            self.ui
                .export_edits
                .iter()
                .map(|(name, edit)| (format!("export:{name}"), edit.text.clone())),
        );
        self.window.save(&mut draft_edits, &mut draft_choices);
        project::Workspace {
            active: self.model.active_asset.clone(),
            selected: self.model.selected_assets.clone(),
            compare: self.model.compared.clone(),
            view: format!("{:?}", self.ui.main_view),
            workspace: format!("{:?}", self.ui.workspace),
            indices: self.ui.display.indices,
            projection: self.ui.display.projection_index,
            sinogram: self.ui.display.sinogram_row,
            window: self.window.applied(),
            colormap: self.ui.display.colormap.clone(),
            invert: self.ui.display.invert,
            camera: [self.ui.display.azimuth, self.ui.display.elevation],
            opacity_curve: self.ui.display.opacity_curve,
            brightest: self.ui.display.brightest,
            only_box: self.ui.display.only_box,
            density: self.ui.display.density,
            threshold: self.ui.display.threshold,
            lighting: self.ui.display.lighting,
            zoom: self.ui.display.zoom,
            pan: self.ui.display.pan,
            views: self.kept_views(),
            operation: self.ui.operation.clone(),
            parameters: forms::parameters(&self.ui, &self.catalog).unwrap_or(Value::Null),
            draft_edits,
            draft_choices,
            measurements: self
                .model
                .measurements
                .iter()
                .filter(|measurement| measurement.id != "draft")
                .map(|measurement| {
                    json!({
                        "id": measurement.id,
                        "name": measurement.name,
                        "asset": measurement.asset,
                        "index": measurement.index,
                        "plane": format!("{:?}", measurement.plane),
                        "tool": format!("{:?}", measurement.tool),
                        "points": measurement.points,
                        "value": measurement.value,
                        "detail": measurement.detail,
                    })
                })
                .collect(),
        }
    }

    pub(super) fn restore_view(&mut self, context: &project::Workspace) {
        self.ui.main_view = parse_plane(&context.view);
        self.ui.display.indices = context.indices;
        self.ui.display.projection_index = context.projection;
        self.ui.display.sinogram_row = context.sinogram;
        self.center_sinogram = false;
        self.window.restore(context.window);
        if !context.colormap.is_empty() {
            self.ui.display.colormap = context.colormap.clone();
        }
        self.ui.display.invert = context.invert;
        if context.zoom > 0. {
            self.ui.display.zoom = context.zoom;
            self.ui.display.pan = context.pan;
            self.keep_image_in_view();
            self.ui.display.azimuth = context.camera[0];
            self.ui.display.elevation = context.camera[1];
            self.ui.display.opacity_curve = context.opacity_curve;
            self.ui.display.brightest = context.brightest;
            self.ui.display.only_box = context.only_box;
            self.ui.display.density = context.density;
            self.ui.display.lighting = context.lighting;
            self.ui.display.threshold = context.threshold;
        }
    }

    fn restore_submission_drafts(&mut self, context: &project::Workspace) {
        self.ui.export_format = context
            .draft_choices
            .get("studio:export_format")
            .cloned()
            .unwrap_or_else(|| "nxs".into());
        self.ui.export_path = context
            .draft_edits
            .get("studio:export_path")
            .map(PathBuf::from);
        self.ui.export_edits = context
            .draft_edits
            .iter()
            .filter_map(|(key, value)| {
                key.strip_prefix("export:")
                    .map(|name| (name.to_string(), rune::TextEdit::new(value.clone())))
            })
            .collect();
    }

    pub(super) fn restore_workspace(&mut self, context: &project::Workspace) {
        self.model.active_asset = context.active.clone();
        self.model.selected_assets = context.selected.clone();
        self.model.compared.clone_from(&context.compare);
        self.views = context.views.clone();
        self.ui.workspace = Workspace::ALL
            .into_iter()
            .find(|w| format!("{w:?}") == context.workspace)
            .unwrap_or(Workspace::Explore);
        self.restore_submission_drafts(context);
        self.restore_view(context);
        self.set_operation(
            if context.operation.is_empty() {
                "reconstruct"
            } else {
                &context.operation
            },
            Some(&context.parameters),
        );
        for (name, value) in &context.draft_edits {
            if let Some(edit) = self.ui.parameter_edits.get_mut(name) {
                edit.replace_text(value.clone());
            }
        }
        crate::ui::corrections::reset(&mut self.ui, &self.catalog);
        for (name, value) in &context.draft_edits {
            if let Some(edit) = name
                .strip_prefix("correction:")
                .and_then(|key| self.ui.corrections.fields.get_mut(key))
            {
                edit.replace_text(value.clone());
            }
        }
        // Compare shows orthogonal slices only.
        self.ui.compare_plane = context
            .draft_choices
            .get("studio:compare_plane")
            .map(|plane| parse_plane(plane))
            .filter(|plane| plane.axis().is_some())
            .unwrap_or(PlaneKind::Axial);
        self.ui.compare_mode = match context
            .draft_choices
            .get("studio:compare_mode")
            .map(String::as_str)
        {
            Some("Flip") => CompareMode::Flip,
            Some("Difference") => CompareMode::Difference,
            _ => CompareMode::SideBySide,
        };
        // Corrections edited as JSON stay in JSON, so its text is what runs.
        if context
            .draft_choices
            .get("studio:corrections_json")
            .map(String::as_str)
            == Some("true")
        {
            self.ui.corrections.json_mode = true;
        }
        for (name, value) in &context.draft_choices {
            if let Some(choice) = self.ui.parameter_choices.get_mut(name) {
                *choice = value.clone();
            }
        }
        self.window
            .load(&context.draft_edits, &context.draft_choices);
        self.model.measurements = context
            .measurements
            .iter()
            .filter_map(|m| {
                Some(MeasurementView {
                    id: m["id"].as_str()?.into(),
                    name: m["name"].as_str()?.into(),
                    asset: m["asset"].as_str()?.into(),
                    index: m["index"].as_u64()? as usize,
                    plane: parse_plane(m["plane"].as_str()?),
                    tool: if m["tool"] == "Region" {
                        InspectTool::Region
                    } else {
                        InspectTool::Distance
                    },
                    points: serde_json::from_value(m["points"].clone()).ok()?,
                    value: m["value"].as_str()?.into(),
                    detail: m["detail"].as_str()?.into(),
                })
            })
            .collect();
    }

    /// Open Activity as the user's choice, over the jobs it shows now.
    pub(crate) fn show_activity(&mut self) {
        let mut jobs: Vec<_> = self
            .project
            .iter()
            .flat_map(|p| &p.document.jobs)
            .filter(|j| j.status.active())
            .map(|j| j.id.clone())
            .collect();
        if jobs.is_empty()
            && let Some(last) = self.project.as_ref().and_then(|p| p.document.jobs.last())
        {
            jobs.push(last.id.clone());
        }
        self.ui.activity.show(jobs);
    }

    pub(crate) fn refresh_model(&mut self) {
        self.model.project = self.project.as_ref().map(|p| ProjectView {
            name: p.document.name.clone(),
            path: p.root.to_string_lossy().into(),
            dirty: p.dirty(),
            saving: p.dirty() && p.save_error.is_none(),
            save_error: p.save_error.clone(),
        });
        self.model.recent_projects = self.recent_projects();
        self.model.assets = self
            .project
            .as_ref()
            .map(|p| {
                p.document
                    .assets
                    .iter()
                    .map(|a| {
                        let array = a
                            .volume()
                            .or_else(|| a.projections())
                            .or_else(|| a.arrays.values().find(|array| array.shape.len() >= 2));
                        let shape = array.map(|a| a.shape.clone()).unwrap_or_default();
                        let voxel_pitch = a.volume().and_then(|volume| {
                            let pitch = |name: &str| {
                                let axis = volume.axes.iter().find(|axis| axis.name == name)?;
                                if volume.axes.iter().any(|other| other.unit != axis.unit) {
                                    return None;
                                }
                                match axis.coordinates {
                                    Coordinates::Uniform { spacing, .. } => Some(spacing.abs()),
                                    _ => None,
                                }
                            };
                            Some([pitch("x")?, pitch("y")?, pitch("z")?])
                        });
                        AssetView {
                            mask: array.is_some_and(|a| a.domain == "mask"),
                            export: Export::for_asset(a),
                            id: a.id.clone(),
                            name: a.name.clone(),
                            kind: if a.kind == "feature" {
                                AssetKind::Mask
                            } else if a.volume().is_some() {
                                AssetKind::Volume
                            } else if a.projections().is_some()
                                || matches!(a.kind.as_str(), "scan" | "frames")
                            {
                                AssetKind::Scan
                            } else {
                                AssetKind::Other
                            },
                            parent: a.parent.clone(),
                            path: p.resolve(&a.path).to_string(),
                            shape,
                            voxel_pitch,
                            units: array
                                .and_then(|a| a.axes.last())
                                .map(|a| a.unit.clone())
                                .unwrap_or_default(),
                            missing: p.missing_local_asset(a),
                            // Empty when there is nothing to report; the tree then names the kind.
                            status: a.issue.clone().unwrap_or_else(|| {
                                if a.arrays.is_empty() {
                                    "Reading the file…".into()
                                } else {
                                    String::new()
                                }
                            }),
                            description: format!(
                                "{} · {}",
                                a.kind,
                                if a.managed {
                                    "Copied into the project"
                                } else {
                                    "Read from its original location"
                                }
                            ),
                            method: a.method.clone(),
                            simulated: a.simulated,
                            content: describing::content(a),
                            format: describing::file_format(&a.path.to_string(), a.folder),
                            activity: describing::activity(&p.document.jobs, &a.id),
                            operation: if a.is_result() {
                                p.document
                                    .jobs
                                    .iter()
                                    .find(|job| job.result.as_deref() == Some(&a.id))
                                    .map(|job| job.operation.clone())
                                    .or_else(|| a.provenance.as_ref().map(|p| p.operation.clone()))
                            } else {
                                None
                            },
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.model.jobs = self
            .project
            .iter()
            .flat_map(|p| {
                p.document.jobs.iter().map(|job| {
                    JobView::from_record(p, job, self.jobs.waiting.contains_key(&job.id))
                })
            })
            .collect();
        if let Some(project) = &self.project {
            self.ui.activity.observe(&project.document.jobs);
        }
        self.model.commands = crate::preferences::COMMANDS
            .iter()
            .map(|(id, title, category, default)| CommandView {
                id: (*id).into(),
                title: (*title).into(),
                category: (*category).into(),
                binding: rune::Chord::parse(self.preferences.binding(id, default))
                    .map(|c| c.label())
                    .unwrap_or_default(),
                enabled: match *id {
                    "queue" => self.project.is_some() && self.model.backend.ready,
                    "export" => self.model.active_asset.is_some(),
                    "import" | "folder" => self.project.is_some(),
                    _ => true,
                },
            })
            .chain(crate::operations::GROUPS.iter().flat_map(|group| {
                group.operations.iter().map(|operation| CommandView {
                    id: format!("operation:{}", operation.id),
                    title: operation.title.into(),
                    category: group.title.into(),
                    binding: String::new(),
                    enabled: self.project.is_some(),
                })
            }))
            .collect();
        self.model.shortcuts = crate::preferences::COMMANDS
            .iter()
            .map(|(id, title, category, default)| ShortcutView {
                id: (*id).into(),
                title: (*title).into(),
                category: (*category).into(),
                binding: self.preferences.binding(id, default).into(),
                default_binding: (*default).into(),
            })
            .collect();
        self.model.can_undo = !self.view_history.is_empty();
        self.model.can_redo = !self.view_future.is_empty();
    }
}

fn parse_plane(value: &str) -> PlaneKind {
    match value {
        "Axial" => PlaneKind::Axial,
        "Coronal" => PlaneKind::Coronal,
        "Sagittal" => PlaneKind::Sagittal,
        "Projection" => PlaneKind::Projection,
        "Sinogram" => PlaneKind::Sinogram,
        _ => PlaneKind::Volume,
    }
}

fn registered_plane_kind(array: &ArrayDescriptor) -> Option<PlaneKind> {
    array
        .fixed
        .iter()
        .find_map(|fixed| match fixed.name.as_str() {
            "view" => Some(PlaneKind::Projection),
            "z" => Some(PlaneKind::Axial),
            "y" => Some(PlaneKind::Coronal),
            "x" => Some(PlaneKind::Sagittal),
            _ => None,
        })
}
