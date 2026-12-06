use super::*;
use rune::Tx;

impl AppState {
    fn select_asset(&mut self, id: String, extend: bool) -> Result<(), String> {
        self.series.active = None;
        if self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(&id))
            .is_none()
        {
            return Err("This scan or result is no longer in the project".into());
        }
        if !extend {
            self.model.selected_assets.clear();
        } else {
            // Scans are ticked with scans and results with results: a tick of the other
            // kind starts afresh.
            let scan = |id: &String| {
                self.project
                    .as_ref()
                    .and_then(|p| p.document.asset(id))
                    .is_some_and(scan_runs_recipe)
            };
            let kind = scan(&id);
            let ticked: Vec<String> = self.model.selected_assets.iter().cloned().collect();
            for other in ticked {
                if scan(&other) != kind {
                    self.model.selected_assets.remove(&other);
                }
            }
        }
        // The active asset is always one of the selected ones: removing it
        // from the selection makes the next selected asset active.
        if extend && self.model.selected_assets.remove(&id) {
            self.settle_active();
        } else {
            self.model.selected_assets.insert(id.clone());
            self.activate(id);
        }
        // A scan opens on its Scans page and a result on its own page, ending a comparison;
        // a tick compares.
        if extend {
            self.follow_ticks();
        } else {
            self.model.compared.clear();
            self.ui.compare_playing = None;
            let scan = self.active_scan().is_some();
            match self.ui.workspace {
                Workspace::Explore | Workspace::Compare if scan => {
                    self.set_workspace(Workspace::Scans)
                }
                Workspace::Scans | Workspace::Compare if !scan => {
                    self.set_workspace(Workspace::Explore);
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn dispatch(&mut self, action: UiAction, tx: &mut Tx) {
        let display_only = matches!(
            action,
            UiAction::ApplyWindow
                | UiAction::StackRole(_)
                | UiAction::AutoWindow
                | UiAction::SetColormap(_)
                | UiAction::CancelImageRead(_)
                | UiAction::SetInvert(_)
                | UiAction::SetSlice { .. }
                | UiAction::StepImage { .. }
                | UiAction::SetProjectionIndex(_)
                | UiAction::SetSinogramRow(_)
                | UiAction::SetCrosshair { .. }
                | UiAction::Pan { .. }
                | UiAction::Zoom { .. }
                | UiAction::FitView
                | UiAction::CameraDrag { .. }
                | UiAction::SetOpacityCurve(_)
                | UiAction::SetBrightest(_)
                | UiAction::SetOnlyBox(_)
                | UiAction::SetDensity(_)
                | UiAction::SetLighting(_)
                | UiAction::SetInspectTool(_)
                | UiAction::MeasureDrag { .. }
                | UiAction::CancelMeasurement
        );
        let image_request = matches!(
            action,
            UiAction::SetSlice { .. }
                | UiAction::StepImage { .. }
                | UiAction::SetProjectionIndex(_)
                | UiAction::SetSinogramRow(_)
                | UiAction::SetCrosshair { .. }
        );
        let box_changed = matches!(
            action,
            UiAction::MeasureDrag { .. } | UiAction::CancelMeasurement
        );
        let banners = self.banners();
        if let Err(error) = self.action(action, tx) {
            self.model.error = Some(error);
        }
        self.move_for_banners(banners, tx);
        if box_changed {
            self.refresh_box();
        }
        if !display_only {
            self.refresh_model();
            self.refresh_images();
        } else {
            self.model.can_undo = !self.view_history.is_empty();
            self.model.can_redo = !self.view_future.is_empty();
            if image_request {
                self.refresh_images();
            }
        }
        tx.wake_after(Duration::from_millis(450));
    }

    fn set_detector_index(&mut self, kind: PlaneKind, index: usize) {
        let axis = usize::from(kind == PlaneKind::Sinogram);
        let count = self
            .active_projections()
            .and_then(|p| p.shape.get(axis).copied())
            .unwrap_or(1);
        let index = index.min(count.saturating_sub(1));
        if kind == PlaneKind::Sinogram {
            self.center_sinogram = false;
            self.ui.display.sinogram_row = index;
        } else {
            self.ui.display.projection_index = index;
        }
    }

    /// A run action, after which focus leaves Run: Run greys out once its results are on
    /// their way, and focus should not jump to whatever comes next on the page.
    fn run_on_page(&mut self, action: super::scans::RunAction, tx: &mut Tx) -> Result<(), String> {
        let start = matches!(action, super::scans::RunAction::Start);
        self.run_action(action)?;
        if start {
            tx.blur();
        }
        Ok(())
    }

    /// A recipe edit. The Add a step menu opens below the recipe's steps, often below the
    /// fold: the page scrolls to it and its first step takes focus.
    fn recipe_on_page(
        &mut self,
        action: super::recipes::RecipeAction,
        tx: &mut Tx,
    ) -> Result<(), String> {
        let opening =
            matches!(action, super::recipes::RecipeAction::ToggleAdding) && !self.ui.recipe.adding;
        self.recipe_edit(action)?;
        if let Some(first) = self.step_catalogue().first().filter(|_| opening) {
            tx.scroll_into_view("add-step-menu");
            tx.focus_when_shown(format!("add-{first}"), tx.focus_visible());
        }
        Ok(())
    }

    fn action(&mut self, action: UiAction, tx: &mut Tx) -> Result<(), String> {
        match action {
            UiAction::StackRole(volume) => self.ui.stack.volume = volume,
            UiAction::OpenStack => self.submit_stack(),
            UiAction::Files(action) => self.dispatch_file_action(action, tx),
            UiAction::NewProject => self.project_dialog(false, tx)?,
            UiAction::CloseProject => self.close_project()?,
            UiAction::ProjectSettings => self.project_dialog(true, tx)?,
            UiAction::OpenProject => Self::open_existing_dialog(tx),
            UiAction::OpenRecent(path) => self.open_project(Path::new(&path), false)?,
            UiAction::OpenDemo => {
                self.open_demo_project()?;
                self.demo = super::Demo::Simulate;
            }
            UiAction::ImportFiles | UiAction::ImportFolder => {
                if self.project.is_none() {
                    return Err("Create or open a project before importing scans".into());
                }
                let purpose = if matches!(action, UiAction::ImportFiles) {
                    files::Purpose::Import
                } else {
                    files::Purpose::Folder
                };
                self.dispatch_file_action(files::Action::Browse(purpose), tx);
            }
            UiAction::SelectAsset { id, extend } => self.select_asset(id, extend)?,
            UiAction::SelectAllAssets => {
                self.model.selected_assets = self
                    .project
                    .as_ref()
                    .map(|p| p.document.assets.iter().map(|a| a.id.clone()).collect())
                    .unwrap_or_default();
            }
            UiAction::RenameResult => {
                let id = self
                    .ui
                    .rename_asset
                    .as_ref()
                    .ok_or("Select a result to rename.")?;
                let name = self.ui.rename_draft.text.trim();
                if name.is_empty() {
                    return Err("Enter a result name.".into());
                }
                let asset = self
                    .project
                    .as_mut()
                    .and_then(|p| p.document.asset_mut(id))
                    .filter(|a| a.is_result())
                    .ok_or("Select a result to rename.")?;
                asset.name = name.into();
                self.ui.rename_asset = None;
                self.mark_dirty();
            }
            UiAction::RemoveAsset(id) => {
                let project = self
                    .project
                    .as_mut()
                    .ok_or("Create or open a project first")?;
                if project.document.jobs.iter().any(|job| {
                    job.status.active() && job.inputs.iter().any(|input| input.asset == id)
                }) {
                    return Err("A queued or running run uses this. Cancel that run first.".into());
                }
                // Only the project's reference goes; files on disk stay where they are.
                project.document.assets.retain(|asset| asset.id != id);
                for series in &mut project.document.series {
                    series.members.retain(|m| m.scan != id);
                }
                for asset in &mut project.document.assets {
                    if asset.parent.as_deref() == Some(id.as_str()) {
                        asset.parent = None;
                    }
                }
                self.model
                    .measurements
                    .retain(|measurement| measurement.asset != id);
                self.model.compared.retain(|c| *c != id);
                self.model.selected_assets.remove(&id);
                self.settle_active();
                self.follow_ticks();
                self.ui.confirm_remove = None;
                self.imaging.invalidate();
                self.image_key.clear();
                self.mark_dirty();
            }
            UiAction::RelinkAsset(id) => {
                // An acquisition imported as a folder (a TIFF stack, frames beside a
                // header) is reconnected by choosing its folder.
                let folder = self
                    .project
                    .as_ref()
                    .and_then(|project| project.document.asset(&id))
                    .is_some_and(|asset| asset.folder);
                self.dispatch_file_action(
                    files::Action::Browse(files::Purpose::Relink(id, folder)),
                    tx,
                );
            }
            UiAction::SetWorkspace(workspace) => self.set_workspace(workspace),
            UiAction::SetMainView(plane) => self.show_view(plane, self.ui.volume_mode),
            UiAction::SetVolumeMode(mode) => self.show_view(self.ui.main_view, mode),
            UiAction::Simulate => self.open_operation("simulate"),
            UiAction::SetOperation(operation) => self.set_operation(&operation, None),
            UiAction::QueueOperation(operation) => self.queue_operation(&operation)?,
            UiAction::CancelFileTask(id) => self.cancel_file_task(&id),
            UiAction::CancelImageRead(slot) => self.imaging.cancel_read(slot, self.engine.as_mut()),
            UiAction::SessionStartup(enabled) => self.session_startup(enabled)?,
            UiAction::Run(action) => self.run_on_page(action, tx)?,
            UiAction::Recipe(action) => self.recipe_on_page(action, tx)?,
            UiAction::PinCentre(column) => self.pin_centre(column)?,
            UiAction::SetGeometryKind(kind) => self.ui.geometry.kind = kind,
            UiAction::PauseJob(id) => self.control_job(&id, "pause")?,
            UiAction::ResumeJob(id) => self.control_job(&id, "resume")?,
            UiAction::CancelJob(id) => self.control_job(&id, "cancel")?,
            UiAction::AbandonJob(id) => self.control_job(&id, "abandon")?,
            UiAction::RetryJob(id) => {
                let project = self.project.as_mut().ok_or("No project")?;
                let old = project
                    .document
                    .jobs
                    .iter()
                    .find(|j| j.id == id)
                    .ok_or("Job not found")?;
                if old.status.active() {
                    return Err("This job is still active".into());
                }
                if let Some(destination) = old
                    .destination
                    .as_ref()
                    .filter(|path| project.document.connection.is_none() && path.lexical().exists())
                {
                    return Err(format!(
                        "An output already exists at {}. Move or delete it, then retry.",
                        destination
                    ));
                }
                let mut job = old.resubmit();
                job.name = format!("{} · retry", old.name);
                job.destination.clone_from(&old.destination);
                self.capture_jobs(vec![job])?;
            }
            UiAction::MoveJob { id, delta } => {
                let project = self.project.as_mut().ok_or("No project")?;
                let index = project
                    .document
                    .jobs
                    .iter()
                    .position(|j| j.id == id)
                    .ok_or("Job not found")?;
                if !self.jobs.waiting.contains_key(&id) {
                    return Err("Only waiting jobs can be reordered".into());
                }
                let target = if delta < 0 {
                    (0..index).rev().find(|i| {
                        self.jobs
                            .waiting
                            .contains_key(&project.document.jobs[*i].id)
                    })
                } else {
                    (index + 1..project.document.jobs.len()).find(|i| {
                        self.jobs
                            .waiting
                            .contains_key(&project.document.jobs[*i].id)
                    })
                };
                if let Some(target) = target {
                    project.document.jobs.swap(index, target);
                    self.mark_dirty();
                }
            }
            UiAction::Export(format) => self.export_dialog(&format, tx)?,
            UiAction::ShowPalette => {
                self.ui.palette_open = true;
                self.ui.command_query.replace_text("");
                self.ui.choose_command(0);
                tx.focus("command-search", true);
            }
            UiAction::RunCommand(id) => {
                self.ui.palette_open = false;
                self.run_command(&id, tx)?;
            }
            UiAction::ShowShortcuts => {
                self.ui.shortcuts_open = true;
                self.ui.palette_open = false;
            }
            UiAction::BeginShortcutEdit(id) => {
                let default = crate::preferences::COMMANDS
                    .iter()
                    .find(|c| c.0 == id)
                    .ok_or("Unknown command")?
                    .3;
                self.ui
                    .shortcut_binding
                    .replace_text(self.preferences.binding(&id, default));
                self.ui.editing_shortcut = Some(id);
                self.model.shortcut_error = None;
            }
            UiAction::SaveShortcut { command, binding } => {
                match self.preferences.set_binding(&command, &binding) {
                    Ok(()) => {
                        self.ui.editing_shortcut = None;
                        self.model.shortcut_error = None;
                    }
                    Err(error) => self.model.shortcut_error = Some(error),
                }
            }
            UiAction::ResetShortcut(id) => {
                let default = crate::preferences::COMMANDS
                    .iter()
                    .find(|c| c.0 == id)
                    .ok_or("Unknown command")?
                    .3;
                match self.preferences.set_binding(&id, default) {
                    Ok(()) => self.model.shortcut_error = None,
                    Err(error) => self.model.shortcut_error = Some(error),
                }
            }
            UiAction::ApplyWindow => {
                // An invalid draft is reported before it can enter the view history.
                self.window.parse()?;
                self.remember_view();
                self.window.apply()?;
                self.window.follow(self.current_window());
            }
            UiAction::AutoWindow => {
                self.remember_view();
                self.window.restore(None);
                self.window.follow(self.current_window());
            }
            UiAction::SetColormap(map) => {
                self.remember_view();
                self.ui.display.colormap = map;
            }
            UiAction::SetInvert(invert) => {
                self.remember_view();
                self.ui.display.invert = invert;
            }
            UiAction::SetSlice { axis, index } => {
                if axis < 3 {
                    let count = if self.ui.workspace == Workspace::Compare
                        && Some(axis) == self.ui.compare_plane.axis()
                    {
                        self.compared_count(axis).unwrap_or(0)
                    } else {
                        self.slice_count(axis)
                    };
                    self.ui.display.indices[axis] = index.min(count.saturating_sub(1));
                    self.last_interaction = Instant::now();
                }
            }
            UiAction::StepImage { view, delta } => self.step_image(view, delta, tx)?,
            UiAction::SetProjectionIndex(index) => {
                self.set_detector_index(PlaneKind::Projection, index)
            }
            UiAction::SetSinogramRow(index) => self.set_detector_index(PlaneKind::Sinogram, index),
            UiAction::SetCrosshair { plane, position } => self.crosshair(plane, position),
            UiAction::Pan { delta } => {
                for (axis, value) in delta.iter().enumerate() {
                    if value.is_finite() {
                        self.ui.display.pan[axis] += value;
                    }
                }
                self.keep_image_in_view();
            }
            UiAction::Zoom { factor, at } => self.zoom(factor, at),
            UiAction::FitView => {
                self.remember_view();
                self.ui.display.pan = [0.; 2];
                self.ui.display.zoom = 1.;
            }
            UiAction::CameraDrag { travel, view } => {
                self.orbit(travel, view);
                tx.wake_after(Duration::from_millis(180));
            }
            UiAction::SetOpacityCurve(curve) => self.ui.display.opacity_curve = curve,
            UiAction::SetBrightest(brightest) => self.ui.display.brightest = brightest,
            UiAction::SetOnlyBox(only_box) => self.ui.display.only_box = only_box,
            UiAction::SetDensity(value) => self.ui.display.density = value.clamp(0., 4.),
            UiAction::SetLighting(value) => self.ui.display.lighting = value.clamp(0., 1.),
            UiAction::CompareMode(mode) => {
                self.ui.compare_mode = mode;
                if mode != CompareMode::Flip {
                    self.ui.compare_playing = None;
                }
            }
            UiAction::CompareFlip(place) => {
                if place < self.model.compared.len() {
                    self.ui.compare_flip = place;
                }
                self.ui.compare_playing = None;
            }
            UiAction::ComparePlay(play) => {
                self.ui.compare_mode = CompareMode::Flip;
                self.ui.compare_playing = play.then(Instant::now);
                tx.wake_after(super::compare::FLIP_EVERY);
            }
            UiAction::CompareDifference(pair) => {
                let count = self.model.compared.len();
                if pair[0] == pair[1] || pair.iter().any(|&p| p >= count) {
                    return Err("Difference takes two different results".into());
                }
                self.ui.compare_pair = pair;
                self.ui.choice_menu = None;
            }
            UiAction::CompareName(name) => {
                self.ui.compare_name = Some(name);
                self.ui.choice_menu = None;
                self.follow_ticks();
            }
            UiAction::OverviewRun => self.start_overview_run()?,
            UiAction::ClearTicks => {
                // The open result stays open but not ticked: the next ticks start afresh.
                self.model.selected_assets.clear();
                self.follow_ticks();
            }
            UiAction::ComparePlane(plane) => {
                if plane.axis().is_some() {
                    self.ui.compare_plane = plane;
                }
            }
            UiAction::SetExportFormat(format) => {
                self.ui.export_format = format;
                self.ui.export_path = None;
                self.ui.choice_menu = None;
            }
            UiAction::QueueExport => self.queue_current_export()?,
            UiAction::RemoveMeasurement(id) => self
                .model
                .measurements
                .retain(|m| m.id != id || Some(&m.asset) != self.model.active_asset.as_ref()),
            UiAction::SetInspectTool(tool) => self.ui.inspect_tool = tool,
            UiAction::MeasureDrag {
                plane,
                start,
                end,
                finished,
            } => self.measure(plane, start, end, finished)?,
            UiAction::CancelMeasurement => {
                self.model.measurements.retain(|m| m.id != "draft");
            }
            UiAction::ClearMeasurements => {
                self.model
                    .measurements
                    .retain(|m| Some(&m.asset) != self.model.active_asset.as_ref());
                self.mark_dirty();
            }
            UiAction::Undo => {
                if let Some(prior) = self.view_history.pop() {
                    self.view_future.push(self.capture_workspace());
                    self.restore_view(&prior);
                }
            }
            UiAction::Redo => {
                if let Some(next) = self.view_future.pop() {
                    self.view_history.push(self.capture_workspace());
                    self.restore_view(&next);
                }
            }
            UiAction::DismissError => self.model.error = None,
            UiAction::QuitNow => self.quit_now(),
        }
        Ok(())
    }

    /// Show `operation`'s form in its workspace, keeping the draft when it is already open.
    fn open_operation(&mut self, operation: &str) {
        self.set_workspace(Workspace::Reconstruct);
        self.ui.inspector_open = true;
        if self.ui.operation != operation {
            self.set_operation(operation, None);
        }
    }

    fn move_sidebar(&mut self, id: &str, tx: &mut Tx) -> Result<(), String> {
        let rows = crate::ui::asset_rows(self);
        let index = rows
            .iter()
            .position(|(asset, _, _)| Some(&asset.id) == self.model.active_asset.as_ref());
        let index = match (index, id) {
            (Some(i), "previous-row") => i.saturating_sub(1),
            (Some(i), _) => (i + 1).min(rows.len() - 1),
            _ => 0,
        };
        let Some((asset, _, _)) = rows.get(index) else {
            return Ok(());
        };
        tx.scroll_into_view(format!("asset-{}", asset.id));
        let action = UiAction::SelectAsset {
            id: asset.id.clone(),
            extend: false,
        };
        self.action(action, tx)
    }
    fn run_command(&mut self, id: &str, tx: &mut Tx) -> Result<(), String> {
        if let Some(operation) = id.strip_prefix("operation:") {
            self.open_operation(operation);
            return Ok(());
        }
        // One page of the documentation, such as `help:align-a-scan`.
        if let Some(page) = id.strip_prefix("help:") {
            return open_docs(&format!("{page}/"), tx);
        }
        let action = match id {
            "run" => UiAction::Run(super::scans::RunAction::Start),
            "previous-row" | "next-row" => return self.move_sidebar(id, tx),
            "new" => UiAction::NewProject,
            "open" => UiAction::OpenProject,
            "import" => UiAction::ImportFiles,
            "folder" => UiAction::ImportFolder,
            "palette" => UiAction::ShowPalette,
            "shortcuts" => UiAction::ShowShortcuts,
            "documentation" => return open_docs("", tx),
            // In a project the panel asks about the page; before one, the agent opens in a
            // terminal.
            "ask-agent" if self.project.is_some() => {
                self.panel(super::agent_panel::PanelAction::AskAboutThis, tx);
                return Ok(());
            }
            "ask-agent" => {
                self.ask(super::asking::Ask::Open, tx);
                return Ok(());
            }
            "scans" => UiAction::SetWorkspace(Workspace::Scans),
            "recipes" => UiAction::SetWorkspace(Workspace::Recipes),
            "reconstruct" => UiAction::SetWorkspace(Workspace::Reconstruct),
            "jobs" => UiAction::SetWorkspace(Workspace::Jobs),
            "overview" => UiAction::SetWorkspace(Workspace::Overview),
            "queue" => UiAction::QueueOperation(self.ui.operation.clone()),
            "simulate" => UiAction::Simulate,
            "export" => UiAction::Export(self.active_export_format().into()),
            "fit" => UiAction::FitView,
            "window" => UiAction::AutoWindow,
            // In Compare the plane shortcuts choose Compare's plane.
            "axial" | "coronal" | "sagittal" => {
                let plane = match id {
                    "axial" => PlaneKind::Axial,
                    "coronal" => PlaneKind::Coronal,
                    _ => PlaneKind::Sagittal,
                };
                if self.ui.workspace == Workspace::Compare {
                    UiAction::ComparePlane(plane)
                } else {
                    UiAction::SetMainView(plane)
                }
            }
            "volume" => UiAction::SetMainView(PlaneKind::Volume),
            "zoom-in" | "zoom-out" => UiAction::Zoom {
                factor: if id == "zoom-in" {
                    crate::ui::ZOOM_STEP
                } else {
                    crate::ui::ZOOM_STEP.recip()
                },
                at: [0.5; 2],
            },
            "previous" | "next" | "back-page" | "forward-page" | "first" | "last" => {
                UiAction::StepImage {
                    view: self.shown_view(),
                    delta: match id {
                        "previous" => -1,
                        "next" => 1,
                        "back-page" => -10,
                        "forward-page" => 10,
                        "first" => i32::MIN,
                        _ => i32::MAX,
                    },
                }
            }
            // A twelfth of the way across the view turns it 15 degrees, as a drag would.
            "turn-left" | "turn-right" | "tilt-up" | "tilt-down" => UiAction::CameraDrag {
                travel: match id {
                    "turn-left" => [-1. / 12., 0.],
                    "turn-right" => [1. / 12., 0.],
                    "tilt-up" => [0., -1. / 12.],
                    _ => [0., 1. / 12.],
                },
                view: [1.; 2],
            },
            "undo" => UiAction::Undo,
            "redo" => UiAction::Redo,
            _ => return Err("Unknown command".into()),
        };
        self.action(action, tx)
    }

    /// Moves `delta` images through what `view` shows; the 3D view has no image to step.
    fn step_image(&mut self, view: PlaneKind, delta: i32, tx: &mut Tx) -> Result<(), String> {
        let display = &self.ui.display;
        let delta = delta as isize;
        let action = match view {
            PlaneKind::Projection => {
                UiAction::SetProjectionIndex(display.projection_index.saturating_add_signed(delta))
            }
            PlaneKind::Sinogram => {
                UiAction::SetSinogramRow(display.sinogram_row.saturating_add_signed(delta))
            }
            PlaneKind::Volume => return Ok(()),
            PlaneKind::Axial | PlaneKind::Coronal | PlaneKind::Sagittal => {
                let axis = view.axis().unwrap_or(0);
                let index = display.indices[axis].saturating_add_signed(delta);
                UiAction::SetSlice { axis, index }
            }
        };
        self.action(action, tx)
    }

    fn show_view(&mut self, plane: PlaneKind, mode: VolumeMode) {
        self.remember_view();
        self.ui.volume_mode = mode;
        self.ui.main_view = match (mode, plane) {
            (VolumeMode::ThreeD, _) => PlaneKind::Volume,
            (VolumeMode::Planes | VolumeMode::Both, PlaneKind::Volume) => PlaneKind::Axial,
            (_, plane) => plane,
        };
    }

    fn remember_view(&mut self) {
        self.view_history.push(self.capture_workspace());
        if self.view_history.len() > 48 {
            self.view_history.remove(0);
        }
        self.view_future.clear();
    }
}

fn open_docs(page: &str, tx: &mut Tx) -> Result<(), String> {
    let url = format!("https://tomojax.dev/{page}");
    tx.open_url(&url)
        .map_err(|_| format!("Could not open the browser. Visit {url}"))
}
