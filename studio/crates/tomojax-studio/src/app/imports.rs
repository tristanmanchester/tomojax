use super::*;

impl AppState {
    /// Whether the active scan's file is still being read, by its header or by TomoJAX, so
    /// its frames are not there to show yet.
    pub(crate) fn reading_active(&self) -> bool {
        self.model.active().is_some_and(|a| {
            a.parent.is_none()
                && (self.metadata_pending > 0 || a.activity.is_some_and(|x| x.reading))
        })
    }

    pub(super) fn metadata_read(
        &mut self,
        id: &str,
        intent: u64,
        inspect: bool,
        result: Result<Option<local::HeaderMetadata>, String>,
    ) {
        self.metadata_pending = self.metadata_pending.saturating_sub(1);
        if !self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(id))
            .is_some_and(|a| a.intent == intent)
        {
            return;
        }
        // The header read shows the scan at once; TomoJAX's own read of a new scan follows and
        // replaces what it says, as it knows layouts, angles and geometry the header does not.
        let inspect = inspect
            && self
                .project
                .as_ref()
                .and_then(|p| p.document.asset(id))
                .is_some_and(|a| !a.is_result());
        match result {
            Ok(Some((kind, arrays, report))) => {
                self.record_read(id, Ok((kind, arrays)), report);
                if inspect {
                    self.imports.push_back((id.to_owned(), intent));
                }
            }
            Ok(None) if inspect => self.imports.push_back((id.to_owned(), intent)),
            Ok(None) => {}
            Err(error) if error == CANCELED => {}
            Err(error) => {
                if let Some(asset) = self.project.as_mut().and_then(|p| p.document.asset_mut(id)) {
                    asset.issue = Some(error.clone());
                }
                self.model.error = Some(error);
                self.mark_dirty();
            }
        }
    }

    /// Records what a read of asset `id`'s file found (the header reader or the
    /// worker's inspection), then brings the view up to date: an Open & calibrate
    /// form still on the old kind follows the new one, and an active asset seen
    /// for the first time opens on its default view at its central slices.
    pub(super) fn record_read(
        &mut self,
        id: &str,
        read: Result<
            (
                String,
                std::collections::BTreeMap<String, crate::protocol::ArrayDescriptor>,
            ),
            String,
        >,
        report: Value,
    ) {
        let Some(project) = &mut self.project else {
            return;
        };
        let root = project.data_root().to_owned();
        let Some(asset) = project.document.asset_mut(id) else {
            return;
        };
        let previous = asset.kind.clone();
        let first = asset.arrays.is_empty();
        let held = (
            asset.arrays.clone(),
            asset.inspection.clone(),
            asset.issue.clone(),
        );
        asset.take_inspection(report);
        match read {
            Ok((kind, arrays)) => {
                asset.issue = None;
                asset.register_read(&kind, arrays, &root);
            }
            Err(error) => asset.issue = Some(error),
        }
        // A read that finds what the project holds leaves the views and measurements be.
        if asset.kind == previous
            && held
                == (
                    asset.arrays.clone(),
                    asset.inspection.clone(),
                    asset.issue.clone(),
                )
        {
            return;
        }
        if asset.kind == "image_stack" && self.model.active_asset.as_deref() == Some(id) {
            self.ui.inspector_open = true;
        }
        self.refresh_registration(id, &previous, first);
        self.mark_dirty();
    }

    pub fn import_paths(&mut self, paths: Vec<PathBuf>) {
        if self.remote_project().is_some() {
            self.model.error = Some("Use Import to select a file on this connection, or Copy from this computer to upload one.".into());
            return;
        }
        let mut selected = Vec::new();
        for path in paths {
            match std::fs::canonicalize(&path) {
                Ok(path) => {
                    let folder = path.is_dir();
                    selected.push((path, folder));
                }
                Err(e) => self.model.error = Some(format!("{}: {e}", path.display())),
            }
        }
        self.import_selected(selected);
    }

    pub(super) fn import_selected(&mut self, paths: Vec<(PathBuf, bool)>) {
        let selection = self.selected_inputs();
        if self.project.is_none() {
            let message = "Create or open a project before importing scans".into();
            self.report(super::conditions::Condition::NoProject, message);
            return;
        }
        let Some(project) = &mut self.project else {
            return;
        };
        let mut metadata = Vec::new();
        let mut copies = Vec::new();
        for (path, folder) in paths {
            if project
                .document
                .assets
                .iter()
                .any(|a| project.resolve(&a.path).lexical() == path)
            {
                continue;
            }
            let mut asset = Asset::at(path.clone().into(), false, folder);
            if self.ui.import_copy {
                let inputs = project.data_root().join("inputs").join(&asset.id);
                copies.push((asset, path, inputs));
            } else {
                asset.path = project.stored_path(&path);
                metadata.push(asset.id.clone());
                project.document.assets.push(asset);
            }
        }
        for (asset, path, inputs) in copies {
            self.copying += 1;
            let selection = selection.clone();
            let files = self.file_reads();
            self.start_local(
                None,
                Some(format!("Copying {}", asset.name)),
                move |canceled| {
                    let result =
                        local::copy_acquisition(files, &path, asset.folder, &inputs, &canceled);
                    LocalEvent::Copied {
                        asset: Box::new(asset),
                        result,
                        selection,
                    }
                },
            );
        }
        self.ui.workspace = Workspace::Scans;
        if let Some(id) = metadata.last() {
            self.model.selected_assets = [id.clone()].into();
            self.activate(id.clone());
        }
        self.mark_dirty();
        self.refresh_model();
        for id in metadata {
            self.start_metadata(&id, true);
        }
    }

    /// Read the header of every asset in the project that has not had one read yet.
    pub(super) fn start_due_metadata(&mut self) {
        let due: Vec<_> = self
            .project
            .iter()
            .flat_map(|p| &p.document.assets)
            .filter(|a| a.header_read_due())
            .map(|a| a.id.clone())
            .collect();
        for id in due {
            self.start_metadata(&id, false);
        }
    }

    pub(super) fn start_metadata(&mut self, id: &str, inspect: bool) {
        if self.shutting_down || !self.native_data_available() {
            return;
        }
        let Some((path, intent, cache)) = self.project.as_ref().and_then(|p| {
            p.document
                .asset(id)
                .map(|a| (p.resolve(&a.path), a.intent, p.data_root().join("cache")))
        }) else {
            return;
        };
        let asset = id.to_owned();
        let files = self.file_reads();
        self.metadata_pending += 1;
        self.start_local(
            None,
            Some(format!(
                "Reading scan details for {}",
                path.lexical()
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            )),
            move |canceled| {
                let result = local::stored(files, path.lexical(), Some(&cache), None, &canceled);
                LocalEvent::Metadata {
                    inspect,
                    asset,
                    intent,
                    result,
                }
            },
        );
    }

    pub(super) fn submit_imports(&mut self) {
        let catalog = self.engine.as_ref().and_then(|e| e.catalog());
        if catalog.is_none() && self.model.backend.can("describe") {
            return;
        }
        let settings = if catalog
            .and_then(|catalog| catalog.definition("Inspect"))
            .and_then(|s| s.pointer("/properties/previews"))
            .is_some()
        {
            json!({"previews":true})
        } else {
            json!({})
        };
        while let Some((id, intent)) = self.imports.pop_front() {
            if self
                .engine
                .as_ref()
                .is_none_or(|e| e.execution_capacity() < 58)
            {
                self.imports.push_front((id, intent));
                break;
            }
            if let Some(project) = &self.project
                && project
                    .document
                    .asset(&id)
                    .is_some_and(|a| a.intent == intent)
                && let Ok(input) = project.capture(&id)
                && let Err(error) = self.capture_jobs(vec![project::Job::new(
                    "inspect",
                    settings.clone(),
                    vec![input],
                )])
            {
                self.model.error = Some(error);
            }
        }
    }

    /// Points asset `id` at `path`, chosen by the user after its data moved.
    pub(super) fn relink(&mut self, id: &str, path: &Path) {
        let mut reread = true;
        if let Some(project) = &mut self.project {
            let path = project.stored_path(path).lexical().to_owned();
            let root = project.data_root().to_owned();
            if let Some(asset) = project.document.asset_mut(id) {
                asset.relink(path, &root);
                reread = !asset.is_result();
            }
        }
        self.model
            .measurements
            .retain(|measurement| measurement.asset != id);
        self.imaging.invalidate();
        if reread {
            self.start_metadata(id, true);
        }
        self.mark_dirty();
        self.refresh_model();
        self.refresh_images();
    }
}
