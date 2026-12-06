//! Claiming a results folder, exporting into a folder, and copying files between this
//! computer and the connection.
use super::*;

impl AppState {
    /// The worker's answer to claiming a results folder: the project records it, or the
    /// problem is reported where the results folder is chosen.
    pub(super) fn results_claimed(
        &mut self,
        parent: WorkerPath,
        result: Result<WorkerPath, String>,
    ) -> Result<(), String> {
        self.files.loading = false;
        let path = match result {
            Ok(path) => path,
            Err(error) => {
                self.results_problem = Some(error.clone());
                self.report(conditions::Condition::ResultsFolder, error);
                return Ok(());
            }
        };
        let project = self.project.as_mut().ok_or("No project")?;
        project.document.results = Some(path);
        project.document.requested_results = None;
        project.changed()?;
        project.flush()?;
        self.preferences
            .results_folders
            .insert(self.machine().to_owned(), parent);
        self.files.close_browser();
        self.verified(Ok(()));
        if let Some((scan, folder)) = self.files.first_scan.take() {
            self.import_selected(vec![(scan.lexical().into(), folder)]);
        }
        self.preferences.save()
    }

    pub(in crate::app) fn claim_results(
        &mut self,
        files: FileReads,
        path: WorkerPath,
        name: String,
        id: String,
        exact: bool,
    ) {
        let cmd = json!({"type":"project_results","action":"claim","parent":path,"name":name,"project":id,"exact":exact});
        self.files.loading = true;
        self.spawn_local(None, move |_| {
            LocalEvent::FilePanel(FileReply::Claimed(
                path,
                files.request(cmd).and_then(|reply| match reply {
                    ResultValue::ProjectResults { path } => Ok(path),
                    _ => Err("Expected a results folder".into()),
                }),
            ))
        });
    }

    pub(super) fn export_to_folder(
        &mut self,
        asset: &str,
        format: &str,
        name: &str,
        path: &WorkerPath,
        folder: bool,
    ) -> Result<(), String> {
        if !folder {
            return Err("Choose a destination folder".into());
        }
        let dest = path.join(name).lexical().to_owned();
        if self.model.active_asset.as_deref() != Some(asset) {
            return Err("Select the result to export".into());
        }
        if self.interchange_format().is_some() {
            self.ui.export_path = Some(dest);
        } else {
            let input = self
                .project
                .as_ref()
                .ok_or("Open a project")?
                .capture(asset)?;
            self.queue_export(input, dest, format)?;
        }
        Ok(())
    }

    pub(super) fn transfer_dialog(&mut self, action: Action, tx: &mut Tx) -> Result<(), String> {
        let files = self.file_reads().ok_or("Not connected")?;
        let epoch = self.connection_epoch;
        if matches!(action, Action::Download) {
            let (source, size) = self.files.selected.clone().ok_or("Choose a file")?;
            studio_core::transfer::check_size(size).map_err(|e| e.to_string())?;
            tx.save_file(
                FileDialogOptions {
                    title: "Copy to this computer".into(),
                    file_name: Some(source.name().into()),
                    ..Default::default()
                },
                move |s: &mut AppState, result, _| {
                    if epoch != s.connection_epoch {
                        return;
                    }
                    match result {
                        Ok(Some(dest)) => s.spawn_local(None, move |_| {
                            LocalEvent::FilePanel(FileReply::Transferred(
                                files.download(&source, size, &dest).map(|()| {
                                    (
                                        format!(
                                            "Copied {} to this computer: {}",
                                            source.name(),
                                            dest.display()
                                        ),
                                        Copied::Here(dest.clone()),
                                    )
                                }),
                            ))
                        }),
                        Err(e) => s.file_reply(FileReply::Transferred(Err(e.to_string()))),
                        Ok(None) => {}
                    }
                },
            );
        } else {
            let folder = self
                .files
                .listing
                .as_ref()
                .filter(|list| list.directory && list.writable)
                .ok_or("Choose a writable folder")?
                .path
                .clone();
            tx.open_file(
                FileDialogOptions {
                    title: "Copy from this computer".into(),
                    ..Default::default()
                },
                move |s: &mut AppState, result, _| {
                    if epoch != s.connection_epoch {
                        return;
                    }
                    match result {
                        Ok(Some(source)) => s.spawn_local(None, move |_| {
                            let result = source
                                .file_name()
                                .and_then(|s| s.to_str())
                                .ok_or("Choose a file with a UTF-8 name".into())
                                .and_then(|name| {
                                    let dest = folder.join(name);
                                    files.upload(&source, &dest).map(|()| {
                                        (
                                            format!("Copied {name} from this computer to {folder}"),
                                            Copied::There(folder.clone()),
                                        )
                                    })
                                });
                            LocalEvent::FilePanel(FileReply::Transferred(result))
                        }),
                        Err(e) => s.file_reply(FileReply::Transferred(Err(e.to_string()))),
                        Ok(None) => {}
                    }
                },
            );
        }
        Ok(())
    }
}
