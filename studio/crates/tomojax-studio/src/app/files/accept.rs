//! The browser's Open: the selected file or folder, or a path typed but not yet opened.
use super::*;

impl AppState {
    pub(super) fn accept_file(&mut self) -> Result<(), String> {
        let Panel::Browser(purpose) = self.files.panel.clone() else {
            return Ok(());
        };
        if self.files.loading {
            return Ok(());
        }
        let list = self.files.listing.as_ref().ok_or("Choose a folder")?;
        // A path typed but not yet opened is where the person means: open it first.
        let typed = self.files.path.text.trim();
        if self.files.selected.is_none()
            && self.files.picked.is_empty()
            && !typed.is_empty()
            && typed != list.path.to_string()
        {
            let typed = typed.into();
            return self.list_folder(Some(typed), None);
        }
        let path = self
            .files
            .selected
            .as_ref()
            .map_or(&list.path, |(path, _)| path)
            .clone();
        let folder = self.files.selected.is_none() && list.directory;
        let writable = list.writable;
        let parent = if folder {
            Some(path.clone())
        } else {
            path.parent()
        };
        if let Some(parent) = parent {
            self.remember_folder(parent)?;
        }
        match purpose {
            Purpose::FirstScan => {
                self.files.first_scan = Some((path, folder));
                return self.choose_results();
            }
            Purpose::Results => {
                if !folder || !writable {
                    return Err("Choose a writable folder for results".into());
                }
                let files = self.browsing_files()?;
                let doc = &self.project.as_ref().ok_or("Open a project")?.document;
                let source = managed_source(self.files.first_scan.as_ref(), self.ui.import_copy);
                if !outside_source(&path, &doc.name, source.as_ref()) {
                    return Err(
                        "Choose a results folder outside the acquisition being copied.".into(),
                    );
                }
                self.claim_results(files, path, doc.name.clone(), doc.id.clone(), false);
                return Ok(());
            }
            Purpose::Import if !self.files.picked.is_empty() => {
                let picked = std::mem::take(&mut self.files.picked);
                self.import_selected(
                    picked
                        .into_iter()
                        .map(|file| (file.lexical().into(), false))
                        .collect(),
                )
            }
            Purpose::Import => self.import_selected(vec![(path.lexical().into(), folder)]),
            Purpose::Series => {
                if !folder {
                    return Err("Choose the folder containing the scans".into());
                }
                self.add_series(path)?;
            }
            Purpose::Folder => {
                if !folder {
                    return Err("Choose an acquisition folder".into());
                }
                let files = self.browsing_files()?;
                self.spawn_local(None, move |_| {
                    LocalEvent::FilePanel(FileReply::Imported(acquisitions(&files, &path)))
                });
            }
            Purpose::Relink(id, expected) => {
                if expected != folder {
                    return Err(format!(
                        "Choose a {}",
                        if expected { "folder" } else { "file" }
                    ));
                }
                self.relink(&id, path.lexical());
            }
            Purpose::Export {
                format,
                name,
                asset,
            } => {
                self.export_to_folder(&asset, &format, &name, &path, folder)?;
            }
            Purpose::Browse => {}
        }
        self.files.close_browser();
        Ok(())
    }

    /// Puts `folder` first in this machine's recent folders, which the browser opens at.
    fn remember_folder(&mut self, folder: WorkerPath) -> Result<(), String> {
        let machine = self.machine().to_owned();
        let recent = self.preferences.recent_folders.entry(machine).or_default();
        recent.retain(|p| p != &folder);
        recent.insert(0, folder);
        recent.truncate(5);
        self.preferences.save()
    }
}
