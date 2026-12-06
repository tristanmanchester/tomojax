use super::*;

impl AppState {
    pub(in crate::app) fn open_existing_dialog(tx: &mut Tx) {
        tx.open_folder(
            FileDialogOptions {
                title: "Open a TomoJAX project directory".into(),
                ..Default::default()
            },
            |s: &mut AppState, result, tx| match result {
                Ok(Some(path)) => {
                    if let Err(error) = s.open_project(&path, false) {
                        s.model.error = Some(error);
                    }
                    s.refresh_model();
                    tx.wake_after(Duration::from_millis(50));
                }
                Ok(None) => {}
                Err(error) => s.model.error = Some(error.to_string()),
            },
        );
    }

    /// Opens the system's folder dialog for a project's results folder on this computer.
    pub(super) fn choose_project_folder(tx: &mut Tx) {
        tx.open_folder(
            FileDialogOptions {
                title: "Choose the results folder".into(),
                ..Default::default()
            },
            |s: &mut AppState, result, _| match result {
                Ok(Some(path)) => s.files.results_path = TextEdit::new(path.display().to_string()),
                Ok(None) => {}
                Err(error) => s.files.error = Some(error.to_string()),
            },
        );
    }

    /// The folder a new project uses when its results field is left blank: the connection's
    /// saved results folder, or a folder named after the project in Studio's data folder.
    pub(crate) fn default_results_folder(&self) -> String {
        if let Some(connection) = &self.files.new_connection {
            return Profile::load(connection)
                .ok()
                .and_then(|p| p.results)
                .unwrap_or_default();
        }
        let name = self.files.project_name.text.trim();
        if name.is_empty() || Path::new(name).file_name().and_then(|s| s.to_str()) != Some(name) {
            return String::new();
        }
        crate::preferences::Preferences::data_dir()
            .join("projects")
            .join(name)
            .display()
            .to_string()
    }

    pub(in crate::app) fn project_dialog(
        &mut self,
        editing: bool,
        tx: &mut Tx,
    ) -> Result<(), String> {
        self.file_action(Action::Connections(true), tx)?;
        self.files.dialog = if editing {
            ProjectDialog::Settings
        } else {
            ProjectDialog::New
        };
        if editing {
            self.edit_project_settings()?;
        } else {
            self.files.project_name = Default::default();
            self.files.new_connection = None;
            self.files.results_path = TextEdit::default();
        }
        tx.focus_when_shown("project-name", true);
        Ok(())
    }

    fn edit_project_settings(&mut self) -> Result<(), String> {
        let project = self.project.as_ref().ok_or("Open a project")?;
        self.files.project_name = TextEdit::new(&project.document.name);
        self.files.new_connection = project.document.connection.clone();
        let folder = project
            .document
            .requested_results
            .as_ref()
            .map_or(project.data_root(), project::ResultsDestination::path);
        self.files.results_path = TextEdit::new(folder.display().to_string());
        Ok(())
    }

    pub(super) fn save_project_settings(&mut self) -> Result<(), String> {
        let project = self.project.as_ref().ok_or("Open a project")?;
        let name = self.files.project_name.text.trim().to_owned();
        if name.is_empty() {
            return Err("Enter a project name".into());
        }
        let folder = Path::new(self.files.results_path.text.trim());
        let connection = self.files.new_connection.clone();
        let old = project
            .document
            .requested_results
            .as_ref()
            .map_or(project.data_root(), project::ResultsDestination::path);
        let moved = connection != project.document.connection || folder != old;
        if moved {
            self.can_switch_project()?;
            if project.document.jobs.iter().any(|j| j.status.active()) {
                return Err(
                    "Wait for the project's runs to finish before changing its location.".into(),
                );
            }
            if !folder.is_absolute() || folder.file_name().is_none() {
                return Err("Enter the full path of the results folder".into());
            }
            if connection.is_none() {
                if project
                    .document
                    .jobs
                    .iter()
                    .any(|j| j.script.is_some() && !folder.join("jobs").join(&j.id).is_dir())
                    || project.document.assets.iter().any(|a| {
                        a.path.lexical().is_relative() && !folder.join(a.path.lexical()).exists()
                    })
                {
                    return Err(
                        "Choose the folder holding this project's jobs and managed scans.".into(),
                    );
                }
                if folder != project.root && folder.join(project::MANIFEST).exists() {
                    return Err("This folder belongs to another project.".into());
                }
                Project::prepare_local_folders(folder)?;
            }
        }
        let project = self.project.as_mut().ok_or("Open a project")?;
        let previous = project.document.clone();
        project.document.name = name.clone();
        if moved {
            let empty = project.document.jobs.is_empty() && project.document.assets.is_empty();
            project.document.connection = connection;
            if project.document.connection.is_some() && empty {
                project.document.results = None;
                project.document.requested_results =
                    Some(project::ResultsDestination::Exact(folder.into()));
            } else {
                project.document.results = Some(
                    if folder == project.root && project.document.connection.is_none() {
                        ".".into()
                    } else {
                        folder.into()
                    },
                );
                project.document.requested_results = None;
            }
        }
        if let Err(error) = project.changed().and_then(|()| project.flush()) {
            project.document = previous;
            project.changed()?;
            return Err(error);
        }
        self.recent_names.insert(project.root.clone(), name);
        self.files.close_browser();
        if moved {
            self.connection_epoch += 1;
            self.opened.reset();
            self.validation.reset();
            self.live.clear();
            self.form_context = Default::default();
            self.select_project_source();
            self.refresh_images();
        }
        Ok(())
    }

    pub(super) fn create_from_dialog(&mut self) -> Result<(), String> {
        let name = self.files.project_name.text.trim().to_owned();
        if name.is_empty() {
            return Err("Enter a project name".into());
        }
        let connection = self.files.new_connection.clone();
        let typed = self.files.results_path.text.trim();
        let destination = PathBuf::from(if typed.is_empty() && connection.is_none() {
            self.default_results_folder()
        } else {
            typed.to_owned()
        });
        if !destination.is_absolute() || (connection.is_none() && destination.file_name().is_none())
        {
            return Err("Enter the full path of the results folder".into());
        }
        let root = if connection.is_some() {
            crate::preferences::Preferences::data_dir()
                .join("projects")
                .join(project::new_id("project"))
        } else {
            destination.clone()
        };
        let result = self.open_project(&root, true);
        if let Err(error) = result {
            self.files.new_connection = connection;
            return Err(error);
        }
        let project = self
            .project
            .as_mut()
            .ok_or("The new project could not be opened")?;
        project.document.name = name;
        project.document.requested_results = connection.map(|_| project::ResultsDestination::In {
            parent: destination.into(),
        });
        project.changed()?;
        project.flush()?;

        self.refresh_model();
        Ok(())
    }
}
