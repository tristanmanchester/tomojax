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

    pub(crate) fn default_results_folder(&self) -> String {
        let name = self.files.project_name.text.trim();
        if name.is_empty() || Path::new(name).file_name().and_then(|s| s.to_str()) != Some(name) {
            return String::new();
        }
        let parent = if let Some(name) = &self.files.new_connection {
            Profile::load(name)
                .ok()
                .and_then(|p| p.results)
                .map(PathBuf::from)
        } else {
            Some(crate::preferences::Preferences::data_dir().join("projects"))
        };
        parent
            .map(|p| p.join(name).display().to_string())
            .unwrap_or_default()
    }

    pub(super) fn create_from_dialog(&mut self) -> Result<(), String> {
        let name = self.files.project_name.text.trim().to_owned();
        if name.is_empty() {
            return Err("Enter a project name".into());
        }
        let destination = PathBuf::from(self.files.results_path.text.trim());
        if !destination.is_absolute() || destination.file_name().is_none() {
            return Err("Enter the full path of the results folder".into());
        }
        let connection = self.files.new_connection.clone();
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
        project.document.requested_results = connection.map(|_| destination.into());
        project.changed()?;
        project.flush()?;

        self.refresh_model();
        Ok(())
    }
}
