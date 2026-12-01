//! The Recent projects the project menu lists, each by its own name.
use super::*;

impl AppState {
    pub(super) fn recent_projects(&mut self) -> Vec<RecentProject> {
        let names = &mut self.recent_names;
        let open = self
            .project
            .as_ref()
            .map(|p| (p.root.clone(), p.document.name.clone()));
        self.preferences
            .recent
            .iter()
            .map(|p| RecentProject {
                // A name read from a manifest is kept; a project not saved yet is named by
                // its folder until it is.
                name: open
                    .as_ref()
                    .filter(|(root, _)| root == p)
                    .map(|(_, name)| name.clone())
                    .or_else(|| names.get(p).cloned())
                    .or_else(|| {
                        let name = project::manifest_name(p)?;
                        names.insert(p.clone(), name.clone());
                        Some(name)
                    })
                    .unwrap_or_else(|| p.file_name().unwrap_or_default().to_string_lossy().into()),
                path: p.to_string_lossy().into(),
                available: p.join(project::MANIFEST).is_file(),
            })
            .collect()
    }
}
