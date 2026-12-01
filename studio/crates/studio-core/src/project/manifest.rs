use super::*;

mod v3;

impl Document {
    pub(super) fn data_root<'a>(&'a self, manifest_folder: &'a Path) -> &'a Path {
        let results = self.results.as_ref().map(WorkerPath::lexical);
        if self.connection.is_some() {
            results.unwrap_or(Path::new(""))
        } else {
            results
                .filter(|p| p.is_absolute())
                .unwrap_or(manifest_folder)
        }
    }
}

/// The manifest version this Studio writes.
pub const VERSION: u32 = 4;

/// A project file as this Studio keeps it, migrating one written by an earlier version.
pub(super) fn upgrade(mut value: Value) -> Result<Document, String> {
    match value["version"].as_u64() {
        Some(4) => {}
        Some(3) => v3::migrate(&mut value),
        Some(other) => return Err(format!("This Studio can't open project version {other}")),
        None => return Err("The project file has no version".into()),
    }
    serde_json::from_value(value).map_err(|e| format!("The project file is damaged: {e}"))
}

pub(super) fn validate_document(document: &Document) -> Result<(), String> {
    let mut ids = BTreeSet::new();
    for id in document
        .assets
        .iter()
        .map(|a| &a.id)
        .chain(document.jobs.iter().map(|j| &j.id))
    {
        if id.is_empty() || !ids.insert(id) {
            return Err("Project contains empty or duplicate identifiers".into());
        }
    }
    for job in &document.jobs {
        if job.script.is_some()
            && !job
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err("Invalid worker job directory name".into());
        }
    }
    for asset in &document.assets {
        if asset.managed
            && (asset.path.lexical().is_absolute()
                || asset
                    .path
                    .lexical()
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir)))
        {
            return Err("Managed project data must stay inside its project directory".into());
        }
    }
    Ok(())
}
