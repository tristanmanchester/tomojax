//! Comparing results: any number of them, of one scan or across scans.
use super::*;

impl AppState {
    /// Compare these results, in this order.
    pub(crate) fn compare_results(&mut self, ids: Vec<String>) -> Result<(), String> {
        let [first, second, ..] = ids.as_slice() else {
            return Err("Comparing needs two results or more".into());
        };
        self.model.compare_left = Some(first.clone());
        self.model.compare_right = Some(second.clone());
        self.model.selected_assets = ids.iter().cloned().collect();
        self.set_workspace(Workspace::Compare);
        self.refresh_model();
        self.refresh_images();
        Ok(())
    }
}
