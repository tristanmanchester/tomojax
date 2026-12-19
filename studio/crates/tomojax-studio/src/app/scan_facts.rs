//! What describes a scan beyond its file: the geometry to use where the file says nothing or
//! says it wrong, and a pinned centre of rotation. Runs open the scan with it; recipes do not
//! hold it.
use super::*;

/// Whether an item is a scan a recipe runs on: measured or simulated projections, raw or
/// corrected, but not a volume, an alignment or a result.
pub(crate) fn scan_runs_recipe(asset: &Asset) -> bool {
    // An image stack waits for its question to be answered before it is a scan.
    asset.kind != "image_stack"
        && (matches!(asset.kind.as_str(), "scan" | "frames" | "simulation")
            || (!asset.is_result() && asset.projections().is_some()))
}

impl AppState {
    /// The active item when it is a scan a recipe runs on.
    pub(crate) fn active_scan(&self) -> Option<&Asset> {
        let id = self.model.active_asset.as_ref()?;
        let asset = self.project.as_ref()?.document.asset(id)?;
        scan_runs_recipe(asset).then_some(asset)
    }

    /// The active scan's views: a raw stack's leave out the flats and darks its image key
    /// marks; otherwise every one of `stored`.
    pub(crate) fn sample_views(&self, stored: usize) -> usize {
        self.active_scan()
            .and_then(|scan| scan.inspection.pointer("/flats_darks/sample_count"))
            .and_then(Value::as_u64)
            .map_or(stored, |samples| samples as usize)
    }

    /// The detector column the latest run that aligned the scan found its centre of rotation
    /// at.
    pub(crate) fn found_centre(&self, scan: &Asset) -> Option<f64> {
        let jobs = &self.project.as_ref()?.document.jobs;
        jobs.iter()
            .rev()
            .filter(|j| j.inputs.first().is_some_and(|i| i.asset == scan.id))
            .filter(|j| j.planned.iter().any(|p| !p.found_by.is_empty()))
            .find_map(|j| j.found.column)
    }

    /// The detector column the scan's next run will most likely find its centre at: the one
    /// pinned, else the one its latest alignment found.
    pub(crate) fn known_centre(&self, scan: &Asset) -> Option<f64> {
        pinned_column(scan).or_else(|| self.found_centre(scan))
    }

    /// Make `column` the scan's centre of rotation, which its runs then do not fit; `None`
    /// lets runs fit it again.
    pub(super) fn pin_centre(&mut self, column: Option<f64>) -> Result<(), String> {
        let scan = self.page_scan().ok_or("Select a scan")?;
        let (columns, pitch) =
            detector_columns(scan).ok_or("Studio hasn't read this scan's detector yet")?;
        let mut load = scan.load_settings();
        match column {
            Some(column) => {
                let vertical = load["geometry"]["detector_center"][1]
                    .as_f64()
                    .unwrap_or(0.);
                if !load["geometry"].is_object() {
                    load["geometry"] = json!({});
                }
                let offset = ((columns as f64 - 1.) / 2. - column) * pitch;
                load["geometry"]["detector_center"] = json!([offset, vertical]);
            }
            None => {
                if let Some(geometry) = load["geometry"].as_object_mut() {
                    geometry.remove("detector_center");
                }
            }
        }
        let id = scan.id.clone();
        self.set_load(&id, load)?;
        self.model.status = match column {
            Some(column) => format!(
                "Runs of this scan now take column {} as the centre of rotation",
                crate::ui::column(column)
            ),
            None => "Runs of this scan fit the centre of rotation again".into(),
        };
        Ok(())
    }

    /// Keep what the geometry fields hold on the scan they describe, and load the fields
    /// when the Scans page moves to another scan. Runs each frame on the Scans page.
    pub(super) fn sync_scan_geometry(&mut self) -> bool {
        if self.ui.workspace != Workspace::Scans {
            return false;
        }
        let Some(scan) = self.page_scan() else {
            return false;
        };
        if self.ui.geometry.scan != scan.id {
            self.ui.geometry = geometry_edit(scan);
            return true;
        }
        let geometry = self.geometry_from_fields(scan);
        let mut load = scan.load_settings();
        if geometry.as_object().is_some_and(|g| g.is_empty()) {
            if let Some(load) = load.as_object_mut() {
                load.remove("geometry");
            }
        } else {
            load["geometry"] = geometry;
        }
        if load == scan.load_settings() {
            return false;
        }
        let id = scan.id.clone();
        self.set_load(&id, load).is_ok()
    }

    fn set_load(&mut self, id: &str, load: Value) -> Result<(), String> {
        let asset = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(id))
            .ok_or("Select a scan")?;
        asset.load = if load.as_object().is_some_and(|l| l.is_empty()) {
            Value::Null
        } else {
            load
        };
        self.mark_dirty();
        Ok(())
    }

    /// The geometry the fields describe, on top of the scan's other settings (a pinned
    /// centre stays). A value left empty, or a geometry the file already records, is left to
    /// the file.
    fn geometry_from_fields(&self, scan: &Asset) -> Value {
        let mut fields = scan.load_settings()["geometry"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let edit = &self.ui.geometry;
        for key in ["kind", "tilt", "source_to_axis", "source_to_detector"] {
            fields.remove(key);
        }
        let recorded = recorded_geometry(scan);
        let shown = edit.shown(recorded);
        let mut declare = !shown.is_empty() && Some(shown) != recorded;
        let number = |text: &rune::TextEdit| text.text.trim().parse::<f64>().ok();
        let values: &[(&str, &rune::TextEdit)] = match shown {
            "lamino" => &[("tilt", &edit.tilt)],
            "cone" => &[
                ("source_to_axis", &edit.source_to_axis),
                ("source_to_detector", &edit.source_to_detector),
            ],
            _ => &[],
        };
        for (key, text) in values {
            if let Some(value) = number(text) {
                // Overriding a distance or tilt declares a geometry, even
                // when its kind is the same as the file's.
                declare = true;
                fields.insert((*key).into(), value.into());
            }
        }
        if declare {
            fields.insert("kind".into(), shown.into());
        }
        Value::Object(fields)
    }
}

/// What the scan still needs before it can run, in words, if anything.
pub(crate) fn geometry_missing(scan: &Asset) -> Option<&'static str> {
    let geometry = &scan.opened()["geometry"];
    let Some(kind) = geometry["kind"]
        .as_str()
        .or_else(|| recorded_geometry(scan))
    else {
        // A file not read yet is read as the run opens it, and TomoJAX takes what it records.
        return records_no_geometry(scan).then_some(
            "Choose the scan's geometry under Geometry in What was read. Its file does not record one, and aligning and reconstructing need it.",
        );
    };
    // A successful load during inspection resolved the file's geometry.
    // A pinned centre alone leaves that geometry in place.
    if geometry["kind"].is_null()
        && scan
            .inspection
            .pointer("/loading/message")
            .is_some_and(Value::is_null)
    {
        return None;
    }
    let declared = |key: &str| !geometry[key].is_null();
    match kind {
        "lamino" if !declared("tilt") => {
            Some("Enter the laminography tilt under Geometry in What was read to run this scan.")
        }
        "cone" if !declared("source_to_axis") || !declared("source_to_detector") => {
            Some("Enter the source distances under Geometry in What was read to run this scan.")
        }
        _ => None,
    }
}

/// The detector column the scan's runs take as the centre of rotation, when pinned.
pub(crate) fn pinned_column(scan: &Asset) -> Option<f64> {
    let (columns, pitch) = detector_columns(scan)?;
    let offset = scan.opened()["geometry"]["detector_center"][0].as_f64()?;
    Some((columns as f64 - 1.) / 2. - offset / pitch)
}

/// Whether TomoJAX read the scan's file and found no rotation axis or pixel scale in it.
/// It then needs the geometry declared before it aligns or reconstructs the scan, so
/// nothing assumes one on the user's behalf.
pub(crate) fn records_no_geometry(scan: &Asset) -> bool {
    scan.inspection
        .pointer("/loading/geometry")
        .and_then(Value::as_str)
        == Some("not_recorded")
}

/// The geometry a scan's file records: "parallel", "cone" or "lamino", or `None` until
/// TomoJAX has read the file, or when it records none.
pub(crate) fn recorded_geometry(scan: &Asset) -> Option<&str> {
    let inspection = &scan.inspection;
    if inspection.is_null() || records_no_geometry(scan) {
        return None;
    }
    Some(
        inspection
            .pointer("/geometry/type")
            .and_then(Value::as_str)
            .unwrap_or("parallel"),
    )
}

/// The scan's detector width and pixel size, from its projections' last axis.
pub(crate) fn detector_columns(scan: &Asset) -> Option<(usize, f64)> {
    let projections = scan.projections()?;
    let columns = *projections.shape.last()?;
    let axis = projections.axes.last()?;
    let pitch = match axis.coordinates {
        crate::protocol::Coordinates::Uniform { spacing, .. } => spacing.abs(),
        _ => return None,
    };
    Some((columns, pitch))
}

/// The fields' copy of a scan's geometry.
fn geometry_edit(scan: &Asset) -> GeometryEdit {
    let load = scan.load_settings();
    let geometry = &load["geometry"];
    let text = |key: &str| {
        rune::TextEdit::new(
            geometry[key]
                .as_f64()
                .map(|v| v.to_string())
                .unwrap_or_default(),
        )
    };
    GeometryEdit {
        scan: scan.id.clone(),
        // Only the person's own choice: what the file records is shown, not chosen, so a
        // later reading of the file is never taken for a choice nobody made.
        kind: geometry["kind"].as_str().unwrap_or_default().to_owned(),
        tilt: text("tilt"),
        source_to_axis: text("source_to_axis"),
        source_to_detector: text("source_to_detector"),
        centre: rune::TextEdit::default(),
    }
}
