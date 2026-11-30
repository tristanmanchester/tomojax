//! An imported TIFF has no projection or volume role until the person importing it chooses.
use super::*;
use rune::TextEdit;

#[derive(Default)]
pub(crate) struct Draft {
    pub editing: bool,
    pub error: Option<String>,
    pub volume: bool,
    pub reverse: bool,
    pub pitch: TextEdit,
    pub unit: TextEdit,
    pub angles: TextEdit,
    pub flats: TextEdit,
    pub darks: TextEdit,
    pub reading: bool,
}

impl AppState {
    pub(crate) fn stack_asset(&self) -> Option<&Asset> {
        self.project
            .as_ref()?
            .document
            .asset(self.model.active_asset.as_ref()?)
    }

    pub(crate) fn stack_question(&self) -> bool {
        self.stack_asset().is_some_and(|a| {
            a.kind == "image_stack"
                || (self.ui.stack.editing && a.inspection["image_stack"] == true)
        })
    }
    pub(crate) fn answered_stack(&self) -> bool {
        self.stack_asset()
            .is_some_and(|a| a.kind != "image_stack" && a.inspection["image_stack"] == true)
    }
    pub(crate) fn edit_stack(&mut self) {
        let Some(a) = self.stack_asset() else { return };
        let settings = &a.inspection["settings"];
        let field = |key: &str| TextEdit::new(settings[key].as_str().unwrap_or(""));
        self.ui.stack = Draft {
            editing: true,
            error: None,
            volume: settings["volume"] == true,
            reverse: settings["reverse"] == true,
            pitch: TextEdit::new(
                settings["pitch"]
                    .as_f64()
                    .map(|n| n.to_string())
                    .unwrap_or_default(),
            ),
            unit: field("unit"),
            angles: field("angles"),
            flats: field("flats"),
            darks: field("darks"),
            reading: false,
        };
        self.ui.inspector_open = true;
    }

    pub(super) fn submit_stack(&mut self) {
        self.ui.stack.error = self.open_stack().err();
    }

    fn open_stack(&mut self) -> Result<(), String> {
        let files = self
            .file_reads()
            .ok_or("Connect to the data machine first")?;
        let edit = &self.ui.stack;
        let mut settings = json!({"volume":edit.volume});
        if edit.volume {
            settings["reverse"] = json!(edit.reverse);
            settings["unit"] = json!(edit.unit.text.trim());
            if !edit.pitch.text.trim().is_empty() {
                let pitch = edit
                    .pitch
                    .text
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite() && *n > 0.)
                    .ok_or("Enter a positive voxel size")?;
                settings["pitch"] = json!(pitch);
            }
        } else {
            for (key, value) in [
                ("angles", &edit.angles),
                ("flats", &edit.flats),
                ("darks", &edit.darks),
            ] {
                let path = value.text.trim();
                if !path.is_empty() {
                    if !Path::new(path).is_absolute() {
                        return Err("Enter the full path on the data machine".into());
                    }
                    settings[key] = json!(path);
                }
            }
            if settings["angles"].is_null() {
                return Err("Choose an angles file in degrees".into());
            }
        }
        let id = self
            .model
            .active_asset
            .clone()
            .ok_or("Select the image stack")?;
        let project = self.project.as_mut().ok_or("Open a project")?;
        let asset = project
            .document
            .asset_mut(&id)
            .ok_or("Select the image stack")?;
        asset.intent += 1;
        let intent = asset.intent;
        let path = asset.path.clone();
        let cache = project.data_root().join("cache");
        let request = json!({"type":"read_image_stack","path":project.resolve(&path),"cache":cache,"settings":settings});
        self.ui.stack.reading = true;
        self.spawn_local(None, move |_| {
            let result = files.request(request).and_then(|reply| match reply {
                ResultValue::Stored {
                    kind: Some(kind),
                    arrays,
                    report,
                } => Ok((kind, arrays, report)),
                _ => Err("Expected image stack metadata".into()),
            });
            LocalEvent::Stack(id, intent, result)
        });
        Ok(())
    }

    pub(super) fn stack_read(
        &mut self,
        id: &str,
        intent: u64,
        result: Result<local::HeaderMetadata, String>,
    ) {
        let Some(asset) = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(id))
            .filter(|a| a.intent == intent)
        else {
            return;
        };
        let active = self.model.active_asset.as_deref() == Some(id);
        if active {
            self.ui.stack.reading = false;
        }
        let (kind, arrays, report) = match result {
            Ok(read) => read,
            Err(error) => {
                if active {
                    self.ui.stack.error = Some(error);
                } else {
                    self.model.error = Some(error);
                }
                return;
            }
        };
        let volume = kind == "array";
        let settings = &report["settings"];
        asset.open_parameters = if volume {
            Value::Null
        } else {
            let mut params =
                json!({"kind":"frames","angles":{"type":"npy","path":settings["angles"]}});
            for key in ["flats", "darks"] {
                if !settings[key].is_null() {
                    params[key] = settings[key].clone();
                }
            }
            params
        };
        asset.provenance = None;
        asset.arrays.clear();
        self.record_read(id, Ok((kind, arrays)), report);
        if active {
            self.ui.stack = Default::default();
            if volume {
                self.set_workspace(Workspace::Explore);
                self.ui.main_view = PlaneKind::Axial;
                self.ui.volume_mode = VolumeMode::Planes;
            } else {
                self.show_step(studio_core::recipe::Step::Load);
            }
        }
        self.refresh_model();
        self.refresh_images();
    }
}
