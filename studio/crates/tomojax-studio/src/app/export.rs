//! Explore's registered export draft, worker preflight and durable queue entry.
use super::*;
use crate::project::Job;
use crate::protocol::{ExportFormat, Storage};
use crate::ui::model::Export;
use rune::{FileDialogOptions, Tx};

impl Export {
    pub(super) fn for_asset(asset: &project::Asset) -> Self {
        match asset.kind.as_str() {
            "reconstruction" | "simulation" => Self::Volume,
            "alignment" if asset.volume().is_some() => Self::Volume,
            "feature"
                if asset
                    .arrays
                    .get("mask")
                    .is_some_and(|mask| mask.axes.iter().all(|axis| axis.frame == "volume")) =>
            {
                Self::Volume
            }
            "scan" | "alignment" | "feature" => Self::Dataset,
            "frames" => Self::Unavailable,
            _ => Self::Array,
        }
    }
}

impl AppState {
    pub(super) fn export_array(&mut self, job: &Job) {
        let Some(input) = job.inputs.first().cloned() else {
            self.fail_job(&job.id, "Array export needs an input", false);
            return;
        };
        let Some(destination) = job
            .parameters
            .get("path")
            .and_then(Value::as_str)
            .map(PathBuf::from)
        else {
            self.fail_job(&job.id, "Array export needs a destination", false);
            return;
        };
        let id = job.id.clone();
        let files = self.file_reads();
        self.spawn_local(Some(id.clone()), move |canceled| {
            let result = (|| {
                let mut sources = Vec::new();
                let mut arrays = input.arrays;
                for (index, array) in arrays.values_mut().enumerate() {
                    let mut copy = |storage: &mut Storage, suffix: &str| -> Result<(), String> {
                        let Storage::Npy { path, artifact } = storage else {
                            return Err("This export copies arrays saved as .npy files only".into());
                        };
                        let name = format!("array-{index}{suffix}.npy");
                        sources.push(json!({"name":name,"path":path,"artifact":artifact}));
                        *storage = Storage::Npy {path:name, artifact:None};
                        Ok(())
                    };
                    copy(&mut array.storage, "")?;
                    for (axis, dimension) in array.axes.iter_mut().enumerate() {
                        if let crate::protocol::Coordinates::Coordinates {values} = &mut dimension.coordinates {
                            copy(values, &format!("-axis{axis}"))?;
                        }
                    }
                }
                let document = json!({"format":"tomojax-registered-arrays","version":1,"source":input.path,"arrays":arrays});
                local::copy(files, &destination, sources, json!({"arrays.json":document}), &canceled)
            })();
            LocalEvent::Exported {job:id,result}
        });
    }

    pub(crate) fn active_export_format(&self) -> &str {
        let Some(asset) = self.model.active() else {
            return "";
        };
        match asset.export {
            Export::Array => "array",
            Export::Unavailable => "",
            Export::Volume | Export::Dataset => self
                .catalog
                .export_formats
                .iter()
                .find(|f| {
                    f.name == self.ui.export_format
                        && (!f.spatial_only || asset.export == Export::Volume)
                })
                .map_or("nxs", |f| f.name.as_str()),
        }
    }

    pub(crate) fn interchange_format(&self) -> Option<&ExportFormat> {
        let selected = self.active_export_format();
        self.catalog
            .export_formats
            .iter()
            .find(|f| f.name == selected)
    }

    pub(super) fn export_parameters(&self) -> Result<Value, String> {
        let format = self.interchange_format().ok_or("Choose an export format")?;
        let path = self
            .ui
            .export_path
            .as_deref()
            .ok_or("Choose a destination")?;
        let asset = self.model.active().ok_or("Select a result to export")?;
        let texts = self.export_texts()?;
        let mut parameters = format
            .parameters(&self.catalog, asset.mask, path, |key| {
                texts.get(key).map(String::as_str)
            })
            .map_err(|option| {
                format!(
                    "{}: This isn't valid JSON. Check the brackets, commas and quotes.",
                    crate::wording::label("Export", &option.0)
                )
            })?;
        if asset.export == Export::Dataset && !asset.mask {
            parameters["member"] = json!("projections");
        }
        Ok(parameters)
    }

    /// The export options as the JSON each takes: the crop from its from and to on each
    /// axis, the value range from its low and high, and every other option as typed.
    fn export_texts(&self) -> Result<BTreeMap<String, String>, String> {
        let edits = &self.ui.export_edits;
        let text = |key: &str| edits.get(key).map_or("", |e| e.text.trim());
        let mut out: BTreeMap<String, String> = edits
            .iter()
            .filter(|(key, _)| !key.contains('/'))
            .map(|(key, edit)| (key.clone(), edit.text.clone()))
            .collect();
        let mut axes = vec![];
        for axis in 0..3 {
            let bound = |side: &str| match text(&format!("crop/{axis}/{side}")) {
                "" => Ok(Value::Null),
                t => t
                    .parse::<i64>()
                    .map(Value::from)
                    .map_err(|_| format!("Crop: \"{t}\" is not a whole number")),
            };
            let (from, to) = (bound("from")?, bound("to")?);
            axes.push(if from.is_null() && to.is_null() {
                Value::Null
            } else {
                json!([from, to])
            });
        }
        out.remove("crop");
        if axes.iter().any(|a| !a.is_null()) {
            out.insert("crop".into(), Value::Array(axes).to_string());
        }
        out.remove("range");
        match (text("range/low"), text("range/high")) {
            ("", "") => {}
            ("", _) | (_, "") => {
                return Err("Value range: give both the low and the high value, or neither".into());
            }
            (low, high) => {
                let number = |t: &str| {
                    t.parse::<f64>()
                        .map_err(|_| format!("Value range: \"{t}\" is not a number"))
                };
                out.insert(
                    "range".into(),
                    json!([number(low)?, number(high)?]).to_string(),
                );
            }
        }
        Ok(out)
    }

    pub(super) fn export_dialog(&mut self, format: &str, tx: &mut Tx) -> Result<(), String> {
        let id = self
            .model
            .active_asset
            .as_deref()
            .ok_or("Select a result to export")?;
        let input = self.project.as_ref().ok_or("No project")?.capture(id)?;
        if format.is_empty() {
            return Err("Correct raw frames before exporting them".into());
        }
        let entry = self
            .catalog
            .export_formats
            .iter()
            .find(|f| f.name == format);
        let folder = format == "array" || entry.is_some_and(|f| f.layout == "directory");
        let suffix = entry
            .map(|f| f.suffixes.first().map_or("-slices", String::as_str))
            .unwrap_or(if format == "array" { "-array" } else { ".nxs" });
        let name = format!("{}{suffix}", input.name.replace(['/', '\\', ':'], "_"));
        if self.remote_project().is_some() {
            return self.file_action(
                files::Action::Browse(files::Purpose::Export {
                    format: format.into(),
                    name,
                    asset: input.asset,
                }),
                tx,
            );
        }
        let format = format.to_string();
        let destination =
            conditions::Condition::ExportDestination(input.asset.clone(), format.clone());
        let chosen = destination.clone();
        let choose = move |state: &mut AppState, path: PathBuf| {
            if state.active_export_format() != format
                || state.model.active_asset.as_ref() != Some(&input.asset)
            {
                return;
            }
            state.resolve(&chosen);
            if state.interchange_format().is_some() {
                state.ui.export_path = Some(path);
            } else if let Err(error) = state.queue_export(input, path, &format) {
                state.report(chosen, error);
            }
        };
        if folder {
            tx.open_folder(
                FileDialogOptions {
                    title: format!("Choose the parent directory for {name}"),
                    ..Default::default()
                },
                move |s: &mut AppState, result, _| match result {
                    Ok(Some(parent)) => choose(s, parent.join(&name)),
                    Err(e) => s.report(destination, e.to_string()),
                    Ok(None) => {}
                },
            );
        } else {
            tx.save_file(
                FileDialogOptions {
                    title: "Choose destination".into(),
                    file_name: Some(name),
                    ..Default::default()
                },
                move |s: &mut AppState, result, _| match result {
                    Ok(Some(path)) => choose(s, path),
                    Err(e) => s.report(destination, e.to_string()),
                    Ok(None) => {}
                },
            );
        }
        Ok(())
    }

    pub(super) fn queue_current_export(&mut self) -> Result<(), String> {
        if !self.export_plan_current() {
            return Err("Wait while Studio checks the export".into());
        }
        let id = self
            .model
            .active_asset
            .as_deref()
            .ok_or("Select a result to export")?;
        let input = self.project.as_ref().ok_or("No project")?.capture(id)?;
        let format = self.active_export_format().to_string();
        let path = self.ui.export_path.clone().ok_or("Choose a destination")?;
        self.queue_export(input, path, &format)?;
        self.ui.export_path = None;
        Ok(())
    }
    pub(super) fn queue_export(
        &mut self,
        input: project::CapturedInput,
        path: PathBuf,
        format: &str,
    ) -> Result<(), String> {
        if self.remote_project().is_none() && path.exists() {
            return Err("That output already exists. Choose a new destination.".into());
        }
        let op = if format == "array" {
            "export_array"
        } else if format == "nxs" {
            "save"
        } else {
            "export"
        };
        let params = if op == "save" {
            // A reconstruction saved without its scan has none to include.
            let scan = input.kind != "reconstruction"
                || self
                    .project
                    .as_ref()
                    .and_then(|p| p.document.asset(&input.asset))
                    .is_none_or(|asset| {
                        asset.inspection.pointer("/projection/found") != Some(&Value::Bool(false))
                    });
            json!({"path":path,"include_scan":scan})
        } else if op == "export" {
            self.export_parameters()?
        } else {
            json!({"path":path})
        };
        let mut job = project::Job::new(op, params, vec![input]);
        job.name = if op == "save" {
            "Save TomoJAX result".into()
        } else {
            format!("Export {format}")
        };
        job.destination = Some(path.into());
        let ids = self.capture_jobs(vec![job])?;
        self.ui.activity.follow(ids);
        self.refresh_model();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    #[ignore = "runs a real worker, the CLI and optional export readers"]
    fn queued_exports_match_the_cli_and_preview_the_returned_plan() {
        let python =
            PathBuf::from(std::env::var_os("TOMOJAX_TEST_PYTHON").expect("installed Python"));
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let script = |program: &str| {
            let result = Command::new(&python)
                .args(["-c", program])
                .current_dir(root)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        };
        script(
            r#"
import numpy as np
import tomojax as tj
grid = tj.Grid(258, 40, 32, 1, 1, 1)
geometry = tj.ParallelGeometry(grid, tj.Detector(258, 32, 1, 1), [0.,90.])
z,y,x = np.indices((32,40,258))
volume = (x + y + z).astype('f4')
tj.save('ramp.nxs', tj.Reconstruction(volume,geometry,'fbp',{},length_unit='mm'))
"#,
        );
        let mut state = AppState::init();
        state.open_project(&root.join("project"), true).unwrap();
        state.engine = crate::app::session::Session::local(
            Engine::spawn_through(
                &python,
                state.relay.as_deref().unwrap_or_default(),
                std::sync::Arc::new(|| {}),
            )
            .unwrap(),
        );
        state.import_paths(vec![root.join("ramp.nxs")]);
        let drive = |state: &mut AppState, done: &dyn Fn(&AppState) -> bool| {
            let until = Instant::now() + Duration::from_secs(45);
            while !done(state) {
                assert!(
                    Instant::now() < until,
                    "worker timed out: {:?} {:?} {:?}",
                    state.model.error,
                    state.model.validation,
                    state.model.jobs
                );
                state.poll();
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        drive(&mut state, &|s| {
            s.model.backend.ready && s.metadata_pending == 0
        });
        state.set_workspace(Workspace::Explore);
        let id = state.project.as_ref().unwrap().document.assets[0]
            .id
            .clone();
        state.model.active_asset = Some(id.clone());
        state.model.selected_assets = [id].into();
        state.ui.main_view = PlaneKind::Axial;
        state.refresh_model();
        for (name, format) in [
            ("volume.tif", "ImageJ TIFF"),
            ("slices", "TIFF slices"),
            ("volume.zarr", "OME-Zarr 0.5"),
            ("volume.example", "Test volume"),
        ] {
            state.ui.export_format = format.into();
            state.ui.export_path = Some(root.join(name));
            state.ui.export_edits.extend([
                ("crop/0/from".into(), rune::TextEdit::new("1")),
                ("crop/0/to".into(), rune::TextEdit::new("31")),
            ]);
            drive(&mut state, &AppState::export_plan_current);
            state.ui.export_edits.extend([
                ("crop/0/from".into(), rune::TextEdit::new("2")),
                ("crop/0/to".into(), rune::TextEdit::new("30")),
            ]);
            assert!(
                state.queue_current_export().is_err(),
                "an old plan admitted a new crop"
            );
            drive(&mut state, &AppState::export_plan_current);
            let Some(Product::Validated { details }) = &state.model.validation.plan else {
                panic!("missing export plan")
            };
            assert_eq!(details["payload_bytes"], 28 * 40 * 258 * 4);
            assert_eq!(details["format"], format);
            state.queue_current_export().unwrap();
            drive(&mut state, &|s| {
                s.project
                    .as_ref()
                    .unwrap()
                    .document
                    .jobs
                    .iter()
                    .all(|job| !job.status.active())
            });
            let job = state
                .project
                .as_ref()
                .unwrap()
                .document
                .jobs
                .last()
                .unwrap();
            assert_eq!(job.status, project::JobStatus::Completed, "{:?}", job.error);
        }
        script(
            r#"
import numpy as np
import tifffile, zarr
from pathlib import Path
from tomojax.cli.main import main
source = Path('ramp.nxs')
for name in ['volume.tif', 'slices', 'volume.zarr', 'volume.example']:
    dest = Path('cli') / name
    assert main(['export', str(source), '-o', str(dest), '--crop', '2:30,:,:']) == 0
    def arrays(path):
        if path.suffix == '.example':
            with path.open('rb') as f:
                f.readline()
                return [np.fromfile(f, dtype='<f4').reshape(28, 40, 258)]
        if path.suffix == '.zarr':
            group = zarr.open_group(path,mode='r')
            return [group[key][:] for key in sorted(group.array_keys())]
        if path.is_dir():
            return [np.stack([tifffile.imread(p) for p in sorted(path.glob('*.tif'))])]
        return [tifffile.imread(path)]
    actual, expected = arrays(Path(name)), arrays(dest)
    assert len(actual) == len(expected) == (2 if name.endswith('.zarr') else 1)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
"#,
        );
        if let Some(settings) = std::env::var_os("TOMOJAX_EXPORT_UI_EVIDENCE") {
            let (path, size, scale): (PathBuf, String, String) =
                serde_json::from_str(settings.to_str().unwrap()).unwrap();
            // Ask about a new destination to display a current plan after the first three commits.
            state.ui.export_format = "ImageJ TIFF".into();
            state.ui.export_path = Some(root.join("detail.tif"));
            drive(&mut state, &AppState::export_plan_current);
            state.refresh_images();
            drive(&mut state, &|s| {
                (1..=3).all(|slot| s.imaging.status(slot) == &crate::imaging::ImagingStatus::Ready)
            });
            super::super::tests::capture_native_viewport(state, &path, &size, &scale);
        } else {
            state.shutdown();
        }
    }
}

#[cfg(test)]
mod fields {
    use crate::AppState;

    #[test]
    fn crop_and_range_are_written_from_their_own_fields() {
        let mut state = AppState::init();
        let mut set = |key: &str, text: &str| {
            state
                .ui
                .export_edits
                .insert(key.into(), rune::TextEdit::new(text));
        };
        set("crop/0/from", "2");
        set("crop/0/to", "30");
        set("crop/2/to", "100");
        set("range/low", "-0.01");
        set("range/high", "0.04");
        let texts = state.export_texts().unwrap();
        assert_eq!(texts["crop"], "[[2,30],null,[null,100]]");
        assert_eq!(texts["range"], "[-0.01,0.04]");

        // Blank keeps the whole scan; half a range or a stray word says what is wrong.
        let mut state = AppState::init();
        assert!(!state.export_texts().unwrap().contains_key("crop"));
        state
            .ui
            .export_edits
            .insert("range/low".into(), rune::TextEdit::new("0"));
        assert!(
            state
                .export_texts()
                .unwrap_err()
                .contains("both the low and the high")
        );
        state
            .ui
            .export_edits
            .insert("crop/1/from".into(), rune::TextEdit::new("ten"));
        assert!(
            state
                .export_texts()
                .unwrap_err()
                .contains("not a whole number")
        );
    }
}
