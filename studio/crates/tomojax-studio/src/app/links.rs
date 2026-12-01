//! Links to things in a project, as an agent writes them in a message and a person clicks
//! them: `tomojax-studio://<project>/<kind>/<id>`, with a view in the query. They use the project's
//! stable ids (a result's key, not its name), so a link keeps pointing at the same thing
//! after a rename, and a link to something since deleted says so.
//!
//! ```text
//! tomojax-studio://<project>/scan/<asset id>
//! tomojax-studio://<project>/result/<result key>?plane=axial&slice=1081&window=0.1,0.9
//! tomojax-studio://<project>/compare/<key>,<key>?plane=axial&slice=1081
//! tomojax-studio://<project>/recipe/<recipe id>?step=<step id>&way=<way id>
//! tomojax-studio://<project>/run/<run id>
//! ```
use super::*;

const SCHEME: &str = "tomojax-studio://";

/// What a link points at, and the view to open it at.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Target {
    Scan(String),
    Result {
        key: String,
        view: View,
    },
    Compare {
        keys: Vec<String>,
        view: View,
    },
    Recipe {
        id: String,
        step: Option<String>,
        way: Option<String>,
    },
    Run(String),
}

/// Where in an image a link opens: a plane, a slice of it, and a display window.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct View {
    pub plane: Option<PlaneKind>,
    pub slice: Option<usize>,
    pub window: Option<[f32; 2]>,
}

/// A link to `target` in project `project`.
pub(crate) fn link(project: &str, target: &Target) -> String {
    let (path, query) = match target {
        Target::Scan(id) => (format!("scan/{id}"), vec![]),
        Target::Result { key, view } => (format!("result/{key}"), view_query(view)),
        Target::Compare { keys, view } => (format!("compare/{}", keys.join(",")), view_query(view)),
        Target::Recipe { id, step, way } => {
            let mut query = vec![];
            if let Some(step) = step {
                query.push(format!("step={step}"));
            }
            if let Some(way) = way {
                query.push(format!("way={way}"));
            }
            (format!("recipe/{id}"), query)
        }
        Target::Run(id) => (format!("run/{id}"), vec![]),
    };
    let query = if query.is_empty() {
        String::new()
    } else {
        format!("?{}", query.join("&"))
    };
    format!("{SCHEME}{project}/{path}{query}")
}

fn view_query(view: &View) -> Vec<String> {
    let mut query = vec![];
    if let Some(plane) = view.plane {
        query.push(format!("plane={}", plane_name(plane)));
    }
    if let Some(slice) = view.slice {
        query.push(format!("slice={slice}"));
    }
    if let Some([low, high]) = view.window {
        query.push(format!("window={low},{high}"));
    }
    query
}

fn plane_name(plane: PlaneKind) -> &'static str {
    match plane {
        PlaneKind::Axial => "axial",
        PlaneKind::Coronal => "coronal",
        PlaneKind::Sagittal => "sagittal",
        PlaneKind::Projection => "projection",
        PlaneKind::Sinogram => "sinogram",
        PlaneKind::Volume => "volume",
    }
}

/// A link's project and target, or why it is not one Studio opens.
pub(crate) fn parse(text: &str) -> Result<(String, Target), String> {
    let rest = text
        .trim()
        .strip_prefix(SCHEME)
        .ok_or("A Studio link starts with tomojax-studio://")?;
    let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
    let mut parts = path.splitn(3, '/');
    let (Some(project), Some(kind), Some(id)) = (parts.next(), parts.next(), parts.next()) else {
        return Err("A Studio link names a project, a kind and an id".into());
    };
    let pairs: Vec<(&str, &str)> = query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .collect();
    let get = |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    let view = || -> Result<View, String> {
        let plane = get("plane")
            .map(|p| {
                [
                    PlaneKind::Axial,
                    PlaneKind::Coronal,
                    PlaneKind::Sagittal,
                    PlaneKind::Projection,
                    PlaneKind::Sinogram,
                    PlaneKind::Volume,
                ]
                .into_iter()
                .find(|k| plane_name(*k) == p)
                .ok_or(format!("There is no plane \"{p}\""))
            })
            .transpose()?;
        let slice = get("slice")
            .map(|s| {
                s.parse()
                    .map_err(|_| format!("\"{s}\" is not a slice number"))
            })
            .transpose()?;
        let window = get("window")
            .map(|w| {
                let (low, high) = w.split_once(',').ok_or("A window is two numbers")?;
                Ok::<_, String>([
                    low.parse().map_err(|_| "A window is two numbers")?,
                    high.parse().map_err(|_| "A window is two numbers")?,
                ])
            })
            .transpose()?;
        Ok(View {
            plane,
            slice,
            window,
        })
    };
    let target = match kind {
        "scan" => Target::Scan(id.into()),
        "result" => Target::Result {
            key: id.into(),
            view: view()?,
        },
        "compare" => Target::Compare {
            keys: id.split(',').map(str::to_owned).collect(),
            view: view()?,
        },
        "recipe" => Target::Recipe {
            id: id.into(),
            step: get("step").map(str::to_owned),
            way: get("way").map(str::to_owned),
        },
        "run" => Target::Run(id.into()),
        other => return Err(format!("Studio has no \"{other}\" to link to")),
    };
    Ok((project.into(), target))
}

impl AppState {
    /// The open project's link to `target`.
    pub(crate) fn link(&self, target: &Target) -> Option<String> {
        Some(link(&self.project.as_ref()?.document.id, target))
    }

    /// The link to a result, by its record's key.
    pub(crate) fn result_link(&self, asset: &Asset, view: View) -> Option<String> {
        let key = asset.made.as_ref()?.key();
        self.link(&Target::Result { key, view })
    }

    /// The result in the open project whose record has `key`.
    pub(crate) fn result_by_key(&self, key: &str) -> Option<&Asset> {
        self.project
            .as_ref()?
            .document
            .assets
            .iter()
            .find(|a| a.made.as_ref().is_some_and(|m| m.key() == key))
    }

    /// Open a link at the view it names; says what it opened, or why it could not.
    pub(crate) fn open_link(&mut self, text: &str) -> Result<String, String> {
        let (project, target) = parse(text)?;
        let open = self.project.as_ref().ok_or("No project is open")?;
        if open.document.id != project {
            return Err(format!(
                "That link is to another project; this one is {}.",
                open.document.name
            ));
        }
        let doc = &open.document;
        match target {
            Target::Scan(id) => {
                let name = doc
                    .asset(&id)
                    .ok_or("That scan is no longer in the project.")?
                    .name
                    .clone();
                self.show_asset(id, Workspace::Scans);
                Ok(format!("Showing {name}."))
            }
            Target::Result { key, view } => {
                let (id, name) = self
                    .result_by_key(&key)
                    .map(|a| (a.id.clone(), a.name.clone()))
                    .ok_or("That result has been deleted.")?;
                self.show_asset(id, Workspace::Explore);
                self.apply_view(&view);
                Ok(format!("Showing {name}."))
            }
            Target::Compare { keys, view } => {
                let mut ids = vec![];
                for key in &keys {
                    let asset = self
                        .result_by_key(key)
                        .ok_or("One of those results has been deleted.")?;
                    ids.push(asset.id.clone());
                }
                let count = ids.len();
                self.compare_results(ids)?;
                self.apply_view(&view);
                Ok(format!("Comparing {count} results."))
            }
            Target::Recipe { id, step, way } => {
                let recipe = doc
                    .recipes
                    .iter()
                    .find(|r| r.id == id)
                    .ok_or("That recipe has been deleted.")?;
                // A way opens the step it is a way of.
                let open = recipe
                    .steps
                    .iter()
                    .find(|s| {
                        step.as_ref().is_none_or(|id| &s.id == id)
                            && way
                                .as_ref()
                                .is_none_or(|id| s.ways.iter().any(|w| &w.id == id))
                    })
                    .map(|s| s.id.clone());
                if (step.is_some() || way.is_some()) && open.is_none() {
                    return Err(format!("That step is no longer in {}.", recipe.name));
                }
                let name = recipe.name.clone();
                self.set_workspace(Workspace::Recipes);
                self.ui.recipe.shown = Some(id);
                self.ui.recipe.open_step = open;
                Ok(format!("Showing the recipe {name}."))
            }
            Target::Run(id) => {
                let run = doc
                    .runs
                    .iter()
                    .find(|r| r.id == id)
                    .ok_or("That run is no longer in the project.")?;
                let scan = run.scans.first().cloned().ok_or("That run has no scans.")?;
                self.show_asset(scan, Workspace::Scans);
                Ok("Showing the run's scan and its results.".into())
            }
        }
    }

    fn show_asset(&mut self, id: String, workspace: Workspace) {
        self.model.selected_assets = [id.clone()].into();
        self.activate(id);
        self.set_workspace(workspace);
    }

    fn apply_view(&mut self, view: &View) {
        if let Some(plane) = view.plane {
            self.ui.main_view = plane;
            if plane == PlaneKind::Volume {
                self.ui.volume_mode = VolumeMode::ThreeD;
            }
        }
        if let (Some(slice), Some(axis)) = (view.slice, self.ui.main_view.axis()) {
            self.ui.display.indices[axis] = slice;
        }
        if let Some(window) = view.window {
            self.window.restore(Some(window));
        }
        self.refresh_images();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_reads_back_as_what_it_points_at() {
        let targets = [
            Target::Scan("scan-1".into()),
            Target::Result {
                key: "ab12".into(),
                view: View {
                    plane: Some(PlaneKind::Axial),
                    slice: Some(1081),
                    window: Some([0.1, 0.9]),
                },
            },
            Target::Compare {
                keys: vec!["ab12".into(), "cd34".into()],
                view: View::default(),
            },
            Target::Recipe {
                id: "recipe-1".into(),
                step: Some("step-2".into()),
                way: None,
            },
            Target::Run("run-1".into()),
        ];
        for target in targets {
            let text = link("project-9", &target);
            assert_eq!(parse(&text), Ok(("project-9".into(), target)), "{text}");
        }
        assert!(parse("https://example.com").is_err());
        assert!(parse("tomojax-studio://p/potato/1").is_err());
    }
}
