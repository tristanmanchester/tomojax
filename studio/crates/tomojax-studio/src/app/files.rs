//! File selections belong to the current project and connection generation.
mod accept;
pub(super) mod login;
mod project_dialog;
mod setup;
use super::*;
use crate::protocol::Listing;
use rune::{FileDialogOptions, TextEdit, Tx};
use studio_core::{
    connection::{Discovery, Profile, SetupReply, SetupStep, SetupTask},
    engine::FileReads,
    worker_path::WorkerPath,
};

const BROWSER_PAGE: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub enum Purpose {
    Import,
    Folder,
    Series,
    Relink(String, bool),
    Results,
    FirstScan,
    Browse,
    Export {
        format: String,
        name: String,
        asset: String,
    },
}

#[derive(Clone)]
pub(crate) enum Panel {
    Closed,
    Connections,
    Editor,
    Browser(Purpose),
}

pub(crate) struct FilePanel {
    pub panel: Panel,
    pub names: Vec<String>,
    pub creating: bool,
    pub editing_project: bool,
    pub project_name: TextEdit,
    pub results_path: TextEdit,
    pub new_connection: Option<String>,
    pub editor: [TextEdit; 7],
    pub original: Option<Profile>,
    pub gateway: TextEdit,
    /// Where Install matching TomoJAX puts the environment on the first host.
    pub install_into: TextEdit,
    pub advanced: bool,
    /// Remove was pressed once in the editor; the second press forgets the connection.
    pub removing: bool,
    pub setup: Option<ConnectionAttempt>,
    pub review: Option<HostReview>,
    pub login_needed: Option<SetupTarget>,
    pub error: Option<String>,
    pub prompt: Option<studio_core::connection::SshPrompt>,
    pub answer: TextEdit,
    pub path: TextEdit,
    pub listing: Option<Listing>,
    pub selected: Option<(WorkerPath, u64)>,
    /// The files picked to add as scans, in the order picked; each click adds or drops one.
    pub picked: Vec<WorkerPath>,
    /// The members of the selected HDF5 file that could not be opened, each with why.
    pub unreadable: Option<(WorkerPath, std::collections::BTreeMap<String, String>)>,
    /// How the last copy between the computers went, with the file it made on this computer.
    pub transfer: Option<Result<(String, Option<PathBuf>), String>>,
    pub loading: bool,
    pub first_scan: Option<(WorkerPath, bool)>,
    /// A browse asked for before the project's results folder was usable: it opens once it is.
    pub after_results: Option<Purpose>,
    revision: u64,
    /// The path field's text when the listing on its way was asked for.
    asked: String,
}

/// Where a copy between the computers landed.
pub(crate) enum Copied {
    /// A folder on the data computer.
    There(WorkerPath),
    /// A file on this computer.
    Here(PathBuf),
}

pub(crate) struct SetupTarget {
    pub name: String,
    profile: Profile,
    using_saved: bool,
}

pub(crate) struct ConnectionAttempt {
    pub task: SetupTask,
    pub progress: String,
    pub target: SetupTarget,
    /// When the step began, so a long wait shows it is still going.
    pub started: std::time::Instant,
    /// The whole seconds last drawn, so the screen redraws once a second.
    pub shown_seconds: u64,
}

pub(crate) struct HostReview {
    pub report: Discovery,
    name: String,
    pub profile: Profile,
}

impl Default for FilePanel {
    fn default() -> Self {
        Self {
            panel: Panel::Closed,
            names: vec![],
            creating: false,
            editing_project: false,
            project_name: Default::default(),
            results_path: Default::default(),
            new_connection: None,
            editor: Default::default(),
            original: None,
            gateway: Default::default(),
            install_into: Default::default(),
            advanced: false,
            removing: false,
            setup: None,
            review: None,
            login_needed: None,
            error: None,
            prompt: None,
            answer: TextEdit::new("").secure(),
            path: Default::default(),
            listing: None,
            selected: None,
            picked: Vec::new(),
            unreadable: None,
            transfer: None,
            loading: false,
            first_scan: None,
            after_results: None,
            revision: 0,
            asked: String::new(),
        }
    }
}
impl FilePanel {
    pub fn close_browser(&mut self) {
        self.error = None;
        self.prompt = None;
        self.answer = TextEdit::new("").secure();
        self.setup = None;
        self.login_needed = None;
        self.review = None;
        self.new_connection = None;
        self.creating = false;
        self.editing_project = false;
        self.panel = Panel::Closed;
        self.transfer = None;
        self.listing = None;
        self.selected = None;
        self.picked.clear();
        self.loading = false;
        self.revision += 1;
    }
}

pub(super) enum FileReply {
    Listed(u64, bool, Result<Listing, String>),
    Peeked(
        WorkerPath,
        Result<std::collections::BTreeMap<String, String>, String>,
    ),
    Claimed(WorkerPath, Result<WorkerPath, String>),
    /// What was copied, the folder it went to on the data computer, or the file on this one.
    Transferred(Result<(String, Copied), String>),
    Series(String, bool, Result<super::series::Discovery, String>),
    Imported(Result<Vec<(PathBuf, bool)>, String>),
}

#[derive(Clone, Debug)]
pub enum SetupAction {
    Connect,
    Login,
    CheckPython,
    Install,
    AcceptSetup,
    AdjustSetup,
}

#[derive(Clone, Debug)]
pub enum Action {
    Connections(bool),
    NewConnection,
    CreateProject,
    /// Pick the new project's results folder on this computer with the system's folder dialog.
    ChooseProjectFolder,
    Setup(SetupAction),
    Choose(Option<String>),
    Edit(Option<String>),
    Save,
    /// Open this computer's file manager at a file Studio copied here.
    ShowLocal(PathBuf),
    /// Forget the connection being edited: the first press asks, `true` confirms.
    Remove(bool),
    Close,
    Login,
    AnswerSsh,
    Retry,
    /// Check the project connection's Python again and offer to install or choose TomoJAX.
    SetUpTomojax,
    Browse(Purpose),
    List(Option<WorkerPath>),
    Output(WorkerPath),
    EnterPath,
    More,
    Select(WorkerPath, u64),
    Accept,
    Download,
    Upload,
}

/// The names of the saved connections, as the connection lists show them.
pub(super) fn saved_connections() -> Result<Vec<String>, String> {
    Profile::catalog()
        .map(|catalog| catalog.into_keys().collect())
        .map_err(|e| e.to_string())
}

impl AppState {
    fn machine(&self) -> &str {
        self.remote_project().unwrap_or("local")
    }
    fn browsing_files(&mut self) -> Result<FileReads, String> {
        // Until its results folder passes its check, a project browses through the
        // connection itself: to choose the folder, or another one when the check failed.
        if self.data_offline() {
            return self
                .engine
                .owner()
                .and_then(|o| o.engine())
                .map(Engine::files)
                .ok_or("Not connected".into());
        }
        self.file_reads().ok_or("Not connected".into())
    }

    /// Opens the file browser for `purpose` on the project's data.
    pub(super) fn browse(&mut self, purpose: Purpose) -> Result<(), String> {
        if purpose == Purpose::Results {
            return self.choose_results();
        }
        self.files.panel = Panel::Browser(purpose);
        let path = self
            .preferences
            .recent_folders
            .get(self.machine())
            .and_then(|v| v.first())
            .cloned();
        self.list_folder(path, None)
    }

    /// A browse of a connection project's data waits for its results folder: it is chosen
    /// first, or its check finishes, or the connection comes up, and then the browse opens.
    fn browse_after_results(&mut self, purpose: Purpose, tx: &mut Tx) -> Result<(), String> {
        self.files.after_results = Some(purpose);
        match self.results_folder_needed() {
            Some(session::ResultsFolder::Choose | session::ResultsFolder::Unusable) => {
                self.choose_results()
            }
            Some(session::ResultsFolder::Checking) => Ok(()),
            None => self.file_action(Action::Connections(false), tx),
        }
    }

    pub(super) fn choose_results(&mut self) -> Result<(), String> {
        let files = self.browsing_files()?;
        let scan = self.files.first_scan.clone();
        let managed = self.ui.import_copy;
        let last = self
            .preferences
            .results_folders
            .get(self.machine())
            .cloned();
        let profile = Profile::load(self.machine())
            .ok()
            .and_then(|p| p.results)
            .map(|s| WorkerPath::from(s.as_str()));
        self.files.panel = Panel::Browser(Purpose::Results);
        let project = self
            .project
            .as_ref()
            .ok_or("Open a project")?
            .document
            .name
            .clone();
        self.begin_listing(false, move || {
            let directory = scan.as_ref().and_then(|(path, folder)| {
                if *folder {
                    Some(path.clone())
                } else {
                    path.parent()
                }
            });
            let source = managed_source(scan.as_ref(), managed);
            for path in [directory, last, profile].into_iter().flatten() {
                if let Ok(list) = files.list(Some(&path), None, BROWSER_PAGE)
                    && list.directory
                    && list.writable
                    && outside_source(&list.path, &project, source.as_ref())
                {
                    return Ok(list);
                }
            }
            files.list(None, None, BROWSER_PAGE)
        });
        Ok(())
    }

    fn begin_listing(
        &mut self,
        append: bool,
        read: impl FnOnce() -> Result<Listing, String> + Send + 'static,
    ) {
        self.files.error = None;
        self.files.revision += 1;
        let revision = self.files.revision;
        self.files.asked.clone_from(&self.files.path.text);
        self.files.loading = true;
        self.files.selected = None;
        if !append {
            self.files.picked.clear();
            self.files.listing = None;
        }
        self.spawn_local(None, move |_| {
            LocalEvent::FilePanel(FileReply::Listed(revision, append, read()))
        });
    }
    /// Select a file; one being added as a scan is peeked at, so the members it cannot open
    /// yet (a detector file still being written, say) are named before it is added.
    fn select_file(&mut self, path: WorkerPath, size: u64) {
        self.files.selected = Some((path.clone(), size));
        self.files.unreadable = None;
        // Adding scans takes several: a click picks a file, a second click drops it.
        if matches!(self.files.panel, Panel::Browser(Purpose::Import)) {
            if let Some(at) = self.files.picked.iter().position(|p| *p == path) {
                self.files.picked.remove(at);
                self.files.selected = None;
                return;
            }
            self.files.picked.push(path.clone());
        }
        let adding = matches!(
            self.files.panel,
            Panel::Browser(Purpose::FirstScan | Purpose::Import)
        );
        let hdf5 = self.files.listing.as_ref().is_some_and(|list| {
            list.entries
                .iter()
                .any(|e| e.hdf5 && (!list.directory || list.path.join(&e.name) == path))
        });
        if !adding || !hdf5 {
            return;
        }
        let Ok(files) = self.browsing_files() else {
            return;
        };
        self.spawn_local(None, move |_| {
            let result = files.unreadable(&path);
            LocalEvent::FilePanel(FileReply::Peeked(path, result))
        });
    }

    fn list_folder(
        &mut self,
        path: Option<WorkerPath>,
        cursor: Option<String>,
    ) -> Result<(), String> {
        let files = self.browsing_files()?;
        self.begin_listing(cursor.is_some(), move || {
            files.list(path.as_ref(), cursor.as_deref(), BROWSER_PAGE)
        });
        Ok(())
    }
    pub(super) fn file_reply(&mut self, reply: FileReply) {
        let result = match reply {
            FileReply::Listed(rev, append, result) if rev == self.files.revision => {
                self.files.loading = false;
                let mut list = match result {
                    Ok(list) => list,
                    Err(error) => {
                        self.files.error = Some(format!("Could not open this path. {error}"));
                        return;
                    }
                };
                self.files.error = None;

                // A path typed while the listing loaded stays as typed.
                if self.files.path.text == self.files.asked {
                    self.files.path = TextEdit::new(list.path.to_string());
                }
                if append && let Some(old) = &mut self.files.listing {
                    old.entries.append(&mut list.entries);
                    old.after = list.after;
                } else {
                    let file = (!list.directory)
                        .then(|| list.entries.first().map(|f| (list.path.clone(), f.size)))
                        .flatten();
                    self.files.listing = Some(list);
                    if let Some((path, size)) = file {
                        self.select_file(path, size);
                    }
                }
                Ok(())
            }
            FileReply::Listed(..) => return,
            FileReply::Peeked(path, result) => {
                // A file that cannot be peeked at all says why when it is added.
                if let Ok(unreadable) = result
                    && self
                        .files
                        .selected
                        .as_ref()
                        .is_some_and(|(p, _)| *p == path)
                {
                    self.files.unreadable = Some((path, unreadable));
                }
                return;
            }
            FileReply::Claimed(parent, result) => {
                self.files.loading = false;
                if let Err(error) = result {
                    self.results_problem = Some(error.clone());
                    self.report(conditions::Condition::ResultsFolder, error);
                    return;
                }
                result.and_then(|path| {
                    let project = self.project.as_mut().ok_or("No project")?;
                    project.document.results = Some(path);
                    project.document.requested_results = None;
                    project.changed()?;
                    project.flush()?;
                    self.preferences
                        .results_folders
                        .insert(self.machine().to_owned(), parent);
                    self.files.close_browser();
                    self.verified(Ok(()));
                    if let Some((scan, folder)) = self.files.first_scan.take() {
                        self.import_selected(vec![(scan.lexical().into(), folder)]);
                    }
                    self.preferences.save()
                })
            }
            FileReply::Transferred(Err(error)) => {
                if matches!(self.files.panel, Panel::Browser(_)) {
                    self.files.transfer = Some(Err(error));
                } else {
                    self.model.error = Some(error);
                }
                return;
            }
            FileReply::Transferred(result) => result.and_then(|(message, copied)| {
                self.model.status = message.clone();
                let (uploaded_to, local) = match copied {
                    Copied::There(folder) => (Some(folder), None),
                    Copied::Here(file) => (None, Some(file)),
                };
                self.files.transfer = Some(Ok((message, local)));
                if let Some(folder) = uploaded_to
                    && self
                        .files
                        .listing
                        .as_ref()
                        .is_some_and(|list| list.path == folder)
                {
                    self.list_folder(Some(folder), None)?;
                }
                Ok(())
            }),
            FileReply::Series(id, watch, result) => {
                result.and_then(|rows| self.apply_discovery(&id, watch, rows))
            }
            FileReply::Imported(result) => result.map(|paths| self.import_selected(paths)),
        };
        if let Err(error) = result {
            self.model.error = Some(error);
        }
    }

    /// Validation and listing errors belong to the dialog where the path or settings
    /// can be corrected. A failure returned after the dialog closed is still visible.
    pub(super) fn file_problem(&mut self, error: String) {
        if matches!(self.files.panel, Panel::Closed) {
            self.model.error = Some(error);
        } else {
            self.files.error = Some(error);
        }
    }

    pub(super) fn dispatch_file_action(&mut self, action: Action, tx: &mut Tx) {
        if let Err(error) = self.file_action(action, tx) {
            self.file_problem(error);
        }
    }

    pub(super) fn file_action(&mut self, action: Action, tx: &mut Tx) -> Result<(), String> {
        match action {
            Action::Connections(creating) => {
                self.files.setup = None;
                self.files.login_needed = None;
                self.files.review = None;
                self.files.error = None;
                self.files.names = saved_connections()?;
                self.files.panel = Panel::Connections;
                self.files.creating = creating;
                if !creating {
                    self.files.editing_project = false;
                }
            }
            Action::CreateProject if self.files.editing_project => self.save_project_settings()?,
            Action::ChooseProjectFolder => Self::choose_project_folder(tx),
            Action::CreateProject => {
                self.create_from_dialog()?;
                // A new project's first step is adding a scan; focus waits on that button.
                tx.focus_when_shown("start-import-files", true);
            }
            Action::Choose(connection) => {
                if let Some(name) = &connection
                    && self.files.creating
                    && matches!(self.files.panel, Panel::Editor)
                {
                    self.edit_connection(Some(name.clone()))?;
                    if self
                        .files
                        .original
                        .as_ref()
                        .is_some_and(|p| !p.hops().is_empty())
                    {
                        let (name, profile) = self.connection_draft()?;
                        return self.start_setup(name, profile, SetupStep::Login, true);
                    }
                }
                self.choose_connection(connection)?;
            }
            Action::NewConnection => {
                self.file_action(Action::Connections(self.project.is_none()), tx)?;
                self.file_action(Action::Edit(None), tx)?;
            }
            Action::Setup(action) => self.setup_action(action, tx)?,
            Action::Edit(name) => {
                self.edit_connection(name)?;
                tx.focus_when_shown("host", true);
            }
            Action::Save => self.save_connection(tx)?,
            Action::ShowLocal(file) => tx.reveal_path(&file).map_err(|e| e.to_string())?,
            Action::Remove(false) => self.files.removing = !self.files.removing,
            Action::Remove(true) => self.remove_connection(tx)?,
            Action::Retry => {
                if let Some(owner) = self.engine.owner_mut() {
                    owner.retry_now();
                }
            }
            Action::SetUpTomojax => {
                let name = self
                    .remote_project()
                    .ok_or("This project runs on this computer")?
                    .to_owned();
                self.file_action(Action::Connections(false), tx)?;
                self.edit_connection(Some(name))?;
                let (name, profile) = self.connection_draft()?;
                self.start_setup(name, profile, SetupStep::Discover, false)?;
            }
            Action::AnswerSsh => self.answer_ssh(tx)?,
            Action::Login => {
                self.file_action(Action::Connections(false), tx)?;
                let bin = studio_core::engine::WorkerCommand::binary()?;
                self.engine
                    .owner_mut()
                    .ok_or("Select a connection")?
                    .login(&bin)?;
            }
            Action::Close => self.close_file_panel(tx),
            Action::Browse(purpose) => {
                if self.data_offline() && !matches!(purpose, Purpose::Results | Purpose::FirstScan)
                {
                    return self.browse_after_results(purpose, tx);
                }
                self.browse(purpose)?;
            }
            Action::Output(path) => {
                self.files.panel = Panel::Browser(Purpose::Browse);
                self.list_folder(Some(path), None)?;
                self.ui.activity.close();
            }
            Action::List(path) => self.list_folder(path, None)?,
            Action::EnterPath => {
                self.list_folder(Some(self.files.path.text.as_str().into()), None)?
            }
            Action::More => {
                let list = self.files.listing.as_ref().ok_or("Choose a folder")?;
                self.list_folder(Some(list.path.clone()), list.after.clone())?;
            }
            Action::Select(path, size) => self.select_file(path, size),
            Action::Accept => self.accept_file()?,
            Action::Download | Action::Upload => self.transfer_dialog(action, tx)?,
        }
        Ok(())
    }

    /// Save the connection form. The project's own connection runs with what was saved:
    /// a new interpreter, launcher or job options reconnect it, so the session and its
    /// jobs use them.
    fn save_connection(&mut self, tx: &mut Tx) -> Result<(), String> {
        let (name, profile) = self.connection_draft()?;
        let before = Profile::load(&name).ok();
        Profile::save(&name, self.files.original.as_ref(), &profile).map_err(|e| e.to_string())?;
        if self.remote_project() == Some(name.as_str())
            && before.is_none_or(|before| !before.same_session(&profile))
        {
            self.select_project_source();
        }
        self.file_action(Action::Connections(self.files.creating), tx)
    }

    fn remove_connection(&mut self, tx: &mut Tx) -> Result<(), String> {
        let name = self.files.editor[0].text.trim().to_owned();
        let prior = self
            .files
            .original
            .as_ref()
            .ok_or("Only a saved connection can be removed")?;
        if self.remote_project() == Some(name.as_str()) {
            return Err(format!("This project's scans are on {name}, so it stays."));
        }
        Profile::remove(&name, prior).map_err(|e| e.to_string())?;
        self.file_action(Action::Connections(self.files.creating), tx)
    }

    fn choose_connection(&mut self, connection: Option<String>) -> Result<(), String> {
        if self.files.creating {
            if self.files.new_connection != connection {
                self.files.new_connection = connection;
                // A connection's saved folder fills the field; on this computer the field stays
                // blank and its placeholder follows the project name.
                self.files.results_path = if self.files.new_connection.is_some() {
                    TextEdit::new(self.default_results_folder())
                } else {
                    TextEdit::default()
                };
            }
            self.files.panel = Panel::Connections;
        } else if self.data_offline()
            && let Some(project) = &mut self.project
            && project.document.connection.is_some()
        {
            project.document.connection =
                Some(connection.ok_or("Choose a connection to the project's results")?);
            project.changed()?;
            self.connection_epoch += 1;
            self.files.close_browser();
            self.select_project_source();
        }
        Ok(())
    }

    pub(super) fn claim_results(
        &mut self,
        files: FileReads,
        path: WorkerPath,
        name: String,
        id: String,
        exact: bool,
    ) {
        let cmd = json!({"type":"project_results","action":"claim","parent":path,"name":name,"project":id,"exact":exact});
        self.files.loading = true;
        self.spawn_local(None, move |_| {
            LocalEvent::FilePanel(FileReply::Claimed(
                path,
                files.request(cmd).and_then(|reply| match reply {
                    ResultValue::ProjectResults { path } => Ok(path),
                    _ => Err("Expected a results folder".into()),
                }),
            ))
        });
    }

    fn export_to_folder(
        &mut self,
        asset: &str,
        format: &str,
        name: &str,
        path: &WorkerPath,
        folder: bool,
    ) -> Result<(), String> {
        if !folder {
            return Err("Choose a destination folder".into());
        }
        let dest = path.join(name).lexical().to_owned();
        if self.model.active_asset.as_deref() != Some(asset) {
            return Err("Select the result to export".into());
        }
        if self.interchange_format().is_some() {
            self.ui.export_path = Some(dest);
        } else {
            let input = self
                .project
                .as_ref()
                .ok_or("Open a project")?
                .capture(asset)?;
            self.queue_export(input, dest, format)?;
        }
        Ok(())
    }

    fn transfer_dialog(&mut self, action: Action, tx: &mut Tx) -> Result<(), String> {
        let files = self.file_reads().ok_or("Not connected")?;
        let epoch = self.connection_epoch;
        if matches!(action, Action::Download) {
            let (source, size) = self.files.selected.clone().ok_or("Choose a file")?;
            studio_core::transfer::check_size(size).map_err(|e| e.to_string())?;
            tx.save_file(
                FileDialogOptions {
                    title: "Copy to this computer".into(),
                    file_name: Some(source.name().into()),
                    ..Default::default()
                },
                move |s: &mut AppState, result, _| {
                    if epoch != s.connection_epoch {
                        return;
                    }
                    match result {
                        Ok(Some(dest)) => s.spawn_local(None, move |_| {
                            LocalEvent::FilePanel(FileReply::Transferred(
                                files.download(&source, size, &dest).map(|()| {
                                    (
                                        format!(
                                            "Copied {} to this computer: {}",
                                            source.name(),
                                            dest.display()
                                        ),
                                        Copied::Here(dest.clone()),
                                    )
                                }),
                            ))
                        }),
                        Err(e) => s.file_reply(FileReply::Transferred(Err(e.to_string()))),
                        Ok(None) => {}
                    }
                },
            );
        } else {
            let folder = self
                .files
                .listing
                .as_ref()
                .filter(|list| list.directory && list.writable)
                .ok_or("Choose a writable folder")?
                .path
                .clone();
            tx.open_file(
                FileDialogOptions {
                    title: "Copy from this computer".into(),
                    ..Default::default()
                },
                move |s: &mut AppState, result, _| {
                    if epoch != s.connection_epoch {
                        return;
                    }
                    match result {
                        Ok(Some(source)) => s.spawn_local(None, move |_| {
                            let result = source
                                .file_name()
                                .and_then(|s| s.to_str())
                                .ok_or("Choose a file with a UTF-8 name".into())
                                .and_then(|name| {
                                    let dest = folder.join(name);
                                    files.upload(&source, &dest).map(|()| {
                                        (
                                            format!("Copied {name} from this computer to {folder}"),
                                            Copied::There(folder.clone()),
                                        )
                                    })
                                });
                            LocalEvent::FilePanel(FileReply::Transferred(result))
                        }),
                        Err(e) => s.file_reply(FileReply::Transferred(Err(e.to_string()))),
                        Ok(None) => {}
                    }
                },
            );
        }
        Ok(())
    }
}

fn acquisitions(files: &FileReads, folder: &WorkerPath) -> Result<Vec<(PathBuf, bool)>, String> {
    let mut answer = vec![];
    let mut after = None;
    loop {
        let page = files.list(Some(folder), after.as_deref(), 4096)?;
        for entry in page.entries {
            if entry.kind == "file" && (entry.hdf5 || project::is_hdf5(Path::new(&entry.name))) {
                answer.push((PathBuf::from(folder.join(&entry.name).lexical()), false));
            }
        }
        after = page.after;
        if after.is_none() {
            break;
        }
    }
    if answer.is_empty() {
        answer.push((PathBuf::from(folder.lexical()), true));
    }
    Ok(answer)
}

fn managed_source(scan: Option<&(WorkerPath, bool)>, managed: bool) -> Option<WorkerPath> {
    let (path, folder) = scan.filter(|_| managed)?;
    if *folder {
        Some(path.clone())
    } else if project::holds_whole_acquisition(path.lexical()) {
        None
    } else {
        path.parent()
    }
}
fn outside_source(parent: &WorkerPath, name: &str, source: Option<&WorkerPath>) -> bool {
    source.is_none_or(|source| !parent.join(name).lexical().starts_with(source.lexical()))
}

#[cfg(test)]
mod tests;
