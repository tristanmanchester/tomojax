//! The agent panel: one conversation per project with the person's own Claude Code or Codex,
//! beside whatever page is open. Studio starts the installed program, gives it only the
//! window's tools on a token of its own, and keeps the conversation in the project's `agent`
//! folder so it resumes when the project opens again. Actions the agent takes in the window
//! wait for the person to approve them here; looking runs freely.
use super::*;
use crate::agent::{Decision, Holder};
use crate::app::links::{self, Target, View};
use std::collections::HashSet;
use studio_core::agents::panel::{self, Client, Conversation, Event, Item, Launch};
use studio_core::agents::{self, Agent, Readiness, ReadinessChecks};

/// Something the person's message refers to: a link and how the panel names it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Reference {
    pub link: String,
    pub kind: &'static str,
    pub name: String,
}

/// An action the agent asked to take, waiting for the person.
pub(crate) struct Approval {
    pub id: u64,
    pub what: String,
    decided: Option<Decision>,
}

#[derive(Default)]
pub(crate) struct AgentPanel {
    pub open: bool,
    /// The project's `agent` folder, where the conversation is kept.
    dir: Option<PathBuf>,
    pub conversation: Conversation,
    /// The agent a new conversation starts with.
    pub agent: Option<Agent>,
    pub readiness: ReadinessChecks,
    client: Option<Box<dyn Client>>,
    /// A turn is under way: the agent has the message and has not finished.
    pub working: bool,
    pub draft: rune::TextEdit,
    pub refers: Vec<Reference>,
    /// Tool rows opened to show their result.
    pub expanded: HashSet<String>,
    /// Decoded tool pictures, by file name.
    pub pictures: HashMap<String, rune::Pixels>,
    pub approvals: Vec<Approval>,
    /// The person allowed every action for the rest of this conversation.
    allow_actions: bool,
    /// Why the agent could not start, until the next try.
    pub problem: Option<String>,
}

impl AgentPanel {
    /// The person's decision on approval `id`, taken once. An approval that is gone (the
    /// conversation stopped or the project closed) counts as declined.
    pub(crate) fn decision(&mut self, id: u64) -> Option<Decision> {
        let Some(at) = self.approvals.iter().position(|a| a.id == id) else {
            return Some(Decision::Decline);
        };
        let decided = self.approvals[at].decided?;
        self.approvals.remove(at);
        Some(decided)
    }

    pub(crate) fn forget(&mut self, id: u64) {
        self.approvals.retain(|a| a.id != id);
    }

    pub(crate) fn ask(&mut self, id: u64, what: String) {
        self.approvals.push(Approval {
            id,
            what,
            decided: None,
        });
    }

    pub(crate) fn allows_actions(&self) -> bool {
        self.allow_actions
    }

    /// Approve or decline one waiting action; `all` approves every action from now on.
    pub(crate) fn decide(&mut self, id: u64, decision: Decision, all: bool) {
        if all {
            self.allow_actions = true;
            for approval in &mut self.approvals {
                approval.decided.get_or_insert(Decision::Approve);
            }
        }
        if let Some(approval) = self.approvals.iter_mut().find(|a| a.id == id) {
            approval.decided = Some(decision);
        }
    }

    /// Every waiting action, declined.
    fn decline_all(&mut self) {
        for approval in &mut self.approvals {
            approval.decided.get_or_insert(Decision::Decline);
        }
    }

    /// The approvals still waiting for the person.
    pub(crate) fn waiting(&self) -> impl Iterator<Item = &Approval> {
        self.approvals.iter().filter(|a| a.decided.is_none())
    }

    /// The agent this conversation is with: the one it started with, or the chosen one.
    pub(crate) fn talking_to(&self) -> Option<Agent> {
        match self.conversation.agent.as_deref() {
            Some("Claude") => Some(Agent::Claude),
            Some("Codex") => Some(Agent::Codex),
            _ => self.agent,
        }
    }

    fn save(&mut self) {
        if let Some(dir) = &self.dir
            && let Err(error) = self.conversation.save(dir)
        {
            self.problem = Some(format!("Studio could not keep the conversation: {error}"));
        }
    }

    /// Decode the pictures of tool row `id`, so the panel can show them.
    fn load_pictures(&mut self, id: &str) {
        let Some(dir) = &self.dir else { return };
        let files = self.conversation.items.iter().find_map(|item| match item {
            Item::Tool { id: t, images, .. } if t == id => Some(images.clone()),
            _ => None,
        });
        for file in files.unwrap_or_default() {
            if self.pictures.contains_key(&file) {
                continue;
            }
            let Ok(bytes) = std::fs::read(dir.join("pictures").join(&file)) else {
                continue;
            };
            if let Ok(image) = image::load_from_memory(&bytes) {
                let rgba = image.to_rgba8();
                let pixels = rune::Pixels::new();
                pixels.set(rgba.width(), rgba.height(), rgba.into_raw());
                self.pictures.insert(file, pixels);
            }
        }
    }
}

/// What the person does in the panel.
#[derive(Clone, Debug)]
pub(crate) enum PanelAction {
    Toggle,
    /// Open the panel to ask about what the page shows.
    AskAboutThis,
    Choose(Agent),
    Send,
    Stop,
    StartOver,
    Refer(Reference),
    Unrefer(usize),
    Expand(String),
    Decide {
        id: u64,
        decision: Decision,
        all: bool,
    },
    OpenLink(String),
}

impl AppState {
    pub(crate) fn panel(&mut self, action: PanelAction, tx: &mut rune::Tx) {
        let panel = &mut self.agent_panel;
        match action {
            PanelAction::Toggle if panel.open => panel.open = false,
            PanelAction::Toggle => self.show_agent_panel(tx),
            PanelAction::AskAboutThis => {
                if let Some(here) = self.on_screen()
                    && !self.agent_panel.refers.contains(&here)
                {
                    self.agent_panel.refers.push(here);
                }
                self.show_agent_panel(tx);
            }
            PanelAction::Choose(agent) => panel.agent = Some(agent),
            PanelAction::Send => self.send_to_agent(),
            PanelAction::Stop => {
                if let Some(client) = &mut panel.client
                    && let Err(error) = client.interrupt()
                {
                    panel.problem = Some(error);
                }
                panel.decline_all();
            }
            PanelAction::StartOver => {
                let fresh = Conversation::default();
                if let Some(dir) = &panel.dir
                    && let Err(error) = fresh.save(dir)
                {
                    panel.problem = Some(format!(
                        "Studio could not start a new conversation: {error}"
                    ));
                    return;
                }
                panel.decline_all();
                panel.client = None;
                panel.working = false;
                panel.allow_actions = false;
                panel.expanded.clear();
                panel.pictures.clear();
                panel.problem = None;
                panel.conversation = fresh;
                if let Some(dir) = &panel.dir
                    && let Err(error) = std::fs::remove_dir_all(dir.join("pictures"))
                    && error.kind() != std::io::ErrorKind::NotFound
                {
                    panel.problem = Some(format!(
                        "Studio couldn't delete the earlier conversation's pictures ({error}). \
                         They stay in {}; delete them there if you want the space back.",
                        dir.join("pictures").display()
                    ));
                }
            }
            PanelAction::Refer(reference) => {
                // The "@word" being typed gives way to what it picked.
                let text = &panel.draft.text;
                let start = text.rfind('@').unwrap_or(text.len());
                panel.draft = rune::TextEdit::new(text[..start].trim_end());
                if !panel.refers.contains(&reference) {
                    panel.refers.push(reference);
                }
                tx.focus(COMPOSER, false);
            }
            PanelAction::Unrefer(at) => {
                if at < panel.refers.len() {
                    panel.refers.remove(at);
                }
            }
            PanelAction::Expand(id) => {
                if !panel.expanded.remove(&id) {
                    panel.load_pictures(&id);
                    panel.expanded.insert(id);
                }
            }
            PanelAction::Decide { id, decision, all } => panel.decide(id, decision, all),
            PanelAction::OpenLink(link) => {
                if let Err(error) = self.open_link(&link) {
                    self.agent_panel.problem = Some(error);
                }
            }
        }
    }

    fn show_agent_panel(&mut self, tx: &mut rune::Tx) {
        self.agent_panel.open = true;
        if !self.agent_panel.readiness.started() {
            let wake = self.wake.clone();
            self.agent_panel.readiness.start(move || wake());
        }
        tx.focus_when_shown(COMPOSER, false);
    }

    /// The panel's conversation for the project just opened, or none once it closes.
    pub(crate) fn switch_agent_panel(&mut self) {
        let open = self.agent_panel.open;
        let readiness = std::mem::take(&mut self.agent_panel.readiness);
        self.agent_panel.decline_all();
        let approvals = std::mem::take(&mut self.agent_panel.approvals);
        let dir = self.project.as_ref().map(|p| p.root.join("agent"));
        let (conversation, problem) = match dir.as_deref().map(Conversation::load) {
            None => (Conversation::default(), None),
            Some(Ok(conversation)) => (conversation, None),
            Some(Err(problem)) => (Conversation::default(), Some(problem)),
        };
        self.agent_panel = AgentPanel {
            open: open && dir.is_some(),
            conversation,
            problem,
            dir,
            readiness,
            // Decided, so the window answers the agent that asked before it stops.
            approvals,
            ..Default::default()
        };
        self.agent_panel.agent = self.agent_panel.talking_to();
    }

    fn send_to_agent(&mut self) {
        let words = self.agent_panel.draft.text.trim().to_owned();
        let panel = &self.agent_panel;
        if (words.is_empty() && panel.refers.is_empty()) || panel.working {
            return;
        }
        let mut message = words;
        for reference in &panel.refers {
            if !message.is_empty() {
                message.push('\n');
            }
            message.push_str(&format!("About {}: {}", reference.kind, reference.link));
        }
        if let Err(error) = self.start_agent() {
            self.agent_panel.problem = Some(error);
            return;
        }
        let panel = &mut self.agent_panel;
        let sent = panel
            .client
            .as_mut()
            .map(|client| client.send(&message))
            .unwrap_or(Err("The agent is not running.".into()));
        match sent {
            Ok(()) => {
                panel
                    .conversation
                    .items
                    .push(Item::Person { text: message });
                panel.draft = rune::TextEdit::default();
                panel.refers.clear();
                panel.working = true;
                panel.problem = None;
                panel.save();
            }
            Err(error) => {
                panel.client = None;
                panel.problem = Some(error);
            }
        }
    }

    /// Start the agent for this conversation, continuing it when it was started before.
    fn start_agent(&mut self) -> Result<(), String> {
        if self.agent_panel.client.is_some() {
            return Ok(());
        }
        let agent = self
            .agent_panel
            .talking_to()
            .ok_or("Choose Claude or Codex first.")?;
        let project = self.project.as_ref().ok_or("No project is open.")?;
        let access = self
            .asking
            .access
            .as_ref()
            .ok_or("Studio could not listen for agents, so the panel cannot start one.")?;
        let program = agents::find(agent.program()).ok_or(match agents::readiness(agent) {
            Readiness::NotReady(why) => why,
            Readiness::Ready => "The agent is not installed.",
        })?;
        let resume = self
            .agent_panel
            .conversation
            .session
            .clone()
            .filter(|_| self.agent_panel.conversation.agent.as_deref() == Some(agent.name()));
        let launch = Launch {
            program,
            cwd: project.root.clone(),
            instructions: instructions(&project.document.name),
            url: access.url.clone(),
            token: access.issue(Holder::Panel).map_err(|e| e.to_string())?,
            resume,
            scratch: crate::agent::panel_dir(),
            path: agents::login_path().to_owned(),
            wake: self.wake.clone(),
        };
        let client = panel::start(agent, &launch)?;
        let panel = &mut self.agent_panel;
        panel.client = Some(client);
        panel.conversation.agent = Some(agent.name().to_owned());
        Ok(())
    }

    /// Take in what the agent and the readiness checks have said; true when the panel changes.
    pub(crate) fn poll_agent_panel(&mut self) -> bool {
        let panel = &mut self.agent_panel;
        let mut changed = false;
        for (agent, readiness) in panel.readiness.poll() {
            if panel.agent.is_none() && readiness == Readiness::Ready {
                panel.agent = Some(agent);
            }
            changed = true;
        }
        let events = panel
            .client
            .as_mut()
            .map(|c| c.events())
            .unwrap_or_default();
        if events.is_empty() {
            return changed;
        }
        let Some(dir) = panel.dir.clone() else {
            return true;
        };
        for event in events {
            match &event {
                Event::TurnEnd { .. } => {
                    panel.working = false;
                    panel.decline_all();
                }
                Event::Failed(_) => {
                    panel.working = false;
                    panel.client = None;
                    panel.decline_all();
                }
                _ => {}
            }
            panel.conversation.take(event, &dir);
        }
        panel.save();
        true
    }

    /// What the page shows, as something to ask about.
    pub(crate) fn on_screen(&self) -> Option<Reference> {
        let doc = &self.project.as_ref()?.document;
        match self.ui.workspace {
            Workspace::Compare if !self.model.compared.is_empty() => {
                let keys: Vec<String> = self
                    .model
                    .compared
                    .iter()
                    .filter_map(|id| doc.asset(id)?.made.as_ref().map(|m| m.key()))
                    .collect();
                let view = View {
                    plane: Some(self.ui.compare_plane),
                    slice: self
                        .ui
                        .compare_plane
                        .axis()
                        .map(|axis| self.ui.display.indices[axis]),
                    window: None,
                };
                self.reference(&Target::Compare { keys, view })
            }
            Workspace::Recipes => {
                let id = self.ui.recipe.shown.clone()?;
                self.reference(&Target::Recipe {
                    id,
                    step: self.ui.recipe.open_step.clone(),
                    way: None,
                })
            }
            Workspace::Overview | Workspace::Jobs => None,
            _ => {
                let asset = doc.asset(self.model.active_asset.as_ref()?)?;
                match &asset.made {
                    Some(made) => self.reference(&Target::Result {
                        key: made.key(),
                        view: View {
                            plane: Some(self.ui.main_view),
                            slice: self
                                .ui
                                .main_view
                                .axis()
                                .map(|axis| self.ui.display.indices[axis]),
                            window: self.window.applied(),
                        },
                    }),
                    None => self.reference(&Target::Scan(asset.id.clone())),
                }
            }
        }
    }

    /// `target` named as the panel shows it.
    pub(crate) fn reference(&self, target: &Target) -> Option<Reference> {
        let link = self.link(target)?;
        let (kind, name) = self.describe(target).ok()?;
        Some(Reference { link, kind, name })
    }

    /// What a link points at, as a kind and a name; or that it is gone.
    pub(crate) fn describe_link(&self, link: &str) -> Result<(&'static str, String), String> {
        let (project, target) = links::parse(link)?;
        if self.project.as_ref().map(|p| &p.document.id) != Some(&project) {
            return Err("in another project".into());
        }
        self.describe(&target)
    }

    fn describe(&self, target: &Target) -> Result<(&'static str, String), String> {
        let doc = &self.project.as_ref().ok_or("no project")?.document;
        let deleted = || "deleted".to_owned();
        match target {
            Target::Scan(id) => {
                let asset = doc.asset(id).ok_or_else(deleted)?;
                let kind = if scan_runs_recipe(asset) {
                    "scan"
                } else {
                    "item"
                };
                Ok((kind, asset.name.clone()))
            }
            Target::Result { key, view } => {
                let name = self.result_by_key(key).ok_or_else(deleted)?.name.clone();
                Ok(("result", at_view(name, view)))
            }
            Target::Compare { keys, view } => {
                let names = keys
                    .iter()
                    .map(|key| Some(self.result_by_key(key)?.name.clone()))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(deleted)?;
                Ok(("comparison", at_view(names.join(" · "), view)))
            }
            Target::Recipe { id, step, way } => {
                let recipe = doc
                    .recipes
                    .iter()
                    .find(|r| &r.id == id)
                    .ok_or_else(deleted)?;
                let step = step
                    .as_ref()
                    .and_then(|s| recipe.steps.iter().find(|x| &x.id == s));
                let way = way.as_ref().and_then(|w| {
                    recipe
                        .steps
                        .iter()
                        .flat_map(|s| &s.ways)
                        .find(|x| &x.id == w)
                });
                let mut name = recipe.name.clone();
                if let Some(step) = step {
                    name.push_str(&format!(" · {}", super::scans::step_title(&step.operation)));
                }
                if let Some(way) = way {
                    name.push_str(&format!(" · {}", way.name));
                }
                Ok(("recipe", name))
            }
            Target::Run(id) => {
                let run = doc.runs.iter().find(|r| &r.id == id).ok_or_else(deleted)?;
                Ok((
                    "run",
                    format!(
                        "{} on {}",
                        run.recipe.name,
                        crate::wording::plural(run.scans.len(), "scan")
                    ),
                ))
            }
        }
    }

    /// What "@" offers: the project's items and runs whose names or kinds hold `query`.
    pub(crate) fn referable(&self, query: &str) -> Vec<Reference> {
        let Some(project) = &self.project else {
            return vec![];
        };
        let doc = &project.document;
        let query = query.to_lowercase();
        let mut found = vec![];
        for asset in &doc.assets {
            let target = match &asset.made {
                Some(made) => Target::Result {
                    key: made.key(),
                    view: View::default(),
                },
                None => Target::Scan(asset.id.clone()),
            };
            found.extend(self.reference(&target));
        }
        for run in doc.runs.iter().rev() {
            found.extend(self.reference(&Target::Run(run.id.clone())));
        }
        found.retain(|r| r.name.to_lowercase().contains(&query) || r.kind.contains(&query));
        found
    }
}

/// The key of the panel's message box.
pub(crate) const COMPOSER: &str = "agent-message";

fn at_view(name: String, view: &View) -> String {
    match view.slice {
        Some(slice) => format!("{name} · slice {slice}"),
        None => name,
    }
}

/// What Studio tells the agent about where it is and how to work.
fn instructions(project: &str) -> String {
    format!(
        "You are in the agent panel of TomoJAX Studio, a desktop program for tomography, talking with the person using it about their project \"{project}\". You see and use the Studio window only through Studio's tools; you cannot run commands or change files. Snapshot, items, picture, wait and open run straight away. Each act waits until the person approves it in the panel, so say what you are about to do, and why, before you act.\n\nStudio's items and open tools give tomojax-studio:// links to the project's scans, results, recipes and runs. Write a link in your message exactly as a tool gave it, and the panel shows it as a button that opens the thing; to open a result at a view, add plane, slice and window to its link. The person's messages name what they refer to with the same links.\n\nThe panel is a narrow column showing whole messages. Keep them short and plain, in British English, without tables or headings."
    )
}

/// A message in pieces: text, and links the panel draws as chips.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Piece {
    Text(String),
    Link(String),
}

/// Split `text` at its Studio links. A link becomes a chip only when a tool gave it (or the
/// person referred to it): `known` holds those links without their view. Anything else,
/// including a link the agent made up, stays as text. A Markdown link keeps only its target.
pub(crate) fn pieces(text: &str, known: &HashSet<String>) -> Vec<Piece> {
    const SCHEME: &str = "tomojax-studio://";
    let mut pieces = vec![];
    let mut rest = text;
    let mut words = String::new();
    while let Some(at) = rest.find(SCHEME) {
        let end = rest[at..]
            .find(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | '>' | '`' | '"' | '\''))
            .map_or(rest.len(), |n| at + n);
        let link = rest[at..end].trim_end_matches(['.', ',', ';', ':', '!', '?']);
        let end = at + link.len();
        if !known.contains(base(link)) {
            words.push_str(&rest[..end]);
            rest = &rest[end..];
            continue;
        }
        let mut before = &rest[..at];
        let mut after = &rest[end..];
        // [words](link) and `link` and <link> keep only the link.
        if let Some(open) = before
            .strip_suffix("](")
            .and_then(|b| b.rfind('[').map(|i| &b[..i]))
            && after.starts_with(')')
        {
            before = open;
            after = &after[1..];
        } else if let (Some(b), Some(a)) = (
            before.strip_suffix(['`', '<']),
            after.strip_prefix(['`', '>']),
        ) {
            before = b;
            after = a;
        }
        words.push_str(before);
        if !words.is_empty() {
            pieces.push(Piece::Text(std::mem::take(&mut words)));
        }
        pieces.push(Piece::Link(link.to_owned()));
        rest = after;
    }
    words.push_str(rest);
    if !words.is_empty() {
        pieces.push(Piece::Text(words));
    }
    pieces
}

/// A link without the view in its query.
pub(crate) fn base(link: &str) -> &str {
    link.split_once('?').map_or(link, |(b, _)| b)
}

/// The links a conversation's tools gave and the person referred to, without their views.
pub(crate) fn known_links(conversation: &Conversation) -> HashSet<String> {
    const SCHEME: &str = "tomojax-studio://";
    let mut known = HashSet::new();
    for item in &conversation.items {
        let text = match item {
            Item::Tool { result, .. } => result,
            Item::Person { text } => text,
            _ => continue,
        };
        for (at, _) in text.match_indices(SCHEME) {
            let link = text[at..]
                .split(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | '>' | '`' | '"'))
                .next()
                .unwrap_or_default()
                .trim_end_matches(['.', ',', ';', ':']);
            known.insert(base(link).to_owned());
        }
    }
    known
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_links_a_tool_gave_become_chips() {
        let known: HashSet<String> = ["tomojax-studio://p/result/ab12".to_owned()].into();
        let text = "The best is [Automatic](tomojax-studio://p/result/ab12?slice=40), not `tomojax-studio://p/result/zz99`. See tomojax-studio://p/result/ab12.";
        assert_eq!(
            pieces(text, &known),
            vec![
                Piece::Text("The best is ".into()),
                Piece::Link("tomojax-studio://p/result/ab12?slice=40".into()),
                Piece::Text(", not `tomojax-studio://p/result/zz99`. See ".into()),
                Piece::Link("tomojax-studio://p/result/ab12".into()),
                Piece::Text(".".into()),
            ]
        );
        let conversation = Conversation {
            items: vec![Item::Tool {
                id: "t".into(),
                name: "studio_items".into(),
                input: serde_json::json!({}),
                status: studio_core::agents::panel::ToolStatus::Done,
                result: "- a (recipe r) tomojax-studio://p/scan/s1\n".into(),
                images: vec![],
            }],
            ..Default::default()
        };
        assert_eq!(
            known_links(&conversation),
            ["tomojax-studio://p/scan/s1".to_owned()].into()
        );
    }
}
