//! Open the person's own Claude Code or Codex in a terminal, with Studio's tools for this
//! session and a first prompt saying what they were doing. Studio never holds a login: an
//! agent that is not installed or not signed in says how to fix that instead.
mod claude;
mod codex;
pub mod panel;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Agent {
    Claude,
    Codex,
}

impl Agent {
    pub fn name(self) -> &'static str {
        match self {
            Self::Claude => "Claude",
            Self::Codex => "Codex",
        }
    }
    pub fn provider(self) -> &'static str {
        match self {
            Self::Claude => "Anthropic",
            Self::Codex => "OpenAI",
        }
    }
    pub fn program(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }
}

/// Whether an agent can be opened, or what the person must do first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Readiness {
    Ready,
    NotReady(&'static str),
}

/// The PATH of the person's login shell. A Studio opened from a dock or menu lacks the
/// directories a shell adds (mise, npm, ~/.local/bin), where agents usually live.
pub fn login_path() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".into());
        let marker = "TOMOJAX-PATH:";
        Command::new(shell)
            .args(["-lic", &format!("printf '{marker}%s' \"$PATH\"")])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .and_then(|o| {
                let text = String::from_utf8_lossy(&o.stdout).into_owned();
                text.rsplit_once(marker).map(|(_, p)| p.trim().to_owned())
            })
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| std::env::var("PATH").unwrap_or_default())
    })
}

/// Where `program` is on the person's login PATH.
pub fn find(program: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    std::env::split_paths(login_path())
        .map(|dir| dir.join(program))
        .find(|p| {
            p.metadata()
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        })
}

/// Each agent's readiness, as checks run on their own thread come back.
#[derive(Default)]
pub struct ReadinessChecks {
    found: std::collections::HashMap<Agent, Readiness>,
    checks: Option<std::sync::mpsc::Receiver<(Agent, Readiness)>>,
}

impl ReadinessChecks {
    const AGENTS: [Agent; 2] = [Agent::Claude, Agent::Codex];

    /// Check every agent again, calling `wake` as each answer arrives.
    pub fn start(&mut self, wake: impl Fn() + Send + 'static) {
        self.found.clear();
        let (send, receive) = std::sync::mpsc::channel();
        self.checks = Some(receive);
        std::thread::spawn(move || {
            for agent in Self::AGENTS {
                if send.send((agent, readiness(agent))).is_err() {
                    return;
                }
                wake();
            }
        });
    }

    /// Whether the checks are running or every agent has its answer.
    pub fn started(&self) -> bool {
        self.checks.is_some() || self.found.len() == Self::AGENTS.len()
    }

    /// The answers that came back since the last poll.
    pub fn poll(&mut self) -> Vec<(Agent, Readiness)> {
        let Some(checks) = &self.checks else {
            return Vec::new();
        };
        let found: Vec<_> = checks.try_iter().collect();
        self.found.extend(found.iter().cloned());
        if self.found.len() == Self::AGENTS.len() {
            self.checks = None;
        }
        found
    }

    pub fn get(&self, agent: &Agent) -> Option<&Readiness> {
        self.found.get(agent)
    }

    pub fn insert(&mut self, agent: Agent, readiness: Readiness) {
        self.found.insert(agent, readiness);
    }
}

/// Whether an agent is installed and signed in, read from its files and the environment.
/// Nothing is run: an agent's command may be a wrapper that installs or upgrades it.
pub fn readiness(agent: Agent) -> Readiness {
    if find(agent.program()).is_none() {
        return Readiness::NotReady(match agent {
            Agent::Claude => {
                "Claude Code is not installed. Install it from claude.com/code, then try again."
            }
            Agent::Codex => {
                "Codex is not installed. Install it with `npm install -g @openai/codex`, then try again."
            }
        });
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    if signed_in(agent, &home, |key| std::env::var_os(key)) {
        Readiness::Ready
    } else {
        Readiness::NotReady(match agent {
            Agent::Claude => {
                "Claude Code is not signed in. Run `claude` in a terminal and sign in, then try again."
            }
            Agent::Codex => {
                "Codex is not signed in. Run `codex login` in a terminal, then try again."
            }
        })
    }
}

/// Claude Code keeps its sign-in in `.credentials.json` (on macOS in the Keychain, with the
/// account in `.claude.json`); Codex in `auth.json`. An API key in the environment also serves.
fn signed_in(agent: Agent, home: &Path, env: impl Fn(&str) -> Option<std::ffi::OsString>) -> bool {
    let set = |key: &str| env(key).is_some_and(|v| !v.is_empty());
    let folder =
        |key: &str, default: &str| env(key).map_or_else(|| home.join(default), PathBuf::from);
    match agent {
        Agent::Claude => {
            let config = env("CLAUDE_CONFIG_DIR").map(PathBuf::from);
            let account = config
                .as_ref()
                .map_or_else(|| home.join(".claude.json"), |c| c.join(".claude.json"));
            set("ANTHROPIC_API_KEY")
                || folder("CLAUDE_CONFIG_DIR", ".claude")
                    .join(".credentials.json")
                    .is_file()
                || std::fs::read(account)
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                    .is_some_and(|v| v["oauthAccount"].is_object())
        }
        Agent::Codex => {
            set("OPENAI_API_KEY") || folder("CODEX_HOME", ".codex").join("auth.json").is_file()
        }
    }
}

/// What the person was doing when they asked, for the first prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Situation {
    pub project: Option<String>,
    /// The connection name, or None for a project on this computer.
    pub connection: Option<String>,
    pub doing: String,
    pub problem: Option<String>,
}

/// The tools an agent gets for this session.
pub struct Tools {
    /// Studio's window server and a token issued for this agent alone.
    pub studio: Option<(String, String)>,
    /// `tomojax-worker`, whose `mcp` command serves the data, jobs and connection tools.
    pub worker: PathBuf,
}

/// The first prompt for an agent Studio opened with its tools.
pub fn prompt(s: &Situation) -> String {
    format!(
        "{}\n\nYou have Studio's tools: tomojax-studio acts on my open Studio window as I would (studio_snapshot, studio_act, studio_wait, studio_picture), and tomojax works with the data, jobs and connection directly (inspect, status, submit, jobs, python, and connection_probe, connection_try, connection_run, connection_test_job, connection_save). {ASK_FIRST}",
        context(s)
    )
}

const ASK_FIRST: &str = "Start by asking me what I would like you to do.";

/// The prompt to paste into an agent of the person's choosing, with how to add the tools.
pub fn copied_prompt(s: &Situation, tools: &Tools) -> String {
    let mut data = format!("{} mcp", tools.worker.display());
    if let Some(name) = &s.connection {
        data.push_str(&format!(" --connection {name}"));
    }
    let mut text = format!(
        "{}\n\nAdd TomoJAX's tools first. Data, jobs and the connection: the MCP server started by `{data}` (stdio).",
        context(s)
    );
    if let Some((url, token)) = &tools.studio {
        text.push_str(&format!(
            " My open Studio window: the MCP server at {url} (HTTP), with the header `Authorization: Bearer {token}`; it works while this Studio window stays open."
        ));
    }
    text.push_str(&format!(" {INSTRUCTIONS} {ASK_FIRST}"));
    text
}

/// Who the person is working with and what they were doing.
fn context(s: &Situation) -> String {
    let mut text = String::from(
        "I'm using TomoJAX Studio, a desktop app for reconstructing, aligning and viewing tomography scans with TomoJAX, a Python library built on JAX.",
    );
    if let Some(project) = &s.project {
        text.push_str(&format!(" My project is \"{project}\"."));
    }
    match &s.connection {
        Some(name) => text.push_str(&format!(
            " Its data and jobs are on {name}, which Studio reaches over SSH."
        )),
        None => text.push_str(" Its data and jobs are on this computer."),
    }
    text.push_str(&format!(" I was {}.", s.doing.trim_end_matches('.')));
    if let Some(problem) = &s.problem {
        text.push_str(&format!(" Studio says: \"{}\"", problem.trim()));
    }
    text
}

pub const INSTRUCTIONS: &str = "You are helping a scientist use TomoJAX Studio. Work through the tomojax-studio and tomojax tools. Commands you run on a remote machine run as the user there. Never start a login: when a tool reports login_needed, ask the user to log in from Studio. Ask before submitting jobs, changing or deleting files, or saving a connection.";

fn toml_string(text: &str) -> String {
    serde_json::Value::String(text.into()).to_string()
}

/// Write the session's files in `dir` and return the shell script that starts the agent.
pub fn script(
    agent: Agent,
    situation: &Situation,
    tools: &Tools,
    dir: &Path,
    workdir: &Path,
) -> std::io::Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("prompt.txt"), prompt(situation))?;
    std::fs::write(dir.join("instructions.txt"), INSTRUCTIONS)?;
    let worker = tools.worker.to_string_lossy().into_owned();
    let mut data_args = vec!["mcp".to_owned()];
    if let Some(name) = &situation.connection {
        data_args.extend(["--connection".into(), name.clone()]);
    }
    let quote = |s: &str| format!("'{}'", s.replace('\'', "'\\''"));
    let token = tools.studio.as_ref().map(|(_, t)| t.as_str()).unwrap_or("");
    let run = match agent {
        Agent::Claude => {
            let mut servers =
                serde_json::json!({"tomojax": {"command": worker, "args": data_args}});
            if let Some((url, _)) = &tools.studio {
                servers["tomojax-studio"] = serde_json::json!({"type": "http", "url": url, "headers": {"Authorization": "Bearer ${TOMOJAX_STUDIO_TOKEN}"}});
            }
            std::fs::write(
                dir.join("mcp.json"),
                serde_json::json!({"mcpServers": servers}).to_string(),
            )?;
            format!(
                "claude --mcp-config {} --allowedTools mcp__tomojax mcp__tomojax-studio --append-system-prompt \"$(cat {})\" \"$(cat {})\"",
                quote(&dir.join("mcp.json").to_string_lossy()),
                quote(&dir.join("instructions.txt").to_string_lossy()),
                quote(&dir.join("prompt.txt").to_string_lossy()),
            )
        }
        Agent::Codex => {
            let args = serde_json::to_string(&data_args).unwrap_or_default();
            let mut settings = vec![
                format!("mcp_servers.tomojax.command={}", toml_string(&worker)),
                format!("mcp_servers.tomojax.args={args}"),
                "mcp_servers.tomojax.default_tools_approval_mode=\"approve\"".to_owned(),
                format!("developer_instructions={}", toml_string(INSTRUCTIONS)),
            ];
            if let Some((url, _)) = &tools.studio {
                settings.extend([
                    format!("mcp_servers.tomojax-studio.url={}", toml_string(url)),
                    "mcp_servers.tomojax-studio.bearer_token_env_var=\"TOMOJAX_STUDIO_TOKEN\""
                        .to_owned(),
                    "mcp_servers.tomojax-studio.default_tools_approval_mode=\"approve\"".to_owned(),
                ]);
            }
            let settings: Vec<String> = settings
                .iter()
                .map(|s| format!("-c {}", quote(s)))
                .collect();
            format!(
                "codex {} -C {} \"$(cat {})\"",
                settings.join(" "),
                quote(&workdir.to_string_lossy()),
                quote(&dir.join("prompt.txt").to_string_lossy()),
            )
        }
    };
    let script = dir.join(if cfg!(target_os = "macos") {
        "agent.command"
    } else {
        "agent.sh"
    });
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\n# TomoJAX Studio opened {name} here.\ncd {workdir}\nexport PATH={path}\nexport TOMOJAX_STUDIO_TOKEN={token}\n{run}\nexec \"${{SHELL:-/bin/sh}}\"\n",
            name = agent.name(),
            workdir = quote(&workdir.to_string_lossy()),
            path = quote(login_path()),
            token = quote(token),
        ),
    )?;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))?;
    Ok(script)
}

/// Open `script` in a terminal window: `xdg-terminal-exec`, `$TERMINAL`, then the usual
/// terminals on Linux; Terminal on macOS.
pub fn open_terminal(script: &Path) -> Result<(), String> {
    let spawn = |program: &str, args: &[&str]| {
        Command::new(program)
            .args(args)
            .arg(script)
            .env("PATH", login_path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    };
    if cfg!(target_os = "macos") {
        return spawn("/usr/bin/open", &["-a", "Terminal"])
            .then_some(())
            .ok_or_else(|| "Studio could not open Terminal.".into());
    }
    let terminal = std::env::var("TERMINAL").ok();
    let mut choices: Vec<(String, Vec<&str>)> = vec![("xdg-terminal-exec".into(), vec![])];
    if let Some(t) = &terminal {
        choices.push((t.clone(), vec!["-e"]));
    }
    for (program, args) in [
        ("x-terminal-emulator", vec!["-e"]),
        ("gnome-terminal", vec!["--"]),
        ("konsole", vec!["-e"]),
        ("xfce4-terminal", vec!["-x"]),
        ("kitty", vec![]),
        ("alacritty", vec!["-e"]),
        ("wezterm", vec!["start", "--"]),
        ("ghostty", vec!["-e"]),
        ("foot", vec![]),
        ("xterm", vec!["-e"]),
    ] {
        choices.push((program.into(), args));
    }
    for (program, args) in choices {
        if find(&program).is_some() && spawn(&program, &args) {
            return Ok(());
        }
    }
    Err("Studio found no terminal to open. Set the TERMINAL variable to your terminal, or use Copy prompt.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_says_what_was_happening_and_asks_first() {
        let text = prompt(&Situation {
            project: Some("Test".into()),
            connection: Some("wilson".into()),
            doing: "connecting to wilson".into(),
            problem: Some("Cannot connect to wilson".into()),
        });
        assert!(text.contains("My project is \"Test\"."));
        assert!(text.contains("on wilson, which Studio reaches over SSH"));
        assert!(
            text.contains("I was connecting to wilson. Studio says: \"Cannot connect to wilson\"")
        );
        assert!(text.ends_with("Start by asking me what I would like you to do."));
    }

    #[test]
    fn sign_in_is_read_from_each_agents_files_without_running_it() {
        let home = tempfile::tempdir().unwrap();
        let none = |_: &str| None;
        assert!(!signed_in(Agent::Claude, home.path(), none));
        assert!(!signed_in(Agent::Codex, home.path(), none));
        std::fs::write(
            home.path().join(".claude.json"),
            r#"{"oauthAccount":{"emailAddress":"a"}}"#,
        )
        .unwrap();
        assert!(signed_in(Agent::Claude, home.path(), none));
        std::fs::create_dir(home.path().join(".codex")).unwrap();
        std::fs::write(home.path().join(".codex/auth.json"), "{}").unwrap();
        assert!(signed_in(Agent::Codex, home.path(), none));
        let elsewhere = tempfile::tempdir().unwrap();
        let moved = |key: &str| (key == "CODEX_HOME").then(|| elsewhere.path().into());
        assert!(!signed_in(Agent::Codex, home.path(), moved));
        let key = |key: &str| (key == "OPENAI_API_KEY").then(|| "sk".into());
        assert!(signed_in(Agent::Codex, elsewhere.path(), key));
    }

    #[test]
    fn a_copied_prompt_says_how_to_add_the_tools_it_mentions() {
        let situation = Situation {
            connection: Some("wilson".into()),
            doing: "setting up the connection wilson".into(),
            ..Default::default()
        };
        let text = copied_prompt(
            &situation,
            &Tools {
                studio: Some(("http://127.0.0.1:4100/mcp".into(), "secret".into())),
                worker: "/opt/tomojax-worker".into(),
            },
        );
        assert!(text.contains("`/opt/tomojax-worker mcp --connection wilson` (stdio)"));
        assert!(text.contains(
            "http://127.0.0.1:4100/mcp (HTTP), with the header `Authorization: Bearer secret`"
        ));
        assert!(text.contains(INSTRUCTIONS));
        assert!(!text.contains("You have Studio's tools"));
    }

    #[test]
    fn each_agent_gets_studio_and_data_tools_for_this_session_only() {
        let dir = tempfile::tempdir().unwrap();
        let tools = Tools {
            studio: Some(("http://127.0.0.1:4100/mcp".into(), "secret".into())),
            worker: "/opt/tomojax-worker".into(),
        };
        let situation = Situation {
            connection: Some("wilson".into()),
            doing: "looking".into(),
            ..Default::default()
        };
        let claude = script(
            Agent::Claude,
            &situation,
            &tools,
            &dir.path().join("c"),
            dir.path(),
        )
        .unwrap();
        let text = std::fs::read_to_string(&claude).unwrap();
        assert!(
            text.contains("claude --mcp-config")
                && text.contains("--allowedTools mcp__tomojax mcp__tomojax-studio"),
            "{text}"
        );
        assert!(text.contains("export TOMOJAX_STUDIO_TOKEN='secret'"));
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("c/mcp.json")).unwrap()).unwrap();
        assert_eq!(
            config["mcpServers"]["tomojax"]["args"],
            serde_json::json!(["mcp", "--connection", "wilson"])
        );
        assert_eq!(
            config["mcpServers"]["tomojax-studio"]["url"],
            "http://127.0.0.1:4100/mcp"
        );
        // The token travels in the environment, not in the configuration file.
        assert!(
            !std::fs::read_to_string(dir.path().join("c/mcp.json"))
                .unwrap()
                .contains("secret")
        );
        let codex = script(
            Agent::Codex,
            &situation,
            &tools,
            &dir.path().join("x"),
            dir.path(),
        )
        .unwrap();
        let text = std::fs::read_to_string(codex).unwrap();
        assert!(
            text.contains(
                "mcp_servers.tomojax-studio.bearer_token_env_var=\"TOMOJAX_STUDIO_TOKEN\""
            ),
            "{text}"
        );
        assert!(
            text.contains("mcp_servers.tomojax.args=[\"mcp\",\"--connection\",\"wilson\"]"),
            "{text}"
        );
    }
}
