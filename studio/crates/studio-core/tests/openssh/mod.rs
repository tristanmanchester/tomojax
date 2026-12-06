//! A real, private OpenSSH daemon, run under the account executing cargo test.
use super::{Fixture, events, next_line, readable, script};
use std::{
    fs,
    io::{BufRead, BufReader},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

#[cfg(target_os = "linux")]
mod interactive;

struct Server {
    f: Fixture,
    sshd: Child,
    bin: PathBuf,
}
impl Drop for Server {
    fn drop(&mut self) {
        if let Ok(entries) = fs::read_dir(self.f.root.path().join("run/tomojax")) {
            for entry in entries
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("via-"))
            {
                let _ = Command::new(&self.bin)
                    .arg("-S")
                    .arg(entry.path())
                    .args(["-O", "exit", "inner"])
                    .output();
            }
        }
        let _ = self.ssh().args(["-O", "exit", "outer"]).output();
        let _ = self.sshd.kill();
        let _ = self.sshd.wait();
    }
}
fn success(output: Output) {
    assert!(
        output.status.success(),
        "{}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}
fn key(path: &Path, pass: &str) {
    success(
        Command::new("ssh-keygen")
            .args(["-q", "-t", "ed25519", "-N", pass, "-f"])
            .arg(path)
            .output()
            .unwrap(),
    );
}
impl Server {
    fn start() -> Option<Self> {
        Self::with_password(false)
    }
    fn with_password(password: bool) -> Option<Self> {
        let Some(sshd) = ["/usr/sbin/sshd", "/usr/bin/sshd", "/sbin/sshd"]
            .into_iter()
            .find(|p| Path::new(p).is_file())
        else {
            eprintln!("Skipping OpenSSH integration test: sshd is not installed");
            return None;
        };
        let f = Fixture::new();
        let d = f.root.path();
        key(&d.join("host"), "");
        key(&d.join("client"), "fixture-passphrase");
        let host = d.display();
        let bin = d.join("ssh");
        script(
            &bin,
            &format!("#!/bin/sh\nexec /usr/bin/ssh -F '{host}/client.conf' \"$@\""),
        );
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        fs::write(d.join("client.conf"),format!("Host outer inner\n HostName 127.0.0.1\n Port {port}\n UserKnownHostsFile '{host}/known'\n GlobalKnownHostsFile /dev/null\n IdentitiesOnly yes\n IdentityAgent none\n IdentityFile '{host}/client'\nHost inner\n HostKeyAlias data-host\n ControlPath none\nHost silent\n ProxyCommand sleep 90\n")).unwrap();
        script(
            &d.join("remote"),
            &format!(
                "#!/bin/sh\nexport PATH='{host}':/usr/bin:/bin\nexec /bin/sh -c \"$SSH_ORIGINAL_COMMAND\""
            ),
        );
        fs::write(d.join("sshd.conf"),format!("Port {port}\nListenAddress 127.0.0.1\nHostKey {host}/host\nPidFile {host}/sshd.pid\nAuthorizedKeysFile {host}/client.pub\nStrictModes no\nUsePAM no\nPasswordAuthentication no\nKbdInteractiveAuthentication no\nForceCommand {host}/remote\n")).unwrap();
        if password {
            let conf = d.join("sshd.conf");
            fs::write(
                &conf,
                fs::read_to_string(&conf).unwrap().replace(
                    "PasswordAuthentication no",
                    "PasswordAuthentication yes\nPubkeyAuthentication no\nPermitRootLogin yes",
                ),
            )
            .unwrap();
        }
        let mut child = Command::new(sshd)
            .args(["-D", "-e", "-f"])
            .arg(d.join("sshd.conf"))
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut log = BufReader::new(child.stderr.take().unwrap());
        loop {
            let line = next_line(&mut log);
            if line.starts_with("Server listening on ") {
                break;
            }
            eprintln!("{line}");
        }
        thread::spawn(move || std::io::copy(&mut log, &mut std::io::sink()));
        script(
            &d.join("ask"),
            &format!(
                r#"#!/bin/sh
case "$1" in
*authenticity*) echo trust >> '{host}/prompts'; echo yes ;;
*passphrase*) if [ -f '{host}/tried' ]; then echo right >> '{host}/prompts'; echo fixture-passphrase; else touch '{host}/tried'; echo wrong >> '{host}/prompts'; echo wrong; fi ;;
*) exit 1 ;;
esac"#
            ),
        );
        script(
            &d.join("worker ' ;"),
            &r#"#!/bin/sh
printf '%s\n' '{"type":"ready","protocol":1,"host":"fixture","home":"/","directory":"/","capabilities":["status"],"jobs":"inline","python":"python3","tomojax":"STUDIO_VERSION"}'
printf '%s\n' '{"type":"executor","state":"starting","detail":"queued"}'
printf '%s\n' '{"type":"executor","state":"ready","detail":{"protocol":1,"progress":2,"capabilities":[],"versions":{"tomojax":"test","jax":"test"},"devices":[]}}'
cat >/dev/null
"#.replace("STUDIO_VERSION", studio_core::TOMOJAX_VERSION),
        );
        fs::write(f.config.join("connections.toml"),"[one]\nssh=['outer']\n[two]\nssh=['outer','inner']\n[silent]\nssh=['outer','silent']\n").unwrap();
        Some(Self {
            f,
            sshd: child,
            bin,
        })
    }
    fn ssh(&self) -> Command {
        use std::os::unix::fs::FileTypeExt;
        let mut c = Command::new(&self.bin);
        let sockets = self.f.root.path().join("run/tomojax");
        if let Ok(mut entries) = fs::read_dir(sockets)
            && let Some(path) = entries.find_map(|result| {
                let entry = result.ok()?;
                (entry.file_type().ok()?.is_socket()
                    && !entry.file_name().to_string_lossy().starts_with("via-"))
                .then(|| entry.path())
            })
        {
            c.arg("-S").arg(path);
        }
        c
    }
    fn action(&self, profile: &str, action: &str) -> Output {
        self.f
            .command(profile)
            .env("TEST_ACTION", action)
            .env("TEST_ASKPASS", self.f.root.path().join("ask"))
            .output()
            .unwrap()
    }
}

#[test]
fn encrypted_key_login_reuse_refusals_and_silent_inner_hop() {
    let Some(server) = Server::start() else {
        return;
    };
    let d = server.f.root.path();
    let login = server.action("one", "login");
    assert!(String::from_utf8_lossy(&login.stderr).contains("SSH is connecting to 127.0.0.1"));
    success(login);
    assert_eq!(
        fs::read_to_string(d.join("prompts")).unwrap(),
        "trust\nwrong\nright\n"
    );
    let checked = server.action("one", "check");
    assert!(String::from_utf8_lossy(&checked.stdout).contains("\"host\":\"fixture\""));
    success(checked);
    assert_eq!(server.action("two", "check").status.code(), Some(6));
    success(server.action("two", "login"));
    success(server.action("two", "check"));
    let prompts = fs::read_to_string(d.join("prompts")).unwrap();
    assert_eq!(prompts, "trust\nwrong\nright\ntrust\nright\n");
    for action in ["check", "login"] {
        let begin = Instant::now();
        let silent = server.action("silent", action);
        assert_eq!(
            silent.status.code(),
            Some(4),
            "{}",
            String::from_utf8_lossy(&silent.stderr)
        );
        assert!(begin.elapsed() < Duration::from_secs(32));
    }
    success(server.ssh().args(["-O", "exit", "outer"]).output().unwrap());
    let start = Instant::now();
    let denied = server.action("one", "check");
    assert_eq!(
        denied.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&denied.stderr)
    );
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(fs::read_to_string(d.join("prompts")).unwrap(), prompts);
}

#[cfg(target_os = "linux")]
#[test]
fn password_login_on_both_hosts_is_reused() {
    // The fixture password is accepted only on a private loopback network.
    // Both the client and sshd run inside it with a fresh /tmp.
    let namespace = fs::read_link("/proc/self/ns/net").unwrap();
    if let Some(parent) = std::env::var_os("TOMOJAX_TEST_PRIVATE_LOOPBACK") {
        assert_ne!(
            namespace,
            Path::new(&parent),
            "fixture needs a private network"
        );
    } else {
        let sandbox = [
            "--die-with-parent",
            "--unshare-net",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
        ];
        if !Command::new("bwrap")
            .args(sandbox)
            .arg("true")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            assert!(
                std::env::var_os("TOMOJAX_TEST_REQUIRE_PASSWORD_SSH").is_none(),
                "private loopback unavailable"
            );
            eprintln!("Skipping isolated password fixture: private loopback unavailable");
            return;
        }
        // Both SSH endpoints see this account database inside one mount and network namespace.
        let account =
            String::from_utf8(Command::new("id").arg("-un").output().unwrap().stdout).unwrap();
        let passwd = fs::read_to_string("/etc/passwd").unwrap().lines().map(|line| {
            let mut fields: Vec<_> = line.split(':').collect();
            if fields.first() == Some(&account.trim()) {
                fields[1] = "$6$studio-fixture$5GQOeYuevumX5yolua4T4ZxZDu2ehkwWINlVPxP8d.KEnR2T8UoHTRJCNV0dgwTiTNghv8kWVR8ZJoinrL1Eu/";
            }
            fields.join(":")
        }).collect::<Vec<_>>().join("\n");
        let file = tempfile::NamedTempFile::new().unwrap();
        fs::write(file.path(), format!("{passwd}\n")).unwrap();
        let mut child = Command::new("bwrap");
        child
            .args(sandbox)
            .arg("--ro-bind")
            .arg(file.path())
            .arg("/etc/passwd");
        if Path::new("/etc/shadow").exists() {
            child.args(["--ro-bind", "/dev/null", "/etc/shadow"]);
        }
        let result = child
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "openssh::password_login_on_both_hosts_is_reused",
                "--nocapture",
            ])
            .env("TMPDIR", "/tmp")
            .env("TOMOJAX_TEST_PRIVATE_LOOPBACK", namespace)
            .output()
            .unwrap();
        success(result);
        return;
    }
    let Some(server) = Server::with_password(true) else {
        assert!(
            std::env::var_os("TOMOJAX_TEST_REQUIRE_PASSWORD_SSH").is_none(),
            "missing sshd"
        );
        return;
    };
    let root = server.f.root.path();
    let worker = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tomojax-worker");
    if worker.is_file() {
        let drive = |mode| {
            success(
                server
                    .f
                    .command("two")
                    .env("TEST_STUDIO_LOGIN", mode)
                    .env("TEST_RELAY_WORKER", &worker)
                    .output()
                    .unwrap(),
            )
        };
        // A previously trusted but different key blocks before the first question.
        let other = fs::read_to_string(root.join("client.pub")).unwrap();
        fs::write(root.join("known"), format!("* {other}")).unwrap();
        drive("changed");
        fs::remove_file(root.join("known")).unwrap();
        drive("login");
        success(server.action("two", "check"));
        drive("reuse");
        interactive::through_gateway(&server, &worker);
        return;
    }
    script(
        &root.join("ask"),
        &format!(
            r#"#!/bin/sh
case "$1" in
*authenticity*) printf '%s\n' "$1" >> '{d}/fingerprints'; echo yes ;;
*assword*) echo password >> '{d}/questions'; echo fixture-password ;;
*) exit 1 ;;
esac"#,
            d = root.display()
        ),
    );
    success(server.action("two", "login"));
    success(server.action("two", "check"));
    success(server.action("two", "login"));
    assert_eq!(
        fs::read_to_string(root.join("questions")).unwrap(),
        "password\npassword\n"
    );
    assert_eq!(
        fs::read_to_string(root.join("fingerprints"))
            .unwrap()
            .matches("SHA256:")
            .count(),
        2
    );
}

struct Resume(i32);
impl Drop for Resume {
    fn drop(&mut self) {
        // SAFETY: the paused fixture sshd session cannot exit and reuse its PID.
        unsafe {
            libc::kill(self.0, libc::SIGCONT);
        }
    }
}
#[test]
fn a_local_master_with_a_dead_network_is_retryable() {
    let Some(server) = Server::start() else {
        return;
    };
    success(server.action("one", "login"));
    let out = server.ssh().args(["outer", "echo $PPID"]).output().unwrap();
    assert!(out.status.success());
    let pid: i32 = String::from_utf8(out.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let comm = Command::new("ps")
        .args(["-o", "comm=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    let cmd = String::from_utf8(comm.stdout).unwrap();
    let cmd = cmd.trim().rsplit('/').next().unwrap_or_default();
    assert!(cmd.starts_with("sshd"), "{cmd}");
    // SAFETY: the fixture returned the PID of its own live session.
    assert_eq!(unsafe { libc::kill(pid, libc::SIGSTOP) }, 0);
    let _resume = Resume(pid);
    success(
        server
            .ssh()
            .args(["-O", "check", "outer"])
            .output()
            .unwrap(),
    );
    let start = Instant::now();
    let silent = server.action("one", "check");
    assert_eq!(
        silent.status.code(),
        Some(4),
        "{}",
        String::from_utf8_lossy(&silent.stderr)
    );
    assert!(String::from_utf8_lossy(&silent.stderr).contains("gateway did not answer"));
    assert!(start.elapsed() < Duration::from_secs(32));
}

struct Agent(Child);
impl Drop for Agent {
    fn drop(&mut self) {
        // SAFETY: this fixture agent is the unreaped leader of its private group.
        unsafe {
            libc::kill(-(self.0.id() as i32), libc::SIGKILL);
        }
        let _ = self.0.wait();
    }
}

#[test]
fn an_inner_key_waiting_for_agent_confirmation_times_out() {
    let Some(server) = Server::start() else {
        return;
    };
    success(server.action("one", "login"));
    let d = server.f.root.path();
    let socket = d.join("agent.sock");
    let ask = d.join("confirm");
    let proof = d.join("confirmation-requested");
    script(
        &ask,
        &format!("#!/bin/sh\ntouch '{}'\nexec sleep 45\n", proof.display()),
    );
    use std::os::unix::process::CommandExt;
    let mut agent = Agent(
        Command::new("ssh-agent")
            .process_group(0)
            .args(["-D", "-a"])
            .arg(&socket)
            .env("SSH_ASKPASS", &ask)
            .env("SSH_ASKPASS_REQUIRE", "force")
            .env("DISPLAY", "fixture")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut output = BufReader::new(agent.0.stdout.take().unwrap());
    assert!(next_line(&mut output).contains("SSH_AUTH_SOCK"));
    success(
        Command::new("ssh-add")
            .arg("-c")
            .arg(d.join("client"))
            .env("SSH_AUTH_SOCK", &socket)
            .env("SSH_ASKPASS", d.join("ask"))
            .env("SSH_ASKPASS_REQUIRE", "force")
            .env("DISPLAY", "fixture")
            .output()
            .unwrap(),
    );
    let path = d.join("client.conf");
    let config = fs::read_to_string(&path).unwrap();
    fs::write(
        path,
        format!(
            "Host inner\n IdentityAgent '{}'\n HostKeyAlias data-host\n{config}",
            socket.display()
        ),
    )
    .unwrap();
    // This test exercises agent confirmation after host verification has succeeded.
    let public = fs::read_to_string(d.join("host.pub")).unwrap();
    use std::io::Write;
    writeln!(
        fs::OpenOptions::new()
            .append(true)
            .open(d.join("known"))
            .unwrap(),
        "data-host {public}"
    )
    .unwrap();
    let begin = Instant::now();
    thread::scope(|scope| {
        let handles = ["check", "login"].map(|action| scope.spawn(|| server.action("two", action)));
        for handle in handles {
            let result = handle.join().unwrap();
            assert_eq!(
                result.status.code(),
                Some(4),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    });
    assert!(proof.exists());
    assert!(begin.elapsed() < Duration::from_secs(32));
}

#[test]
fn killing_the_owner_before_ready_ends_its_worker_and_preserves_the_master() {
    let Some(server) = Server::start() else {
        return;
    };
    success(server.action("one", "login"));
    let root = server.f.root.path();
    let mut events = events(root);
    script(
        &root.join("worker ' ;"),
        &format!(
            "#!/bin/sh\necho started > '{0}/events'\ncat >/dev/null\necho stopped > '{0}/events'\n",
            root.display()
        ),
    );
    let child = server.f.command("one");
    let mut owner = Command::new("sh");
    owner
        .args(["-c", "exec 3<&0; \"$@\" <&3 & wait", "owner"])
        .arg(child.get_program())
        .args(child.get_args());
    for (name, value) in child.get_envs() {
        if let Some(value) = value {
            owner.env(name, value);
        }
    }
    let mut owner = owner
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let _still_open = owner.stdin.take();
    assert_eq!(next_line(&mut events), "started");
    owner.kill().unwrap();
    owner.wait().unwrap();
    assert_eq!(next_line(&mut events), "stopped");
    success(
        server
            .ssh()
            .args(["-O", "check", "outer"])
            .output()
            .unwrap(),
    );
}

#[test]
fn cancelling_a_login_closes_its_active_prompt() {
    let Some(server) = Server::start() else {
        return;
    };
    let root = server.f.root.path();
    let setup = events(root);
    let fifo = root.join("events");
    let mut prompt = BufReader::new(fs::File::open(&fifo).unwrap());
    script(
        &root.join("ask"),
        &format!(
            "#!/bin/sh\nexec 3>'{}'\necho open >&3\nexec sleep 600\n",
            fifo.display()
        ),
    );
    let mut login = server
        .f
        .command("one")
        .env("TEST_ACTION", "login")
        .env("TEST_ASKPASS", root.join("ask"))
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(next_line(&mut prompt), "open");
    drop(setup); // Only the prompt now holds the write end.
    // SAFETY: login is our live, unreaped child.
    unsafe {
        libc::kill(login.id() as i32, libc::SIGTERM);
    }
    assert_eq!(login.wait().unwrap().code(), Some(130));
    readable(&prompt);
    assert!(
        prompt.fill_buf().unwrap().is_empty(),
        "prompt kept the pipe open"
    );
}

/// The repeated questions each mode answers wrongly first must say why SSH asked again.
fn awaiting_reason(
    mode: &str,
    questions: &[(usize, &str)],
    prompt: &studio_core::connection::SshPrompt,
) -> bool {
    use studio_core::connection::Challenge;
    let retry = prompt.retry.as_deref().unwrap_or("");
    let Challenge::Answer(question) = &prompt.challenge else {
        return false;
    };
    if mode == "otp" && prompt.hop == 2 && questions.last() == Some(&(2, "code")) {
        let rejected = "Your token code was rejected.";
        !question.contains(rejected) && !retry.contains(rejected)
    } else if mode == "login" && prompt.hop == 1 && questions.len() == 2 {
        !retry.contains("try again")
    } else {
        false
    }
}

/// The parent creates the private daemon and this client gets the fixture's
/// PATH and config in a fresh process, like a running Studio window.
pub(super) fn drive_studio_login(name: &str, mode: &str, worker: &Path) {
    use studio_core::connection::{Challenge, Profile, Prompted, SetupStep, SetupTask};
    let profile = Profile::load(name).unwrap();
    let mut login = SetupTask::draft(worker, &profile, worker, SetupStep::Login).unwrap();
    let mut questions = Vec::new();
    let mut open = None;
    let deadline = Instant::now() + Duration::from_secs(35);
    loop {
        assert!(Instant::now() < deadline, "{mode} {questions:?} {open:?}");
        match login.next_prompt().unwrap() {
            Some(Prompted::Question(prompt)) => open = Some(prompt),
            Some(Prompted::Reason(reason)) => {
                open.as_mut().expect("a reason follows its question").retry = Some(reason)
            }
            None => {}
        }
        // A repeated question is answered once it says why SSH asked again, as a person would.
        let waiting = open
            .as_ref()
            .is_some_and(|prompt| awaiting_reason(mode, &questions, prompt));
        if !waiting && let Some(prompt) = open.take() {
            assert!(
                matches!(mode, "login" | "otp"),
                "unexpected prompt for {mode}"
            );
            assert_eq!(prompt.total, 2);
            assert_eq!(prompt.host, profile.hops()[prompt.hop - 1]);
            let (kind, answer) = match prompt.challenge {
                Challenge::Trust(key) => {
                    assert!(key.starts_with("SHA256:"));
                    ("trust", "yes")
                }
                Challenge::Answer(q) if mode == "otp" && prompt.hop == 2 => {
                    if q.trim().ends_with("Instrument password:") {
                        ("password", "instrument-password")
                    } else {
                        assert!(q.trim().ends_with("One-time code from your token:"), "{q}");
                        if questions.last() == Some(&(2, "code")) {
                            ("code", "219306")
                        } else {
                            ("code", "wrong")
                        }
                    }
                }
                Challenge::Answer(q) => {
                    assert!(q.contains("password"), "{q}");
                    if mode == "login" && prompt.hop == 1 && questions.len() == 1 {
                        ("password", "wrong")
                    } else {
                        ("password", "fixture-password")
                    }
                }
                other => panic!("unexpected challenge {other:?}"),
            };
            questions.push((prompt.hop, kind));
            login.answer(answer).unwrap();
        }
        match login.poll() {
            Ok(None) => {}
            Ok(Some(_)) => {
                assert_ne!(mode, "changed");
                break;
            }
            Err(error) => {
                assert_eq!(mode, "changed", "{error}");
                assert!(
                    error
                        .to_string()
                        .starts_with("outer: It answered with a different key than before"),
                    "{error}"
                );
                break;
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
    if mode == "otp" {
        assert_eq!(
            questions,
            [
                (1, "trust"),
                (1, "password"),
                (2, "trust"),
                (2, "password"),
                (2, "code"),
                (2, "code")
            ]
        );
    } else if mode == "login" {
        assert_eq!(
            questions,
            [
                (1, "trust"),
                (1, "password"),
                (1, "password"),
                (2, "trust"),
                (2, "password")
            ]
        );
    }
}
