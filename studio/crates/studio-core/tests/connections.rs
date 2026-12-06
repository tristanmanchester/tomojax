//! Exercise the transport as a separate client, with a fake system ssh on PATH.

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use studio_core::connection::{connect, worker_path};
use tempfile::TempDir;

// Re-enter this test in a fresh process so each SSH client gets its own PATH,
// signal handlers and inherited stdio, just as tomojax-worker connect does.
#[test]
fn driver() {
    let Ok(profile) = std::env::var("TEST_PROFILE") else {
        return;
    };
    if let Ok(mode) = std::env::var("TEST_STUDIO_LOGIN") {
        let worker = PathBuf::from(std::env::var_os("TEST_RELAY_WORKER").unwrap());
        return openssh::drive_studio_login(&profile, &mode, &worker);
    }
    let worker = std::env::var("TEST_WORKER").unwrap();
    let helper = std::env::var_os("TEST_ASKPASS").map(PathBuf::from);
    let mut args = vec![profile];
    if let Ok(action) = std::env::var("TEST_ACTION") {
        args.push(format!("--{action}"));
    }
    let executable = |profile: &_| {
        if std::env::var_os("TEST_DEPLOY").is_some() {
            worker_path(profile, Path::new(&worker))
        } else {
            Ok(worker.clone())
        }
    };
    let code = connect(&args, executable, helper.as_deref()).unwrap_or_else(|e| {
        eprintln!("{e}");
        e.status as i32
    });
    std::process::exit(code);
}

fn script(path: &Path, contents: &str) {
    // A concurrent test can fork between open and close. Write in a separate
    // process so it cannot inherit a writable executable and cause ETXTBSY.
    use std::{io::Write, process::Stdio};
    let mut writer = Command::new("sh")
        .args(["-c", r#"cat > "$1" && chmod 700 "$1""#, "write-script"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    writer
        .stdin
        .take()
        .unwrap()
        .write_all(contents.as_bytes())
        .unwrap();
    assert!(writer.wait().unwrap().success());
}

struct Fixture {
    root: TempDir,
    config: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        // SSH control sockets live under this root. macOS's TMPDIR is too long for them.
        let root = tempfile::tempdir_in("/tmp").unwrap();
        let config = root.path().join("tomojax");
        fs::create_dir(&config).unwrap();
        fs::create_dir(root.path().join("run")).unwrap();
        script(
            &root.path().join("ssh"),
            r#"#!/bin/sh
if [ "$1" = "-G" ]; then echo "hostname $3"; echo "controlpath /user/own-socket"; echo "controlpersist 3600"; echo "controlmaster auto"; exit; fi
printf '%s\0' "$@" >> "$LOG"
while [ "$1" != "--" ]; do shift; done
shift 2
exec sh -c "$1"
"#,
        );
        script(
            &root.path().join("worker ' ;"),
            r#"#!/bin/sh
printf '%s\0' "$@" > "$ARGUMENTS"
printf '%s\n' '{"type":"ready","protocol":1,"home":"/","directory":"/","host":"test","capabilities":[],"jobs":"inline","python":"python3"}'
printf '\000\377abc\n'
"#,
        );
        Self { root, config }
    }
    fn command(&self, profile: &str) -> Command {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "driver", "--nocapture"])
            .env("TEST_PROFILE", profile)
            .env("TEST_WORKER", self.root.path().join("worker ' ;"))
            .env("ARGUMENTS", self.root.path().join("arguments"))
            .env("XDG_CONFIG_HOME", self.root.path())
            .env("XDG_RUNTIME_DIR", self.root.path().join("run"))
            .env("LOG", self.root.path().join("argv"))
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin", self.root.path().display()),
            );
        c
    }
    fn run(&self, profile: &str) -> Output {
        self.command(profile).output().unwrap()
    }
}

#[test]
fn local_one_and_two_hops_deliver_the_exact_worker_arguments() {
    for hops in [vec![], vec!["outer"], vec!["outer", "inner"]] {
        let f = Fixture::new();

        fs::write(f.config.join("connections.toml"), format!(
            "[fixture]\nssh={hops:?}\npython=\"/usr/bin/python3\"\nsession=\"env A='spaces and ; quotes'\"\nsbatch=\"-p k11\"\n"
        )).unwrap();
        let result = f.run("fixture");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(result.stdout.ends_with(b"\x00\xffabc\n"));
        let argv = fs::read_to_string(f.root.path().join("arguments")).unwrap();
        let jobs = if hops.is_empty() { "inline" } else { "process" };
        assert_eq!(
            argv,
            format!(
                "serve\0--jobs\0{jobs}\0--idle-exit\x00120\0--sbatch\0-p k11\0--session\0env A='spaces and ; quotes'\0--python\0/usr/bin/python3\0"
            )
        );
        if !hops.is_empty() {
            let log = fs::read_to_string(f.root.path().join("argv")).unwrap();
            let options: Vec<_> = log.split('\0').collect();
            for host in &hops {
                assert!(options.windows(2).any(|pair| pair == ["--", *host]));
            }
            assert_eq!(
                options.iter().filter(|s| **s == "BatchMode=yes").count(),
                hops.len()
            );
            assert!(!options.contains(&"-S"));
            assert!(
                !options
                    .iter()
                    .any(|v| v.starts_with("ControlPath=") || v.starts_with("ControlPersist="))
            );
        } else {
            assert!(!f.root.path().join("argv").exists());
        }
    }
}

// OpenSSH tries each address returned for a destination in order. Keep DNS and
// unroutable addresses out of the test while exercising the client's real clock.
#[test]
fn ssh_can_reach_a_later_address_before_starting_the_worker() {
    let f = Fixture::new();
    let root = f.root.path();
    fs::write(
        f.config.join("connections.toml"),
        "[lab]\nssh=['lab-host']\n",
    )
    .unwrap();
    fs::rename(root.join("ssh"), root.join("fixture-ssh")).unwrap();
    script(
        &root.join("ssh"),
        r#"#!/bin/sh
if [ "$1" != -G ]; then
    for addr in fd00::1 fd00::2 192.0.2.1; do
        case " $* " in *" -v "*) echo "debug1: Connecting to lab-host [$addr] port 22." >&2 ;; esac
        case "$addr" in *:*) sleep 10 ;; esac
    done
fi
exec fixture-ssh "$@"
"#,
    );
    // Cache the fixture worker as a previous session would. Both the cache
    // probe and the worker launch must survive the address fallback.
    use sha2::{Digest, Sha256};
    let worker = root.join("worker ' ;");
    script(&root.join("uname"), "#!/bin/sh\necho 'Linux x86_64'\n");
    std::os::unix::fs::symlink(&worker, root.join("tomojax-worker-linux-x86_64")).unwrap();
    let hash = Sha256::digest(fs::read(&worker).unwrap());
    let cache = root.join(".cache/tomojax");
    fs::create_dir_all(&cache).unwrap();
    fs::copy(&worker, cache.join(format!("worker-{hash:x}"))).unwrap();
    let result = f
        .command("lab")
        .env("HOME", root)
        .env("TEST_DEPLOY", "1")
        .current_dir(root)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    assert!(
        stderr.contains("[fd00::2]") && stderr.contains("[192.0.2.1]"),
        "{stderr}"
    );
    assert!(stderr.contains("Starting TomoJAX"), "{stderr}");
    assert!(result.stdout.ends_with(b"\x00\xffabc\n"));
}

#[test]
fn data_host_platform_and_upload_errors_reach_the_client_before_startup() {
    let f = Fixture::new();
    let root = f.root.path();
    fs::write(
        f.config.join("connections.toml"),
        "[host]\nssh=['workstation']\n",
    )
    .unwrap();
    let run = || {
        f.command("host")
            .env("HOME", root)
            .env("TEST_DEPLOY", "1")
            .current_dir(root)
            .output()
            .unwrap()
    };
    script(&root.join("uname"), "#!/bin/sh\necho 'Darwin arm64'\n");
    let refused = run();
    let detail = String::from_utf8(refused.stderr).unwrap();
    assert_eq!(refused.status.code(), Some(5));
    assert!(
        detail.contains("Studio can't run on workstation")
            && detail.contains("Connect to a computer running Linux")
            && detail.contains("Darwin arm64"),
        "{detail}"
    );
    assert!(
        !root.join(".cache").exists(),
        "no upload on an unsupported OS"
    );

    let worker = root.join("worker ' ;");
    std::os::unix::fs::symlink(&worker, root.join("tomojax-worker-linux-x86_64")).unwrap();
    script(&root.join("uname"), "#!/bin/sh\necho 'Linux x86_64'\n");
    script(
        &root.join("gzip"),
        "#!/bin/sh\necho 'Disk quota exceeded' >&2\nexit 1\n",
    );
    let upload = run();
    let detail = String::from_utf8(upload.stderr).unwrap();
    assert_eq!(upload.status.code(), Some(5));
    assert!(
        detail.contains("Studio couldn't copy its helper program to workstation")
            && detail.contains("disk quota exceeded")
            && detail.contains("Free space"),
        "{detail}"
    );
    assert_eq!(
        fs::read_dir(root.join(".cache/tomojax")).unwrap().count(),
        0
    );
}

#[test]
fn scheduler_never_gates_the_handshake_and_a_missing_worker_blocks() {
    let f = Fixture::new();
    fs::write(
        f.config.join("connections.toml"),
        "[busy]\nssh=['outer']\nsession='false'\n",
    )
    .unwrap();
    assert!(f.run("busy").status.success());
    assert_eq!(
        f.command("busy")
            .env("TEST_WORKER", "/absent")
            .output()
            .unwrap()
            .status
            .code(),
        Some(5)
    );
}

#[test]
fn a_check_whose_executor_cannot_start_reports_why() {
    // As at a site whose python lacks TomoJAX: the worker is up, its executor is not.
    let f = Fixture::new();
    fs::write(f.config.join("connections.toml"), "[here]\n").unwrap();
    let worker = f.root.path().join("worker without tomojax");
    script(
        &worker,
        r#"#!/bin/sh
printf '%s\n' '{"type":"ready","protocol":1,"home":"/","directory":"/","host":"test","capabilities":[],"jobs":"inline","python":"python3"}'
printf '%s\n' '{"type":"executor","generation":1,"state":"starting","detail":null}'
printf '%s\n' '{"type":"executor","generation":1,"state":"starting","detail":"/usr/bin/python3: No module named tomojax"}'
printf '%s\n' '{"type":"executor","generation":1,"state":"gone","detail":"executor output ended"}'
cat > /dev/null
"#,
    );
    let result = f
        .command("here")
        .env("TEST_WORKER", &worker)
        .env("TEST_ACTION", "check")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(5), "{stderr}");
    assert!(
        stderr.contains("/usr/bin/python3: No module named tomojax"),
        "{stderr}"
    );
}

mod openssh;

use proptest::prelude::*;
proptest! {
    #[test]
    fn an_argument_survives_every_shell(value in "[^\\x00-\\x08\\x0b-\\x1f\\x7f]{0,60}", depth in 0..=2usize) {
        let f = Fixture::new();
        let hops = &["outer", "inner"][..depth];
        let value_toml = serde_json::to_string(&value).unwrap();
        fs::write(
            f.config.join("connections.toml"),
            format!("[p]\nssh={hops:?}\nsession={value_toml}\n"),
        )
        .unwrap();
        let output = f.run("p");
        prop_assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let args = fs::read_to_string(f.root.path().join("arguments")).unwrap();
        prop_assert!(
            args.split_terminator('\0')
                .collect::<Vec<_>>()
                .ends_with(&["--session", &value])
        );
    }
}

const WATCHDOG: std::time::Duration = std::time::Duration::from_secs(120);

// Wait for a fixture message or EOF, with a watchdog for broken fixtures. This uses
// select: macOS's poll never reports a FIFO whose writers have all closed.
fn readable<R: Read + AsRawFd>(reader: &BufReader<R>) {
    if reader.buffer().is_empty() {
        let fd = reader.get_ref().as_raw_fd();
        // SAFETY: reader owns the open fd, below FD_SETSIZE in a test process, and select
        // receives a set and a timeout that live for the call.
        let ready = unsafe {
            let mut set: libc::fd_set = std::mem::zeroed();
            libc::FD_ZERO(&mut set);
            libc::FD_SET(fd, &mut set);
            let mut timeout = libc::timeval {
                tv_sec: WATCHDOG.as_secs() as _,
                tv_usec: 0,
            };
            libc::select(
                fd + 1,
                &mut set,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut timeout,
            )
        };
        assert_eq!(ready, 1, "fixture did not signal readiness");
    }
}

fn next_line<R: Read + AsRawFd>(reader: &mut BufReader<R>) -> String {
    readable(reader);
    let mut line = String::new();
    assert_ne!(
        reader.read_line(&mut line).unwrap(),
        0,
        "fixture exited before signalling readiness"
    );
    line.trim_end().to_owned()
}

fn events(root: &Path) -> BufReader<fs::File> {
    let fifo = root.join("events");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );
    BufReader::new(
        fs::File::options()
            .read(true)
            .write(true)
            .open(fifo)
            .unwrap(),
    )
}

// Drive the same wake callback and scheduled polls as Studio.
struct Wakes(std::sync::mpsc::Receiver<()>);
impl Wakes {
    fn new() -> (Self, studio_core::engine::Wake) {
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        (
            Self(receive),
            std::sync::Arc::new(move || {
                let _ = send.try_send(());
            }),
        )
    }

    fn wait(&self, mut poll: impl FnMut() -> (bool, Option<std::time::Instant>)) {
        use std::{sync::mpsc::RecvTimeoutError, time::Instant};
        let watchdog = Instant::now() + WATCHDOG;
        while let (false, timer) = poll() {
            assert!(
                Instant::now() < watchdog,
                "Connection stopped making progress"
            );
            let until = timer.unwrap_or(watchdog).min(watchdog);
            match self
                .0
                .recv_timeout(until.saturating_duration_since(Instant::now()))
            {
                Ok(()) => {}
                Err(RecvTimeoutError::Timeout) if until < watchdog => {}
                other => panic!("Connection stopped making progress: {other:?}"),
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn reconnect_never_resends_an_admitted_request(drops in prop::collection::vec(any::<bool>(),2..12)) {
        use studio_core::connection::{Owner, State};
        let f = Fixture::new();
        let program = f.root.path().join("connector");
        let log = f.root.path().join("requests");
        // The connector records the operation *before* dropping the connection.
        // No terminal has reached the client at the instant of disconnection.
        script(
            &program,
            r#"#!/bin/sh
echo '{"type":"ready","protocol":1,"progress":2,"versions":{"tomojax":"test","jax":"test"},"capabilities":["describe","record"],"devices":[]}'
while IFS= read -r request; do
 case "$request" in *'"type":"record"'*) echo "$request" >> "$2"; case "$request" in *'"drop":true'*) exit 4;; esac;; esac
done"#,
        );
        let (events, wake) = Wakes::new();
        let mut connection = Owner::new(
            program,
            log.to_string_lossy().into_owned(),
            &["record"],
            wake,
        );
        let wait = |c: &mut Owner, up: bool| {
            events.wait(|| {
                c.poll();
                let reached = if up {
                    matches!(c.state(), State::Connected(_))
                } else {
                    matches!(c.state(), State::Waiting(_))
                };
                assert!(!matches!(c.state(), State::Blocked | State::LoginNeeded), "{}", c.diagnostic());
                (reached, c.next_wake())
            });
        };
        wait(&mut connection, true);
        for (nonce, drop) in drops.iter().copied().chain([true]).enumerate() {
            connection
                .request(
                    serde_json::json!({"type":"record","nonce":nonce,"drop":drop}),
                    None,
                )
                .unwrap();
            if drop {
                wait(&mut connection, false);
                connection.retry_now();
                wait(&mut connection, true);
            }
        }
        connection.close();
        let nonces = fs::read_to_string(log)
            .unwrap()
            .lines()
            .map(|line| {
                serde_json::from_str::<serde_json::Value>(line).unwrap()["command"]["nonce"]
                    .as_u64()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        prop_assert_eq!(nonces, (0..=drops.len() as u64).collect::<Vec<_>>());
    }
}

#[test]
fn the_registry_keeps_each_named_connection_and_its_login_independent() {
    use studio_core::connection::{Registry, State};
    let f = Fixture::new();
    let worker = f.root.path().join("connector");
    let a = f.root.path().join("a").to_string_lossy().into_owned();
    let b = f.root.path().join("b").to_string_lossy().into_owned();
    script(
        &worker,
        r#"#!/bin/sh
case "$3" in --login) touch "$2.login"; exit 0;; esac
echo start >> "$2"
case "$2" in */b) test -f "$2.login" || exit 3;; esac
echo '{"type":"ready","protocol":1,"home":"/","directory":"/","host":"fixture","jobs":"inline","python":"python3","capabilities":["status"]}'
echo '{"type":"executor","state":"gone","detail":"allocation unavailable"}'
cat >/dev/null"#,
    );
    let (events, wake) = Wakes::new();
    let mut registry = Registry::new(worker, &["status"], wake);
    registry.open(&a);
    registry.open(&b);
    let wait = |registry: &mut Registry, b_up: bool| {
        events.wait(|| {
            registry.poll();
            let first = registry.open(&a).state();
            let second = registry.open(&b).state();
            let reached = matches!(first, State::Connected(_))
                && if b_up {
                    matches!(second, State::Connected(_))
                } else {
                    second == State::LoginNeeded
                };
            (reached, registry.next_wake())
        });
    };
    wait(&mut registry, false);
    registry.open(&b).login(Path::new("/unused")).unwrap();
    wait(&mut registry, true);
    registry.remove(&b);
    assert!(matches!(registry.open(&a).state(), State::Connected(_)));
    assert_eq!(fs::read_to_string(a).unwrap(), "start\n");
    assert_eq!(fs::read_to_string(b).unwrap(), "start\nstart\n");
}

#[test]
fn a_connection_whose_python_has_another_tomojax_stops_and_says_which() {
    use studio_core::connection::{Registry, State};
    let f = Fixture::new();
    let worker = f.root.path().join("connector");
    let name = f.root.path().join("older").to_string_lossy().into_owned();
    script(
        &worker,
        r#"#!/bin/sh
echo start >> "$2"
echo '{"type":"ready","protocol":1,"home":"/","directory":"/","host":"fixture","jobs":"slurm","python":"/envs/tomojax-1.0.0rc13/bin/python","capabilities":["status"]}'
echo '{"type":"executor","state":"refused","detail":"This connection'"'"'s TomoJAX is 1.0.0rc13 and Studio'"'"'s is 1.0.0. Environment: /envs/tomojax-1.0.0rc13/bin/python","generation":0}'
trap 'echo "Connection cancelled" >&2; exit 130' TERM
cat >/dev/null"#,
    );
    let (events, wake) = Wakes::new();
    let mut registry = Registry::new(worker, &["status"], wake);
    registry.open(&name);
    events.wait(|| {
        registry.poll();
        let state = registry.open(&name).state();
        (state == State::WrongTomojax, registry.next_wake())
    });
    let owner = registry.open(&name);
    // Studio shows the worker's own words, which name the environment and both versions.
    assert_eq!(
        owner.diagnostic(),
        "This connection's TomoJAX is 1.0.0rc13 and Studio's is 1.0.0. Environment: /envs/tomojax-1.0.0rc13/bin/python"
    );
    assert!(owner.engine().is_none());
    // Nothing retries by itself: the same environment would be refused again.
    assert_eq!(owner.next_wake(), None);
    assert_eq!(fs::read_to_string(&name).unwrap(), "start\n");
}

#[test]
fn terminal_login_can_read_its_foreground_tty_and_restores_echo() {
    use std::{io::Write, process::Stdio};
    let f = Fixture::new();
    fs::write(f.config.join("connections.toml"), "[tty]\nssh=['outer']\n").unwrap();
    script(
        &f.root.path().join("ssh"),
        r#"#!/bin/sh
case " $* " in
*" -G "*) echo 'hostname outer'; exit 0 ;;
*" -O check "*) exit 0 ;;
esac
stty -echo </dev/tty || exit 1
echo ready > "$TTY_READY"
IFS= read -r response </dev/tty && test "$response" = consent
"#,
    );
    let mut ready = events(f.root.path());
    let client = f.command("tty");
    let check = r#"before=$(stty -g); "$DRIVER" --exact driver --nocapture && test "$before" = "$(stty -g)""#;
    let mut shell = Command::new("script");
    if cfg!(target_os = "linux") {
        shell.args(["-q", "-e", "-c", check, "/dev/null"]);
    } else {
        shell.args(["-q", "/dev/null", "sh", "-c", check]);
    }
    shell
        .env("DRIVER", client.get_program())
        .env("TEST_ACTION", "login")
        .env("TTY_READY", f.root.path().join("events"))
        .env_remove("SSH_ASKPASS_REQUIRE");
    shell.envs(client.get_envs().filter_map(|(k, v)| v.map(|v| (k, v))));
    let mut child = shell
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    // BSD script drops the last line typed before its stdin closes.
    assert_eq!(next_line(&mut ready), "ready");
    let mut keyboard = child.stdin.take().unwrap();
    keyboard.write_all(b"consent\n").unwrap();
    let out = child.wait_with_output().unwrap();
    drop(keyboard);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn a_worker_that_cannot_execute_reports_the_remote_cause() {
    let f = Fixture::new();
    fs::write(
        f.config.join("connections.toml"),
        "[remote]\nssh=['outer','inner']\n",
    )
    .unwrap();
    let program = f.root.path().join("worker ' ;");
    for cause in [
        "cannot execute: wrong architecture",
        "noexec",
        "GLIBC_2.38 not found",
    ] {
        script(
            &program,
            &format!("#!/bin/sh\necho '{cause}' >&2\nexit 126\n"),
        );
        let out = f.run("remote");
        assert_eq!(out.status.code(), Some(5));
        assert!(String::from_utf8_lossy(&out.stderr).contains(cause));
    }
}

// The install script runs on the Linux data host and uses GNU `mv -T`.
#[cfg(target_os = "linux")]
#[test]
fn install_publishes_only_a_verified_environment_on_the_first_hop() {
    let f = Fixture::new();
    fs::write(
        f.config.join("connections.toml"),
        "[p]\nssh=['outer','inner']\n",
    )
    .unwrap();
    let version = studio_core::TOMOJAX_VERSION;
    let link = f
        .root
        .path()
        .join(".local/share/tomojax/envs")
        .join(version);
    script(
        &f.root.path().join("uv"),
        r#"#!/bin/sh
set -eu
case "$1" in
    venv) mkdir -p "$4/bin" ;;
    pip)
        test "$2" = install
        test "$3" = --python
        test "$5" = "tomojax[cuda12]==$VERSION"
        test "$REPORT" != offline
        printf '#!/bin/sh\ntest "$*" = "-m tomojax.cli.main --version" && echo "tomojax %s"\n' "$REPORT" > "$4"
        chmod +x "$4"
        ;;
esac
"#,
    );
    let installer = |reported: &str| {
        let mut cmd = f.command("p");
        cmd.env("TEST_ACTION", "install")
            .env("HOME", f.root.path())
            .env("VERSION", version)
            .env("REPORT", reported);
        cmd
    };
    assert_eq!(
        installer("offline").output().unwrap().status.code(),
        Some(5)
    );
    assert!(link.symlink_metadata().is_err());
    let mut first = installer(version).spawn().unwrap();
    let second = installer(version).output().unwrap();
    assert!(first.wait().unwrap().success());
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert!(link.is_symlink());
    let python = link.join("bin/python");
    assert!(
        String::from_utf8_lossy(&second.stdout)
            .contains(&format!("python = \"{}\"", python.display()))
    );
    assert!(!installer("wrong").output().unwrap().status.success());
    assert_eq!(
        Command::new(python)
            .args(["-m", "tomojax.cli.main", "--version"])
            .output()
            .unwrap()
            .stdout,
        format!("tomojax {version}\n").as_bytes()
    );
    assert!(
        !fs::read_to_string(f.root.path().join("argv"))
            .unwrap()
            .contains("inner")
    );
}

// As at Diamond: no uv on the login host's path and a home too small for an environment.
#[cfg(target_os = "linux")]
#[test]
fn install_fetches_uv_into_the_chosen_folder_and_says_when_it_is_full() {
    let f = Fixture::new();
    let big = f.root.path().join("project space");
    fs::write(
        f.config.join("connections.toml"),
        format!("[p]\nssh=['outer']\nenvs={:?}\n", big.to_str().unwrap()),
    )
    .unwrap();
    let version = studio_core::TOMOJAX_VERSION;
    // python3 makes a venv whose pip installs a uv that fakes TomoJAX's install.
    script(
        &f.root.path().join("python3"),
        r#"#!/bin/sh
set -eu
test "$1 $2" = "-m venv"
mkdir -p "$3/bin"
cat > "$3/bin/python" <<'PY'
#!/bin/sh
set -eu
here=$(dirname "$0")
test "$1 $2 $3" = "-m pip install"
cat > "$here/uv" <<'UV'
#!/bin/sh
set -eu
case "$UV_CACHE_DIR" in "$EXPECT_BASE"/*) ;; *) echo "cache outside $EXPECT_BASE: $UV_CACHE_DIR" >&2; exit 1 ;; esac
case "$1" in
    venv) mkdir -p "$4/bin" ;;
    pip)
        if [ "$REPORT" = full ]; then echo "error: failed to write: Disk quota exceeded (os error 122)" >&2; exit 2; fi
        printf '#!/bin/sh\necho "tomojax %s"\n' "$REPORT" > "$4"
        chmod +x "$4"
        ;;
esac
UV
chmod +x "$here/uv"
PY
chmod +x "$3/bin/python"
"#,
    );
    let installer = |reported: &str| {
        let mut cmd = f.command("p");
        cmd.env("TEST_ACTION", "install")
            .env("HOME", f.root.path())
            .env("EXPECT_BASE", &big)
            .env("REPORT", reported);
        cmd
    };
    let full = installer("full").output().unwrap();
    let said = String::from_utf8_lossy(&full.stderr);
    assert_eq!(full.status.code(), Some(5), "{said}");
    assert!(
        said.contains("has run out of room") && said.contains("7 GB"),
        "{said}"
    );
    let done = installer(version).output().unwrap();
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    let python = big.join(version).join("bin/python");
    assert!(
        String::from_utf8_lossy(&done.stdout)
            .contains(&format!("python = \"{}\"", python.display()))
    );
    // Nothing went to the small home folder.
    assert!(!f.root.path().join(".local/share/tomojax").exists());
    assert!(big.join(".uv/bin/uv").is_file());
}

#[test]
fn discover_fixture() {
    if std::env::var_os("TEST_DISCOVERY").is_none() {
        return;
    }
    let python = std::env::var("TEST_INTERPRETER").ok();
    match studio_core::connection::inspect_host(python.as_deref(), &[]) {
        Ok(report) => println!("REPORT {}", serde_json::to_string(&report).unwrap()),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(5);
        }
    }
}

#[test]
fn discovery_checks_the_remote_environment_and_scheduler_entitlements() {
    use std::os::unix::fs::symlink;
    let f = Fixture::new();
    let dir = f.root.path();
    let version = studio_core::TOMOJAX_VERSION;
    let py = dir.join("python3");
    script(
        &py,
        &format!(
            r#"#!/bin/sh
printf '{{"python":"%s","version":"{version}"}}\n' "$0"
"#
        ),
    );
    script(&dir.join("nvidia-smi"), "#!/bin/sh\necho 'GPU 0: Test GPU'");
    let inspect = || {
        let result = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "discover_fixture", "--nocapture"])
            .env("TEST_DISCOVERY", "1")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .env("PATH", format!("{}:/usr/bin:/bin", dir.display()))
            .env("TEST_INTERPRETER", &py)
            .env("HOME", dir)
            .env("FAKE_SLURM", dir)
            .output()
            .unwrap();
        if !result.status.success() {
            return Err(String::from_utf8_lossy(&result.stderr).into_owned());
        }
        let out = String::from_utf8(result.stdout).unwrap();
        let line = out.lines().find_map(|l| l.strip_prefix("REPORT ")).unwrap();
        Ok(serde_json::from_str::<studio_core::connection::Discovery>(line).unwrap())
    };
    let workstation = inspect().unwrap();
    assert_eq!(workstation.matching_python(), py.to_str());
    assert!(!workstation.site.devices.is_empty() && workstation.site.partitions.is_none());
    let host = serde_json::from_value(serde_json::json!({"ssh":["lab"]})).unwrap();
    let profile = workstation.configure(host).unwrap();
    assert_eq!(profile.results.as_deref(), dir.to_str());
    for bin in ["sinfo", "sbatch", "scontrol"] {
        symlink(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../tomojax-jobs/tests/slurm/fake-slurm"),
            dir.join(bin),
        )
        .unwrap();
    }
    fs::write(
        dir.join("partitions"),
        "closed|down|gpu:4\nshared*|up|(null)|64|131072|02:00:00|00:20:00\nshared*|up|gpu:a100:8(S:0-1)|16|32768|02:00:00|00:20:00\nsecret|up|(null)\n",
    )
    .unwrap();
    fs::write(dir.join("allow-shared-cpu"), "").unwrap();
    assert!(
        inspect()
            .unwrap()
            .site
            .partitions
            .unwrap()
            .iter()
            .all(|p| p.name == "shared" && p.cpu && !p.gpu)
    );
    fs::write(dir.join("allow-shared-gpu"), "").unwrap();
    fs::write(
        dir.join("partition-details"),
        "PartitionName=shared DefMemPerCPU=2048 MaxMemPerNode=65536",
    )
    .unwrap();
    let cluster = inspect().unwrap();
    let site = &cluster.site;
    let request =
        |value| serde_json::from_value::<studio_core::resources::Resources>(value).unwrap();
    let defaults = site.resolve(&[], &Default::default()).unwrap();
    assert_eq!(
        serde_json::to_value(defaults).unwrap(),
        serde_json::json!({"partition":"shared","gpus":0,"cores":1,"memory_mib":2048,"time_minutes":20})
    );
    for (r, reason) in [
        (
            serde_json::json!({"partition":"secret"}),
            "cannot use partition secret",
        ),
        (serde_json::json!({"gpus":9}), "at most 8 GPUs"),
        (
            serde_json::json!({"time_minutes":121}),
            "time limit of 2 hours. This job asks for 2 hours 1 minute.",
        ),
        (serde_json::json!({"memory_mib":65537}), "allows 64 GB"),
        (serde_json::json!({"gpus":2,"cores":32}), "No node"),
        (serde_json::json!({"cores":0}), "at least one"),
        (
            serde_json::json!({"additional":["-p","shared"]}),
            "--partition=shared sets the partition, which has its own choice.",
        ),
    ] {
        assert!(
            site.resolve(&[], &request(r))
                .unwrap_err()
                .to_string()
                .contains(reason),
            "{reason}"
        );
    }
    assert!(
        workstation
            .site
            .resolve(&[], &request(serde_json::json!({"device":"missing"})))
            .is_err()
    );
    assert!(
        workstation
            .site
            .resolve(&[], &request(serde_json::json!({"gpus":1})))
            .is_err()
    );
    let legacy = studio_core::resources::Resources::parse_additional(
        "-pshared -c4 --mem-per-cpu=2G --gres=gpu:a100:2 -t0:30:00 --account=tomography",
    )
    .unwrap();
    let resolved = site
        .resolve(
            &legacy,
            &request(serde_json::json!({"cores":8,"time_minutes":10})),
        )
        .unwrap();
    assert_eq!(resolved.gpus, Some(2));
    assert_eq!(resolved.gpu_type.as_deref(), Some("a100"));
    assert_eq!(resolved.memory_mib, Some(16384));
    assert_eq!(
        resolved
            .arguments()
            .iter()
            .filter(|a| a.starts_with("--gres"))
            .collect::<Vec<_>>(),
        ["--gres=gpu:a100:2"]
    );
    let cpu = site
        .resolve(&legacy, &request(serde_json::json!({"gpus":0})))
        .unwrap();
    assert_eq!(cpu.gpus, Some(0));
    assert_eq!(cpu.gpu_type, None);
    assert!(!cpu.arguments().iter().any(|a| a.starts_with("--gres")));
    let custom = studio_core::resources::Resources::parse_additional(
        "srun -u -pshared --gres=license:1,gpu:a100:2 -- env SITE=lab",
    )
    .unwrap();
    let session = studio_core::resources::SessionLauncher::parse(&custom);
    for (count, expected) in [(0, "--gres=license:1"), (1, "--gres=license:1,gpu:a100:1")] {
        let allocation = site
            .resolve(
                &session.resource_options,
                &request(serde_json::json!({"gpus":count})),
            )
            .unwrap();
        let argv = session.command(&allocation);
        assert_eq!(&argv[argv.len() - 4..], ["-u", "--", "env", "SITE=lab"]);
        assert_eq!(
            argv.iter()
                .filter(|a| a.starts_with("--gres="))
                .collect::<Vec<_>>(),
            [expected]
        );
    }
    let configured = cluster.configure(profile).unwrap();
    let fields = serde_json::to_value(configured).unwrap();
    assert_eq!(fields["jobs"], "slurm");
    assert!(fields["session"].is_null() && fields["sbatch"].is_null());
    assert_eq!(fields["site"]["partitions"][0]["nodes"][1]["gpus"], 8);
    fs::write(dir.join("offline"), "").unwrap();
    assert!(inspect().unwrap_err().contains("controller offline"));
}

#[test]
fn keyboard_interactive_challenges_reach_the_askpass_helper_on_each_hop() {
    let f = Fixture::new();
    let root = f.root.path();
    fs::write(
        f.config.join("connections.toml"),
        "[p]\nssh=['gateway','data']\n",
    )
    .unwrap();
    script(
        &root.join("ssh"),
        r#"#!/bin/sh
case "$1" in -G) echo "hostname $3"; exit;; esac
case "$*" in *' -O check '*) exit;; esac
if [ "$4" = BatchMode=yes ]; then
    echo 'Permission denied (keyboard-interactive).' >&2
    exit 255
fi
while [ "$1" != -- ]; do shift; done
host=$2
test "$SSH_ASKPASS_REQUIRE" = force || exit 1
test "$("$SSH_ASKPASS" "$host password:")" = fixture-password || exit 1
test "$("$SSH_ASKPASS" "$host verification code:")" = fixture-code || exit 1
"#,
    );
    script(
        &root.join("ask"),
        r#"#!/bin/sh
echo "$1" >> "$QUESTIONS"
case "$1" in *password:) echo fixture-password;; *code:) echo fixture-code;; *) exit 1;; esac
"#,
    );
    let out = f
        .command("p")
        .env("TEST_ACTION", "login")
        .env("TEST_ASKPASS", root.join("ask"))
        .env("QUESTIONS", root.join("questions"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        fs::read_to_string(root.join("questions")).unwrap(),
        "gateway password:\ngateway verification code:\ndata password:\ndata verification code:\n"
    );
    let log = String::from_utf8(out.stderr).unwrap();
    assert!(!log.contains("fixture-password") && !log.contains("fixture-code"));
}
