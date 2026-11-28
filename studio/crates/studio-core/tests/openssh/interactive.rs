//! A real OpenSSH password gateway forwards the local SSH client to a
//! libssh data host. Linux sshd has no keyboard-interactive provider without PAM.
use super::*;

struct Peer(Child);
impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn through_gateway(server: &Server, worker: &Path) {
    let Ok(flags) = Command::new("pkg-config")
        .args(["--cflags", "--libs", "libssh"])
        .output()
    else {
        eprintln!("Skipping SSH keyboard-interactive peer: pkg-config unavailable");
        return;
    };
    if !flags.status.success() {
        eprintln!("Skipping SSH keyboard-interactive peer: libssh development files unavailable");
        return;
    }
    let root = server.f.root.path();
    let bin = root.join("keyboard-interactive-peer");
    success(
        Command::new("cc")
            .arg("-o")
            .arg(&bin)
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/openssh/interactive.c"))
            .args(String::from_utf8(flags.stdout).unwrap().split_whitespace())
            .output()
            .unwrap(),
    );
    let mut peer = Peer(
        Command::new(bin)
            .arg(root.join("host"))
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let port: u16 = next_line(&mut BufReader::new(peer.0.stdout.take().unwrap()))
        .parse()
        .unwrap();

    let config = root.join("client.conf");
    let existing = fs::read_to_string(&config)
        .unwrap()
        .replace("Host outer inner\n", "Host outer inner front\n");
    let client = format!(
        "Host instrument
 HostName 127.0.0.1
 Port {port}
 HostKeyAlias instrument-otp
 UserKnownHostsFile '{base}/known'
 GlobalKnownHostsFile /dev/null
 PreferredAuthentications keyboard-interactive
Host front
 HostKeyAlias gateway-otp
 ControlPath '{base}/otp-gateway'
{existing}",
        base = root.display()
    );
    fs::write(config, client).unwrap();
    use std::io::Write;
    writeln!(
        fs::OpenOptions::new()
            .append(true)
            .open(server.f.config.join("connections.toml"))
            .unwrap(),
        "[otp]\nssh=['front','instrument']"
    )
    .unwrap();
    let result = server
        .f
        .command("otp")
        .env("TEST_STUDIO_LOGIN", "otp")
        .env("TEST_RELAY_WORKER", worker)
        .output()
        .unwrap();
    // Stop just this additional gateway when the test ends. The data-host
    // master also exits when the peer goes away.
    let _ = Command::new(&server.bin)
        .args(["-O", "exit", "front"])
        .output();
    success(result);
    eprintln!(
        "OpenSSH gateway and keyboard-interactive data-host prompts passed, including token retry"
    );
}
