//! An SSH session runs the same executable as its client, addressed by its digest.
use super::{
    Failure, Profile,
    command::{Route, STARTUP, quote, run_probe},
    diagnostics::Stage,
};
use flate2::{Compression, write::GzEncoder};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Seek, copy};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Return the executable on the last hop, publishing it there on a cache miss.
/// A data host on another platform, such as Linux for a macOS laptop, gets the
/// worker built for it from [`foreign_worker`].
pub fn worker_path(profile: &Profile, binary: &Path) -> Result<String, Failure> {
    let Some(route) = Route::resolve(profile)? else {
        return Ok(binary.canonicalize()?.to_string_lossy().into());
    };
    let host = profile
        .hops()
        .last()
        .map(String::as_str)
        .unwrap_or("this computer");
    let run = |command: String, input: Stdio, timeout: Duration| {
        let depth = profile.hops().len();
        let output = run_probe(
            &mut route.command(depth, command, true),
            timeout,
            Stage::Ssh(STARTUP),
            false,
            input,
        )
        .map_err(|e| route.classify(e, depth))?;
        if output.code == Some(255) {
            return Err(route.classify(Failure::ssh(output.err.trim()), depth));
        }
        if !output.success {
            return Err(Failure::blocked(output.err));
        }
        Ok(output.out)
    };
    let present =
        |hash: &str| format!("if test -x '.cache/tomojax/worker-{hash}'; then echo present; fi");
    let native = sha256(binary)?;
    let probe = run(
        format!("cd \"$HOME\" && uname -sm && {}", present(&native)),
        Stdio::null(),
        STARTUP,
    )
    .map_err(|e| {
        e.at(
            "Checking the operating system",
            host,
            "Check that you can log in there with SSH.",
        )
    })?;
    let mut lines = probe.lines();
    let platform = Platform::data_host(lines.next().unwrap_or_default(), host)?;
    let (binary, hash) = if platform == Platform::native() {
        if lines.next() == Some("present") {
            return Ok(format!(".cache/tomojax/worker-{native}"));
        }
        (binary.to_path_buf(), native)
    } else {
        let worker = foreign_worker(&platform.arch, binary)
            .map_err(|e| no_worker(e, host, &platform.arch))?;
        let hash = sha256(&worker)?;
        let existing = run(
            format!("cd \"$HOME\" && {}", present(&hash)),
            Stdio::null(),
            STARTUP,
        )
        .map_err(|e| {
            e.at(
                "Checking for Studio's helper program",
                host,
                "Check that you can write to your home folder there.",
            )
        })?;
        if existing.trim() == "present" {
            return Ok(format!(".cache/tomojax/worker-{hash}"));
        }
        (worker, hash)
    };
    let path = format!(".cache/tomojax/worker-{hash}");
    let mut file = File::open(&binary)?;
    let mut gzip = GzEncoder::new(tempfile::tempfile()?, Compression::fast());
    copy(&mut file, &mut gzip)?;
    let mut compressed = gzip.finish()?;
    compressed.rewind()?;
    let script = format!(
        r#"set -eu
cd "$HOME"
umask 077
mkdir -p .cache/tomojax
part=$(mktemp .cache/tomojax/.worker-XXXXXXXXXX)
trap 'rm -f -- "$part"' EXIT
gzip -dc > "$part"
printf '%s  %s\n' '{hash}' "$part" | sha256sum --check --status
chmod 700 "$part"
ln -T -- "$part" '{path}' || {{ test -x '{path}' && printf '%s  %s\n' '{hash}' '{path}' | sha256sum --check --status; }}
"#
    );
    run(script, compressed.into(), Duration::from_secs(300)).map_err(|e| {
        e.couldnt(
            &format!("copy its helper program to {host}"),
            &format!(
                "Free space in ~/.cache/tomojax on {host}, or make it writable, then try again."
            ),
        )
    })?;
    Ok(path)
}

/// Studio couldn't get its helper program for `arch`, and what to do about it.
fn no_worker(error: Failure, host: &str, arch: &str) -> Failure {
    error.at(
        "Getting Studio's helper program for Linux",
        host,
        &format!(
            "Check that this computer can reach the package index, or put tomojax-worker-linux-{arch} beside tomojax-worker."
        ),
    )
}

fn sha256(path: &Path) -> Result<String, Failure> {
    let mut hash = Sha256::new();
    copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// An operating system and CPU as `uname -sm` reports them, with Arm64 spelled one way.
#[derive(Debug, PartialEq, Eq)]
struct Platform {
    os: String,
    arch: String,
}
impl Platform {
    fn parse(uname: &str) -> Option<Self> {
        let (os, arch) = uname.split_once(' ')?;
        let arch = match arch.trim() {
            "arm64" => "aarch64",
            other => other,
        };
        Some(Self {
            os: os.to_ascii_lowercase(),
            arch: arch.to_owned(),
        })
    }
    fn data_host(uname: &str, host: &str) -> Result<Self, Failure> {
        Self::parse(uname).filter(|p| p.os == "linux" && matches!(p.arch.as_str(), "x86_64" | "aarch64")).ok_or_else(|| Failure::blocked(format!(
            "Studio can't run on {host}: it runs {}. Connect to a computer running Linux on x86-64 or Arm64.", system_words(uname)
        )))
    }
    fn native() -> Self {
        let os = match std::env::consts::OS {
            "macos" => "darwin",
            other => other,
        };
        Self {
            os: os.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
        }
    }
}

/// The Linux worker for a data host whose platform differs from this computer's.
/// Studio looks for `tomojax-worker-linux-ARCH` beside its own worker, then in its
/// cache, and otherwise extracts it from the `tomojax-studio` manylinux wheel of the
/// same version on the package index, checking the index's SHA-256 digest.
/// `TOMOJAX_WORKER_INDEX` names another simple-API index, such as a mirror.
fn foreign_worker(arch: &str, binary: &Path) -> Result<PathBuf, Failure> {
    let name = format!("tomojax-worker-linux-{arch}");
    let beside = binary.with_file_name(&name);
    if beside.is_file() {
        return Ok(beside);
    }
    let version = crate::TOMOJAX_VERSION;
    let cache = cache_dir()?.join("workers").join(version);
    let cached = cache.join(&name);
    if cached.is_file() {
        return Ok(cached);
    }
    fs::create_dir_all(&cache)?;
    let wheel = format!("tomojax_studio-{version}-py3-none-manylinux_2_28_{arch}.whl");
    let index = std::env::var("TOMOJAX_WORKER_INDEX")
        .unwrap_or_else(|_| "https://pypi.org/simple".to_owned());
    let listing = tempfile::NamedTempFile::new_in(&cache)?;
    fetch(
        Command::new("curl")
            .args([
                "-fsSL",
                "-H",
                "Accept: application/vnd.pypi.simple.v1+json",
                "-o",
            ])
            .arg(listing.path())
            .arg(format!("{}/tomojax-studio/", index.trim_end_matches('/'))),
        Duration::from_secs(60),
    )?;
    let listing = fs::read_to_string(listing.path())?;
    let listing: serde_json::Value = serde_json::from_str(&listing).map_err(|e| {
        Failure::blocked(format!("Could not read the package index at {index}: {e}"))
    })?;
    let file = listing["files"]
        .as_array()
        .and_then(|files| files.iter().find(|f| f["filename"] == wheel.as_str()))
        .ok_or_else(|| {
            Failure::blocked(format!(
                "{index} has no {wheel}. Put a Linux {arch} tomojax-worker built from this version at {}.",
                beside.display()
            ))
        })?;
    let (Some(url), Some(digest)) = (file["url"].as_str(), file["hashes"]["sha256"].as_str())
    else {
        return Err(Failure::blocked(format!(
            "{index} lists {wheel} without a SHA-256 digest"
        )));
    };
    let download = tempfile::NamedTempFile::new_in(&cache)?;
    fetch(
        Command::new("curl")
            .args(["-fsSL", "-o"])
            .arg(download.path())
            .arg(url),
        Duration::from_secs(600),
    )?;
    if sha256(download.path())? != digest {
        return Err(Failure::blocked(format!(
            "{wheel} does not match its index digest"
        )));
    }
    let unpacked = tempfile::tempdir_in(&cache)?;
    let member = format!("tomojax_studio-{version}.data/scripts/tomojax-worker");
    fetch(
        Command::new("unzip")
            .args(["-q", "-j"])
            .arg(download.path())
            .arg(&member)
            .arg("-d")
            .arg(unpacked.path()),
        Duration::from_secs(60),
    )?;
    let worker = unpacked.path().join("tomojax-worker");
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o755))?;
    fs::rename(&worker, &cached)?;
    Ok(cached)
}

fn fetch(command: &mut Command, timeout: Duration) -> Result<(), Failure> {
    let program = command.get_program().to_string_lossy().into_owned();
    let output = run_probe(command, timeout, Stage::Local, false, Stdio::null())?;
    if output.success {
        Ok(())
    } else {
        Err(Failure::blocked(format!(
            "{program} failed: {}",
            output.err
        )))
    }
}

fn cache_dir() -> Result<PathBuf, Failure> {
    let home = || std::env::var_os("HOME").map(PathBuf::from);
    let base = if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library/Caches"))
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| home().map(|h| h.join(".cache")))
    };
    base.map(|b| b.join("tomojax")).ok_or_else(|| {
        Failure::blocked("Studio has no cache folder on this computer for its helper program")
    })
}

/// Install on the login host, where uv can reach the package index, in `envs` (home by
/// default). Everything the install writes (environment, uv's cache, a downloaded Python)
/// stays there, so a small home quota only matters when the environments live in home. The
/// interpreter path printed here must also be visible to the compute nodes.
pub(super) fn install(
    route: Option<&Route<'_>>,
    gpu: bool,
    envs: Option<&str>,
) -> Result<String, Failure> {
    let script = install_script(gpu, envs);
    let mut command = if let Some(route) = route {
        route.command(1, script, true)
    } else {
        let mut command = std::process::Command::new("sh");
        command.args(["-c", &script]);
        command
    };
    let result = super::command::probe_with_progress(
        &mut command,
        Duration::from_secs(1800),
        if route.is_some() {
            Stage::Ssh(STARTUP)
        } else {
            Stage::Local
        },
        false,
        Stdio::null(),
        true,
    )?;
    if result.success {
        Ok(result.out)
    } else if result.code == Some(255)
        && let Some(route) = route
    {
        Err(route.classify(Failure::ssh(&result.err), 1))
    } else {
        let mut lines = result.err.lines().rev();
        let summary = lines
            .next()
            .unwrap_or("The installer stopped without saying why.");
        // The remote's own diagnostic comes before the installer's advice.
        let remote = lines.next().filter(|line| !line.ends_with('…'));
        Err(Failure::blocked(remote.map_or_else(
            || summary.to_owned(),
            |line| format!("{} {summary}", super::sentence(line)),
        )))
    }
}

/// The shell script that installs this release of TomoJAX, with its GPU libraries when
/// `gpu`, in `envs` on the host it runs on, and prints the interpreter's path.
fn install_script(gpu: bool, envs: Option<&str>) -> String {
    let base = match envs.map(str::trim).filter(|e| !e.is_empty()) {
        Some(dir) if dir == "~" || dir.starts_with("~/") => {
            format!("\"$HOME\"{}", quote(&dir[1..]))
        }
        Some(dir) => quote(dir),
        None => "\"$HOME/.local/share/tomojax/envs\"".into(),
    };
    let script = format!(
        r#"set -eu
version='{version}'
base={base}
mkdir -p -- "$base" || {{ echo "Could not create the install folder $base. Choose a folder you can write to." >&2; exit 1; }}
export UV_CACHE_DIR="$base/.cache/uv" UV_PYTHON_INSTALL_DIR="$base/.python"
full() {{
    case "$1" in
        *"Disk quota exceeded"*|*"No space left"*)
            echo "The install folder $base has run out of room: TomoJAX with its GPU libraries needs about 7 GB. Choose a folder with more space, such as one under your project, or an existing Python environment." >&2
            exit 1 ;;
    esac
}}
# uv may be on the path, behind an environment module, or fetched into the install folder.
uv=$(command -v uv || true)
if [ -z "$uv" ] && [ -f /etc/profile.d/modules.sh ]; then
    . /etc/profile.d/modules.sh >/dev/null 2>&1 || true
    module load uv >/dev/null 2>&1 && uv=$(command -v uv || true)
fi
if [ -z "$uv" ] && [ -x "$base/.uv/bin/uv" ]; then uv="$base/.uv/bin/uv"; fi
if [ -z "$uv" ] && command -v python3 >/dev/null; then
    echo "Fetching uv, which installs TomoJAX…" >&2
    if log=$(python3 -m venv "$base/.uv" 2>&1 && "$base/.uv/bin/python" -m pip install --quiet --disable-pip-version-check uv 2>&1); then
        uv="$base/.uv/bin/uv"
    else
        full "$log"
        rm -rf -- "$base/.uv"
    fi
fi
[ -n "$uv" ] || {{ echo "The computer you log in to has no uv, the tool that installs TomoJAX, and Studio could not fetch it. Load it (some sites provide 'module load uv'), ask your site for it, or choose an existing Python environment." >&2; exit 1; }}
envdir=$(mktemp -d "$base/$version-XXXXXXXXXX")
trap 'rm -rf -- "$envdir"' EXIT
echo "Creating the Python environment…" >&2
log=$("$uv" venv --python '>=3.12,<3.15' "$envdir" 2>&1) || {{
    full "$log"
    echo "$log" >&2
    echo "Could not create a Python environment. Check that the computer you log in to has Python 3.12 or later or can download it, or choose an existing environment." >&2
    exit 1
}}
echo "Installing TomoJAX $version from the package index…" >&2
log=$("$uv" pip install --python "$envdir/bin/python" "tomojax{extra}==$version" 2>&1) || {{
    full "$log"
    echo "$log" | tail -n 5 >&2
    echo "Check that the computer you log in to can reach its Python package index, or choose an existing environment." >&2
    exit 1
}}
echo "Checking the installed version…" >&2
actual=$("$envdir/bin/python" -m tomojax.cli.main --version)
if [ "$actual" != "tomojax $version" ]; then
    echo "Installed $actual, but Studio needs tomojax $version" >&2
    exit 1
fi
ln -s -- "$envdir" "$envdir/.publish"
# A signal after rename must never remove the published environment.
trap - EXIT
mv -Tf -- "$envdir/.publish" "$base/$version{suffix}"
printf '%s\n' "$base/$version{suffix}/bin/python"
"#,
        version = crate::TOMOJAX_VERSION,
        base = base,
        suffix = if gpu { "" } else { "-cpu" },
        extra = if gpu { "[cuda12]" } else { "" }
    );
    script
}

#[cfg(test)]
#[path = "deploy_tests.rs"]
mod tests;

/// A system as `uname -sm` reports it, in words: "Darwin arm64" is "macOS (Darwin arm64)".
fn system_words(uname: &str) -> String {
    let name = match uname.split_whitespace().next().unwrap_or_default() {
        "Darwin" => "macOS",
        "Linux" => "Linux",
        other
            if other.starts_with("MINGW")
                || other.starts_with("CYGWIN")
                || other.starts_with("MSYS") =>
        {
            "Windows"
        }
        _ => return format!("a system that reports itself as {}", uname.trim()),
    };
    format!("{name} ({})", uname.trim())
}
