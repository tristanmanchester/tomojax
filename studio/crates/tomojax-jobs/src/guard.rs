//! A numerical child stops with the process that owns it. Linux asks the kernel with a
//! parent-death signal before exec. macOS has none, so there the child runs under
//! `tomojax-worker guard`, which watches its owner and stops the child's process group.
use std::{ffi::OsStr, io, process::Command};

/// The command that runs `program` as a numerical child of this `tomojax-worker`.
/// Start it in a new process group; signalling the group reaches the program.
pub fn command(program: impl AsRef<OsStr>) -> io::Result<Command> {
    #[cfg(target_os = "macos")]
    {
        let mut command = Command::new(worker()?);
        command.arg("guard").arg(program);
        Ok(command)
    }
    #[cfg(not(target_os = "macos"))]
    Ok(Command::new(program))
}

/// This executable when it is the worker, otherwise the worker beside it: Cargo puts
/// test executables in `deps/` under the directory that holds `tomojax-worker`.
#[cfg(target_os = "macos")]
fn worker() -> io::Result<std::path::PathBuf> {
    let current = std::env::current_exe()?;
    if current
        .file_name()
        .is_some_and(|name| name == "tomojax-worker")
    {
        return Ok(current);
    }
    let parent = current
        .parent()
        .ok_or_else(|| io::Error::other("the running executable has no directory"))?;
    let parent = if parent.ends_with("deps") {
        parent.parent().unwrap_or(parent)
    } else {
        parent
    };
    Ok(parent.join("tomojax-worker"))
}

/// `tomojax-worker guard PROGRAM [ARGS...]`: run PROGRAM in this process group and
/// SIGKILL the group when this process's parent exits. Returns PROGRAM's exit status.
#[cfg(target_os = "macos")]
pub fn run(mut args: impl Iterator<Item = std::ffi::OsString>) -> io::Result<i32> {
    use std::os::{fd::AsRawFd, unix::process::ExitStatusExt};
    // SAFETY: getppid has no preconditions.
    let owner = unsafe { libc::getppid() };
    let program = args
        .next()
        .ok_or_else(|| io::Error::other("guard needs a program to run"))?;
    let mut child = Command::new(program).args(args).spawn()?;
    // The child holds the owner's pipes. Keep no copy, so the owner sees them close
    // when the child exits.
    let null = std::fs::File::options()
        .read(true)
        .write(true)
        .open("/dev/null")?;
    // SAFETY: kqueue, kevent, dup2 and kill receive valid descriptors and pointers to
    // local events; the group is this process's own.
    unsafe {
        for fd in 0..3 {
            libc::dup2(null.as_raw_fd(), fd);
        }
        let queue = libc::kqueue();
        if queue < 0 {
            return Err(io::Error::last_os_error());
        }
        let watch = |pid: libc::pid_t| {
            let mut event: libc::kevent = std::mem::zeroed();
            event.ident = pid as libc::uintptr_t;
            event.filter = libc::EVFILT_PROC;
            event.flags = libc::EV_ADD | libc::EV_ONESHOT;
            event.fflags = libc::NOTE_EXIT;
            libc::kevent(queue, &event, 1, std::ptr::null_mut(), 0, std::ptr::null()) == 0
                || io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        };
        // An owner that already exited makes its registration fail with ESRCH;
        // the parent ID check below covers that case.
        if !watch(child.id() as libc::pid_t) || !watch(owner) {
            return Err(io::Error::last_os_error());
        }
        loop {
            if libc::getppid() != owner {
                libc::kill(0, libc::SIGKILL);
            }
            let mut fired: libc::kevent = std::mem::zeroed();
            let n = libc::kevent(queue, std::ptr::null(), 0, &mut fired, 1, std::ptr::null());
            if n < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                return Err(io::Error::last_os_error());
            }
            if n > 0 && fired.ident == child.id() as libc::uintptr_t {
                break;
            }
        }
    }
    let status = child.wait()?;
    Ok(status
        .code()
        .unwrap_or_else(|| 128 + status.signal().unwrap_or(0)))
}
