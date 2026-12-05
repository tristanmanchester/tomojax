//! Filesystem operations on the machine that owns the acquisition.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail, ensure};
use rustix::fs::{Access, CWD, RenameFlags, access, renameat_with};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::metadata;

pub fn resolve(path: &str) -> Result<PathBuf> {
    let path = Path::new(path);
    if let Ok(tail) = path.strip_prefix("~") {
        Ok(
            PathBuf::from(std::env::var_os("HOME").context("home directory unavailable")?)
                .join(tail),
        )
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

fn signature(path: &Path) -> Result<bool> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    // An HDF5 user block may precede the superblock at any power of two from 512.
    let mut offset: u64 = 0;
    let mut bytes = [0; 8];
    while offset + 8 <= size {
        file.read_exact_at(&mut bytes, offset)?;
        if bytes == *b"\x89HDF\r\n\x1a\n" {
            return Ok(true);
        }
        offset = (offset * 2).max(512);
    }
    Ok(false)
}

pub fn list(path: &Path, after: Option<&str>, limit: usize) -> Result<Value> {
    ensure!(
        (1..=4096).contains(&limit),
        "list limit must be between 1 and 4096"
    );
    let path = path.canonicalize()?;
    let directory = path.is_dir();
    let mut names = BTreeSet::new();
    if directory {
        for entry in fs::read_dir(&path)? {
            let name = entry?
                .file_name()
                .into_string()
                .map_err(|_| anyhow::anyhow!("filename is not UTF-8"))?;
            if after.is_none_or(|cursor| name.as_str() > cursor) {
                names.insert(name);
                if names.len() > limit + 1 {
                    names.pop_last();
                }
            }
        }
    } else if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && after.is_none_or(|cursor| name > cursor)
    {
        names.insert(name.to_owned());
    }
    let next = if names.len() > limit {
        names.pop_last();
        names.last().cloned()
    } else {
        None
    };
    let mut entries = Vec::with_capacity(names.len());
    for name in names {
        let child = if directory {
            path.join(&name)
        } else {
            path.clone()
        };
        let meta = child.symlink_metadata()?;
        let kind = if meta.is_dir() {
            "directory"
        } else if meta.is_file() {
            "file"
        } else if meta.is_symlink() {
            "symlink"
        } else {
            "other"
        };
        entries.push(json!({"name":name,"kind":kind,"size":meta.len(),"modified": meta.modified()?.duration_since(UNIX_EPOCH)?.as_secs_f64(), "hdf5":meta.is_file() && signature(&child).unwrap_or(false)}));
    }
    Ok(
        json!({"type":"list","directory":directory,"path":path,"writable":access(&path, Access::WRITE_OK).is_ok(),"entries":entries,"after":next}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub path: String,
    pub name: String,
    pub artifact: Option<String>,
}

#[derive(Deserialize)]
pub struct Copy {
    pub sources: Vec<Source>,
    #[serde(default)]
    pub documents: BTreeMap<String, Value>,
    pub destination: String,
}

fn relative(name: &str) -> Result<&Path> {
    let path = Path::new(name);
    ensure!(
        !name.is_empty() && path.components().all(|p| matches!(p, Component::Normal(_))),
        "invalid relative destination: {name}"
    );
    Ok(path)
}

pub fn copy(
    request: &Copy,
    canceled: &AtomicBool,
    mut progress: impl FnMut(u64, Option<u64>),
) -> Result<Value> {
    ensure!(
        !request.sources.is_empty() || !request.documents.is_empty(),
        "copy requires a source or document"
    );
    let dest = resolve(&request.destination)?;
    let parent = dest
        .parent()
        .context("destination has no parent")?
        .canonicalize()?;
    let destination = parent.join(dest.file_name().context("missing destination name")?);
    ensure!(!destination.try_exists()?, "destination already exists");
    let mut total = Some(0_u64);
    for source in &request.sources {
        let path = resolve(&source.path)?.canonicalize()?;
        let meta = path.metadata()?;
        total = total
            .filter(|_| meta.is_file())
            .and_then(|n| n.checked_add(meta.len()));
        ensure!(
            !destination.starts_with(&path),
            "choose a destination outside the source"
        );
    }
    let stage = tempfile::Builder::new()
        .prefix(".tomojax-copy-")
        .tempdir_in(&parent)?;
    let mut bytes = 0;
    progress(0, total);
    let check = || {
        ensure!(!canceled.load(Ordering::Acquire), "canceled");
        Ok(())
    };
    for source in &request.sources {
        let mut pending = vec![(
            resolve(&source.path)?,
            stage.path().join(relative(&source.name)?),
        )];
        while let Some((from, to)) = pending.pop() {
            check()?;
            fs::create_dir_all(to.parent().context("missing parent")?)?;
            let meta = from.symlink_metadata()?;
            if meta.is_dir() {
                fs::create_dir(&to)?;
                for entry in fs::read_dir(from)? {
                    let entry = entry?;
                    pending.push((entry.path(), to.join(entry.file_name())));
                }
            } else if meta.is_file() {
                if signature(&from)?
                    && metadata::reads_other_files(&from).map_err(anyhow::Error::msg)?
                {
                    bail!(
                        "{} reads data from other files, so it can't be copied. Import it without copying.",
                        from.display()
                    );
                }
                let mut input = File::open(from)?;
                let mut output = File::create_new(to)?;
                let mut buffer = vec![0; 1 << 20];
                loop {
                    check()?;
                    let n = input.read(&mut buffer)?;
                    if n == 0 {
                        break;
                    }
                    output.write_all(&buffer[..n])?;
                    bytes += n as u64;
                    progress(bytes, total);
                }
                output.sync_all()?;
            } else {
                bail!("only regular files and acquisition directories can be copied");
            }
        }
    }
    for (name, document) in &request.documents {
        check()?;
        let to = stage.path().join(relative(name)?);
        fs::create_dir_all(to.parent().context("missing parent")?)?;
        let file = File::create_new(to)?;
        serde_json::to_writer(&file, document)?;
        file.sync_all()?;
    }
    check()?;
    publish_directory(
        stage.path(),
        &destination,
        renameat_with(CWD, stage.path(), CWD, &destination, RenameFlags::NOREPLACE),
    )?;
    Ok(json!({"type":"copy","path":destination,"bytes":bytes}))
}

/// GPFS and older NFS servers may support POSIX rename but not its Linux flags.
/// A completed, nonempty copy cannot be replaced by a competing directory rename.
fn publish_directory(stage: &Path, dest: &Path, result: rustix::io::Result<()>) -> Result<()> {
    match result {
        Err(rustix::io::Errno::INVAL | rustix::io::Errno::OPNOTSUPP | rustix::io::Errno::NOSYS) => {
            ensure!(
                fs::symlink_metadata(dest).is_err_and(|e| e.kind() == ErrorKind::NotFound),
                "destination already exists or is inaccessible"
            );
            fs::rename(stage, dest)?;
        }
        other => other?,
    }
    Ok(())
}

pub fn stored(path: &Path) -> Result<Value> {
    if path.is_dir() {
        let header = peek(path)?;
        if header["record"] == false
            && header["candidate_count"] == 0
            && header["tiff_files"].as_u64().is_some_and(|n| n > 0)
        {
            return Ok(crate::image_stack::question());
        }
    } else if path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ["tif", "tiff"].iter().any(|s| ext.eq_ignore_ascii_case(s)))
    {
        return Ok(crate::image_stack::question());
    }
    let metadata = metadata::quick_metadata(path).map_err(anyhow::Error::msg)?;
    Ok(match metadata {
        Some((kind, arrays, report)) => {
            json!({"type":"stored","kind":kind,"arrays":arrays,"report":report})
        }
        None => json!({"type":"stored","kind":null,"arrays":{},"report":null}),
    })
}

fn directory_record(path: &Path) -> bool {
    path.join("checkpoint.json").is_file()
        || path.file_name().is_some_and(|name| {
            path.join(format!("{}.json", name.to_string_lossy()))
                .is_file()
        })
}

pub fn peek(path: &Path) -> Result<Value> {
    let mut datasets = BTreeMap::new();
    if path.is_dir() {
        let mut frames = 0;
        let mut candidates = 0;
        let mut directories = 0;
        let mut subdirectories = Vec::new();
        let mut checkpoints = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let child = entry.path();
            if child.is_dir() {
                directories += 1;
                if subdirectories.len() < 64 {
                    subdirectories.push(entry.file_name());
                }
                if child.join("checkpoint.json").is_file() {
                    checkpoints.push(child);
                }
                continue;
            }
            let kind = match child
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase()
                .as_str()
            {
                "tif" | "tiff" => {
                    frames += 1;
                    continue;
                }
                "xtekct" => "Nikon",
                "txrm" | "txm" => "Zeiss",
                "log" => "acquisition log",
                "xml" | "info" => "acquisition metadata",
                "mat" => "PSI MATLAB acquisition",
                "nxs" | "nx" | "hdf" | "hdf5" | "h5" => "HDF5",
                _ => continue,
            };
            candidates += 1;
            if datasets.len() < 64 {
                datasets.insert(child.display().to_string(), json!(kind));
            }
        }
        subdirectories.sort();
        checkpoints.sort();
        let names: Vec<_> = subdirectories.iter().map(|s| s.to_string_lossy()).collect();
        return Ok(
            json!({"type":"peek","record": directory_record(path), "directory":path,"datasets":datasets,"candidate_count":candidates,"subdirectories":names,"subdirectory_count":directories,"tiff_files":frames,"checkpoints":checkpoints,"omitted":candidates-datasets.len()}),
        );
    }
    if signature(path)? {
        // Open members by name: an external link resolves into its own file, whose
        // object tokens mean nothing in this one. Names are paths in this file.
        let file = tomojax_io::open_to_read(path)?;
        metadata::native_format(&file).map_err(anyhow::Error::msg)?;
        let mut groups = vec![(String::new(), file.group("/")?)];
        let mut visited = Vec::new();
        // A member that cannot be opened, such as an external link to a missing or locked
        // file, is named with HDF5's reason rather than left out without a word.
        let mut unreadable = BTreeMap::new();
        while let Some((prefix, group)) = groups.pop() {
            let info = group.loc_info()?;
            if visited.contains(&(info.fileno, info.token)) {
                continue;
            }
            visited.push((info.fileno, info.token));
            for name in group.member_names()? {
                let member = format!("{prefix}/{name}");
                let opened = group.loc_type_by_name(&name).and_then(|kind| match kind {
                    hdf5::LocationType::Group => group.group(&name).map(|child| {
                        groups.push((member.clone(), child));
                    }),
                    hdf5::LocationType::Dataset => group.dataset(&name).and_then(|data| {
                        let dtype = data.dtype()?.to_descriptor()?.to_string();
                        datasets
                            .insert(member.clone(), json!({"shape":data.shape(),"dtype":dtype}));
                        Ok(())
                    }),
                    _ => Ok(()),
                });
                if let Err(error) = opened {
                    unreadable.insert(member, error.to_string());
                }
            }
        }
        Ok(json!({"type":"peek","datasets":datasets,"unreadable":unreadable}))
    } else {
        Err(std::io::Error::new(ErrorKind::InvalidData, "expected a directory or HDF5 file").into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peek_follows_external_links_and_names_datasets_by_their_path_in_the_master() {
        // A NeXus master as GDA writes it: its detector group lives in another file.
        let tmp = tempfile::tempdir().unwrap();
        let other = hdf5::File::create(tmp.path().join("imaging.h5")).unwrap();
        // Objects ahead of the linked group give it a token the master does not hold.
        for i in 0..8 {
            other
                .new_dataset::<u8>()
                .shape([i + 1])
                .create(format!("pad{i}").as_str())
                .unwrap();
        }
        let detector = other
            .create_group("entry")
            .unwrap()
            .create_group("detector")
            .unwrap();
        detector
            .new_dataset::<u16>()
            .shape([5, 3, 4])
            .create("data")
            .unwrap();
        drop((detector, other));
        let master = hdf5::File::create(tmp.path().join("scan.nxs")).unwrap();
        let entry = master.create_group("entry").unwrap();
        entry
            .new_dataset::<f64>()
            .shape([5])
            .create("rotation_angle")
            .unwrap();
        entry
            .link_external("imaging.h5", "/entry/detector", "imaging")
            .unwrap();
        drop((entry, master));

        let peeked = peek(&tmp.path().join("scan.nxs")).unwrap();
        // First, so that a link that could not be read says why.
        assert_eq!(peeked["unreadable"], json!({}));
        assert_eq!(
            peeked["datasets"],
            json!({
                "/entry/imaging/data": {"shape": [5, 3, 4], "dtype": "uint16"},
                "/entry/rotation_angle": {"shape": [5], "dtype": "float64"},
            })
        );
        // A link whose file is gone is named, with why it could not be read.
        fs::remove_file(tmp.path().join("imaging.h5")).unwrap();
        let peeked = peek(&tmp.path().join("scan.nxs")).unwrap();
        assert!(peeked["datasets"].get("/entry/imaging/data").is_none());
        assert!(
            peeked["unreadable"]["/entry/imaging"].is_string(),
            "{peeked}"
        );
    }

    /// A detector file still held for writing, here through a process that started while
    /// it was open and so holds HDF5's lock on it, reads all the same.
    #[test]
    fn a_peek_reads_through_a_link_to_a_file_another_process_holds_locked() {
        let tmp = tempfile::tempdir().unwrap();
        let other = hdf5::File::create(tmp.path().join("imaging.h5")).unwrap();
        other
            .create_group("detector")
            .unwrap()
            .new_dataset::<u16>()
            .shape([5, 3, 4])
            .create("data")
            .unwrap();
        // Started while the file is open for writing, it inherits the descriptor and the
        // lock, and keeps both after this process lets go of the file.
        let mut holder = std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .unwrap();
        drop(other);
        let master = hdf5::File::create(tmp.path().join("scan.nxs")).unwrap();
        master
            .create_group("entry")
            .unwrap()
            .link_external("imaging.h5", "/detector", "imaging")
            .unwrap();
        drop(master);
        let peeked = peek(&tmp.path().join("scan.nxs"));
        holder.kill().unwrap();
        holder.wait().unwrap();
        let peeked = peeked.unwrap();
        assert_eq!(peeked["unreadable"], json!({}));
        assert_eq!(
            peeked["datasets"]["/entry/imaging/data"]["shape"],
            json!([5, 3, 4])
        );
    }

    #[test]
    fn listing_pages_resume_at_an_exclusive_filename() {
        let tmp = tempfile::tempdir().unwrap();
        for name in ["b", "aa", "a", "bb"] {
            fs::write(tmp.path().join(name), []).unwrap();
        }
        let page = list(tmp.path(), None, 2).unwrap();
        assert_eq!(page["entries"][0]["name"], "a");
        assert_eq!(page["after"], "aa");
        let last = list(tmp.path(), page["after"].as_str(), 2).unwrap();
        assert_eq!(last["entries"][0]["name"], "b");
        assert_eq!(last["entries"][1]["name"], "bb");
        assert!(last["after"].is_null());
        assert_eq!(list(tmp.path(), Some("ab"), 1).unwrap()["after"], "b");
        assert_eq!(
            list(tmp.path(), Some("bb"), 1).unwrap()["entries"],
            json!([])
        );
        assert!(list(tmp.path(), None, 0).is_err());
        assert!(list(tmp.path(), None, 4097).is_err());
    }

    #[test]
    fn publish_on_gpfs_keeps_the_first_copy_and_refuses_an_existing_empty_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let stage = tmp.path().join("stage");
        let dest = tmp.path().join("result");
        fs::create_dir(&stage).unwrap();
        fs::write(stage.join("data"), b"first").unwrap();
        fs::create_dir(&dest).unwrap();
        assert!(publish_directory(&stage, &dest, Err(rustix::io::Errno::INVAL)).is_err());
        fs::remove_dir(&dest).unwrap();
        publish_directory(&stage, &dest, Err(rustix::io::Errno::INVAL)).unwrap();
        fs::create_dir(&stage).unwrap();
        assert!(publish_directory(&stage, &dest, Err(rustix::io::Errno::INVAL)).is_err());
        assert_eq!(fs::read(dest.join("data")).unwrap(), b"first");
    }
}
