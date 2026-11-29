//! One pause marker controls all attempts of a series on its data host.
use crate::directory::{create_record, optional};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

fn marker(jobs: &Path, series: &str) -> io::Result<PathBuf> {
    if !series.starts_with("series-")
        || !series
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return Err(io::Error::other("Invalid series identifier"));
    }
    Ok(jobs.join(".series").join(series))
}

pub fn set_paused(jobs: &Path, series: &str, paused: bool) -> io::Result<()> {
    let path = marker(jobs, series)?;
    if paused {
        fs::create_dir_all(jobs.join(".series"))?;
        create_record(&path, &true)?;
    } else {
        optional(fs::remove_file(path))?;
    }
    Ok(())
}

pub fn attach(dir: &Path, id: &str) -> io::Result<()> {
    let _ = marker(
        dir.parent()
            .ok_or_else(|| io::Error::other("Missing jobs folder"))?,
        id,
    )?;
    let path = dir.join("series.json");
    if !create_record(&path, &id)? && serde_json::from_slice::<String>(&fs::read(path)?)? != id {
        return Err(io::Error::other("This job belongs to another series"));
    }
    Ok(())
}

pub fn pause_marker(dir: &Path) -> io::Result<Option<PathBuf>> {
    let Some(bytes) = optional(fs::read(dir.join("series.json")))? else {
        return Ok(None);
    };
    let id = serde_json::from_slice::<String>(&bytes)?;
    marker(
        dir.parent()
            .ok_or_else(|| io::Error::other("Missing jobs folder"))?,
        &id,
    )
    .map(Some)
}

pub fn paused(dir: &Path, series: Option<&Path>) -> io::Result<bool> {
    Ok(dir.join("paused").try_exists()?
        || series.map(Path::try_exists).transpose()?.unwrap_or(false))
}
