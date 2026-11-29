//! Studio uses Slurm's G unit. The stored request and --mem use whole MiB.
use std::io;

pub fn slurm_gb(mib: u64) -> String {
    let whole = mib / 1024;
    let fraction = (mib % 1024) * 9_765_625; // 10^10 / 1024
    if fraction == 0 {
        return whole.to_string();
    }
    format!("{whole}.{fraction:010}")
        .trim_end_matches('0')
        .to_string()
}

pub fn parse_slurm_gb(text: &str) -> io::Result<Option<u64>> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    let invalid = || io::Error::other("Enter memory in GB, for example 8 or 1.5.");
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    if (whole.is_empty() && fraction.is_empty())
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|c| c.is_ascii_digit())
    {
        return Err(invalid());
    }
    let fraction = fraction.trim_end_matches('0');
    if fraction.len() > 10 {
        return Err(invalid());
    }
    let scale = 10_u64.pow(fraction.len() as u32);
    let extra = fraction.parse::<u64>().unwrap_or(0) * 1024;
    let whole = if whole.is_empty() {
        0
    } else {
        whole.parse::<u64>().map_err(|_| invalid())?
    };
    whole
        .checked_mul(1024)
        .and_then(|mib| mib.checked_add(extra.div_ceil(scale)))
        .map(Some)
        .ok_or_else(invalid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editing_a_saved_request_keeps_every_mib() {
        for n in (0..=8193).chain([65537, u64::MAX]) {
            assert_eq!(parse_slurm_gb(&slurm_gb(n)).unwrap(), Some(n));
        }
        assert_eq!(slurm_gb(8192), "8");
        assert_eq!(parse_slurm_gb(".5").unwrap(), Some(512));
        assert_eq!(parse_slurm_gb("1.1").unwrap(), Some(1127));
        assert!(parse_slurm_gb("-1").is_err());
        assert!(parse_slurm_gb("1e9").is_err());
    }
}
