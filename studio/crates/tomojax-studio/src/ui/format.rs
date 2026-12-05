//! Scientific values, units and positions as people read them.

/// A unit as people read it; the schema and arrays name units with identifiers.
pub fn unit_name(unit: &str) -> &str {
    match unit {
        "scan_length" | "geometry_length" => "scan unit",
        "1/scan_length" | "1/geometry_length" => "1/scan unit",
        // Raw frames carry no physical unit; say nothing rather than "unspecified".
        "1" | "unspecified" => "",
        "counts_per_line_integral" => "counts",
        "line_integral" => "line integral",
        "native_pixel" => "detector px",
        "working_pixel" => "px at working resolution",
        "pixel" => "px",
        "degree" => "°",
        "noise_sigma" => "× noise level",
        other => other,
    }
}

/// A slice position as people read it: `view = 22.5°`, `z = 0.5 scan unit`. An index position
/// returns `None` because the slice counter already shows it.
pub fn coordinate(name: &str, value: f64, unit: &str) -> Option<String> {
    let value = compact_number(value);
    match unit {
        "index" => None,
        "degree" => Some(format!("{name} = {value}°")),
        unit => Some(
            format!("{name} = {value} {}", unit_name(unit))
                .trim_end()
                .to_owned(),
        ),
    }
}

/// A time remaining as people say it: `40 s`, `12 min`, `3.5 h`, `32 h`.
pub fn time_left(seconds: f64) -> String {
    let seconds = seconds.max(0.);
    if seconds < 60. {
        format!("{seconds:.0} s")
    } else if seconds < 3600. {
        format!("{:.0} min", seconds / 60.)
    } else if seconds < 36000. {
        format!("{:.1} h", seconds / 3600.)
    } else {
        format!("{:.0} h", seconds / 3600.)
    }
}

/// A detector column, such as a centre of rotation: to a hundredth of a pixel.
pub fn column(value: f64) -> String {
    format!("{value:.2}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

pub fn compact_number(value: f64) -> String {
    if value != 0. && (value.abs() < 0.001 || value.abs() >= 10000.) {
        format!("{value:.3e}")
    } else {
        format!("{value:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    }
}

/// An operating system and processor as people name them: `linux x86_64` reads
/// `Linux · x86-64`.
pub fn platform_name(platform: &str) -> String {
    platform
        .split_whitespace()
        .map(|part| match part {
            "linux" => "Linux",
            "darwin" | "macos" => "macOS",
            "x86_64" => "x86-64",
            "aarch64" | "arm64" => "Arm64",
            other => other,
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// A moment in milliseconds since 1970, as a day and time where this computer is:
/// `28 Nov 09:02`.
pub fn when(ms: u64) -> String {
    jiff::Timestamp::from_millisecond(ms as i64)
        .map(|t| {
            t.to_zoned_datetime(jiff::tz::TimeZone::system())
                .strftime("%-d %b %H:%M")
                .to_string()
        })
        .unwrap_or_default()
}
