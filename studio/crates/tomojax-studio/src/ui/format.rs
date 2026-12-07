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
        // Settings in working pixels say so in their label or help ("Working resolution").
        "working_pixel" | "pixel" => "px",
        "degree" => "°",
        "noise_sigma" => "× noise level",
        other => other,
    }
}

/// The metric lengths a file names, as metres per unit.
fn metres(unit: &str) -> Option<f64> {
    Some(match unit {
        "m" => 1.,
        "mm" => 1e-3,
        "um" | "µm" | "μm" | "micron" => 1e-6,
        "nm" => 1e-9,
        _ => return None,
    })
}

/// Metric lengths in the largest prefix that keeps `largest` at 0.1 or more, as people write
/// pixel sizes: 0.00054 mm reads 0.54 µm, 0.02 mm reads 20 µm. Other units come back unchanged.
pub fn length_scale(largest: f64, unit: &str) -> (f64, &str) {
    let Some(per_unit) = metres(unit).filter(|_| largest != 0.) else {
        return (1., unit_name(unit));
    };
    let metres = largest.abs() * per_unit;
    let (name, size) = [("m", 1.), ("mm", 1e-3), ("µm", 1e-6), ("nm", 1e-9)]
        .into_iter()
        .find(|(_, size)| metres >= 0.1 * size)
        .unwrap_or(("nm", 1e-9));
    (per_unit / size, name)
}

/// A length as people read it: `0.54 µm`, `12 mm`, `3.5 px`.
pub fn length(value: f64, unit: &str) -> String {
    let (scale, name) = length_scale(value, unit);
    format!("{} {name}", compact_number(value * scale))
        .trim_end()
        .to_owned()
}

/// A slice position as people read it: `view = 22.5°`, `z = 0.5 scan unit`, `z = 146 µm`,
/// `z = 0.5 px`.
/// A metric length takes its prefix from the pixel `pitch`, so it keeps one unit as the slice
/// moves. An index position returns `None` because the slice counter already shows it.
pub fn coordinate(name: &str, value: f64, unit: &str, pitch: f64) -> Option<String> {
    match unit {
        "index" => None,
        "degree" => Some(format!("{name} = {}°", compact_number(value))),
        // Pixels are the file's lengths only when it records no pixel size; What was read says so.
        "pixel" => Some(format!("{name} = {} px", compact_number(value))),
        unit => {
            let (scale, unit) = length_scale(pitch, unit);
            Some(
                format!("{name} = {} {unit}", compact_number(value * scale))
                    .trim_end()
                    .to_owned(),
            )
        }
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

/// Time left in a task: until the result exists when the task makes it, or only for this
/// step when later work follows, whose time is not known yet. Until the pace has settled
/// there is no number to give.
pub fn left_words(left: crate::progress::Left, to_the_result: bool) -> String {
    let crate::progress::Left::About(seconds) = left else {
        return "Estimating time left…".into();
    };
    let scope = if to_the_result { "" } else { " in this step" };
    format!("{} left{scope}", time_left(seconds))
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

/// A device as people name it: `cpu:0` is `CPU`, `cuda:1` is `GPU 1`.
pub fn device_name(id: &str) -> String {
    let (platform, index) = id.split_once(':').unwrap_or((id, ""));
    match platform.to_ascii_lowercase().as_str() {
        "cpu" => "CPU".into(),
        "cuda" | "gpu" | "rocm" if index.is_empty() => "GPU".into(),
        "cuda" | "gpu" | "rocm" => format!("GPU {index}"),
        _ => id.into(),
    }
}

/// A count with its thousands grouped: `18,895,680`.
pub fn count(n: usize) -> String {
    let digits = n.to_string();
    let mut grouped = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}
