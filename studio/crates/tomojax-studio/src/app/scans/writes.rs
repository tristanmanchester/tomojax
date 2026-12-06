//! About how much a run writes, from the scan's shape and the steps the run plans.
use studio_core::project::Asset;
use studio_core::recipe::expand::Planned;
use studio_core::recipe::run::Extent;

/// About how much a run writes. A full turn of a parallel scan reconstructs slices wide
/// enough to hold the circle its rotation axis sweeps, wider the further the axis sits from
/// the detector's middle; before any run has found the axis that width is unknown, and the
/// size is the least the run writes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Writes {
    pub bytes: u64,
    pub at_least: bool,
}

impl Writes {
    /// "about 76 MB", or "at least 33 MB".
    pub(crate) fn words(self) -> String {
        format!(
            "{} {}",
            if self.at_least { "at least" } else { "about" },
            crate::ui::files::file_size(self.bytes)
        )
    }
}

impl std::ops::AddAssign for Writes {
    fn add_assign(&mut self, other: Self) {
        self.bytes += other.bytes;
        self.at_least |= other.at_least;
    }
}

impl std::iter::Sum for Writes {
    fn sum<I: Iterator<Item = Self>>(all: I) -> Self {
        all.fold(Self::default(), |mut sum, one| {
            sum += one;
            sum
        })
    }
}

pub(super) fn ends_corrected(steps: &[studio_core::recipe::record::MadeStep]) -> bool {
    steps
        .iter()
        .rev()
        .find(|s| !s.settings.is_null())
        .is_some_and(|s| studio_core::recipe::Group::of(&s.operation).corrects())
}

/// About how many bytes a planned result of `scan` takes as 32-bit values: detector rows of
/// every view when it stops at a correction, else slices as TomoJAX sizes them, after its
/// steps have binned, cropped and selected the frames. Slices are as wide as the detector,
/// or for a full turn of a parallel scan as wide as the circle the rotation axis at detector
/// column `centre` sweeps.
pub(crate) fn result_bytes(scan: &Asset, planned: &Planned, centre: Option<f64>) -> Option<Writes> {
    let shape = &scan.projections()?.shape;
    let [mut views, mut rows, mut columns] =
        [*shape.first()?, *shape.get(1)?, *shape.get(2)?].map(|n| n as u64);
    let mut centre = centre;
    for step in &planned.steps {
        let settings = &step.settings;
        if let Some(factor) = settings["binning"].as_u64().filter(|f| *f > 1) {
            rows /= factor;
            columns /= factor;
            centre = centre.map(|c| (c + 0.5) / factor as f64 - 0.5);
        }
        let range = |key: &str| {
            let range = settings[key].as_array()?;
            Some((range.first()?.as_u64()?, range.get(1)?.as_u64()?))
        };
        let span = |key: &str| range(key).map(|(first, end)| end.saturating_sub(first));
        if step.operation == "crop" {
            rows = span("rows").map_or(rows, |n| n.min(rows));
            columns = span("cols").map_or(columns, |n| n.min(columns));
            if let Some((first, _)) = range("cols") {
                centre = centre.map(|c| c - first as f64);
            }
        }
        if let Some(kept) = settings["views"]
            .as_array()
            .filter(|_| step.operation == "select")
        {
            views = kept.len() as u64;
        }
    }
    let rows = match planned.extent {
        Extent::Whole => rows,
        Extent::Middle { count } => u64::from(count).min(rows),
        Extent::Every { stride } => rows.div_ceil(u64::from(stride.max(1))),
        Extent::Range { start, stop } => u64::from(stop.saturating_sub(start)).min(rows),
    };
    if ends_corrected(&planned.steps) {
        return Some(Writes {
            bytes: 4 * rows * views * columns,
            at_least: false,
        });
    }
    let (width, at_least) = match (parallel_full_turn(scan), centre) {
        (false, _) => (columns, false),
        (true, None) => (columns, true),
        (true, Some(centre)) => {
            let offset = ((columns as f64 - 1.) / 2. - centre).abs();
            ((columns as f64 + 2. * offset).ceil() as u64, false)
        }
    };
    Some(Writes {
        bytes: 4 * rows * width * width,
        at_least,
    })
}

/// Whether `scan` is a parallel scan whose angles go all the way round, which TomoJAX
/// reconstructs on a grid that holds the whole circle its axis sweeps.
fn parallel_full_turn(scan: &Asset) -> bool {
    let geometry = scan.load_settings()["geometry"]["kind"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| crate::app::scan_facts::recorded_geometry(scan).map(str::to_owned));
    let angles = &scan.inspection["angles"];
    let (Some(coverage), Some(count)) = (angles["coverage"].as_f64(), angles["count"].as_u64())
    else {
        return false;
    };
    let degrees = if angles["units"]
        .as_str()
        .is_some_and(|u| u.starts_with("rad"))
    {
        coverage.to_degrees()
    } else {
        coverage
    };
    // Evenly spaced views stop one step short of the turn they close.
    geometry.as_deref() == Some("parallel")
        && count >= 3
        && degrees * count as f64 / (count - 1) as f64 >= 359.5
}
