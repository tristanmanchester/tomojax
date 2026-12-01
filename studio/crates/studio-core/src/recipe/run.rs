//! A run: which scans, how much of each, how far through the recipe, and where it runs.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::list::Recipe;

/// How much of a scan a run makes: planes of the reconstruction, or detector rows when the
/// run stops at a correction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Extent {
    #[default]
    Whole,
    /// The middle `count` slices.
    Middle { count: u32 },
    /// Every `stride`th slice.
    Every { stride: u32 },
    /// Slices `start` up to, not including, `stop`.
    Range { start: u32, stop: u32 },
}

impl Extent {
    /// The worker's `slices`: null for the whole scan.
    pub fn slices(self) -> Value {
        match self {
            Self::Whole => Value::Null,
            Self::Middle { count } => json!({"type": "middle", "count": count}),
            Self::Every { stride } => json!({"type": "every", "stride": stride}),
            Self::Range { start, stop } => json!({"type": "range", "start": start, "stop": stop}),
        }
    }

    /// In words, for a result's name and table; `rows` when the run stops at a correction.
    pub fn words(self, rows: bool) -> String {
        let unit = if rows { "rows" } else { "slices" };
        match self {
            Self::Whole => "Whole scan".into(),
            Self::Middle { count } => format!("{count} {unit}"),
            Self::Every { stride } => format!("Every {}", ordinal(stride, unit)),
            Self::Range { start, stop } => {
                format!("{} {start} to {}", capital(unit), stop.saturating_sub(1))
            }
        }
    }

    pub fn is_whole(self) -> bool {
        self == Self::Whole
    }

    /// The extent as it applies to a scan of `rows` detector rows: more middle slices than
    /// the scan has are the whole scan, and a range ends at its last row. A range that starts
    /// past the last row is refused.
    pub fn within(self, rows: Option<u32>) -> Result<Self, String> {
        let Some(rows) = rows.filter(|&r| r > 0) else {
            return Ok(self);
        };
        match self {
            Self::Middle { count } if count >= rows => Ok(Self::Whole),
            Self::Range { start, .. } if start >= rows => Err(format!(
                "This scan has {rows} slices, numbered 0 to {}",
                rows - 1
            )),
            Self::Range { start, stop } if start == 0 && stop >= rows => Ok(Self::Whole),
            Self::Range { start, stop } => Ok(Self::Range {
                start,
                stop: stop.min(rows),
            }),
            other => Ok(other),
        }
    }
}

fn ordinal(n: u32, unit: &str) -> String {
    let unit = unit.trim_end_matches('s');
    let suffix = match (n % 10, n % 100) {
        (1, 11) | (2, 12) | (3, 13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    };
    if n == 2 {
        format!("other {unit}")
    } else {
        format!("{n}{suffix} {unit}")
    }
}

fn capital(word: &str) -> String {
    let mut chars = word.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// Where a run's work happens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Where {
    /// In the open interactive session: answers in seconds, while Studio stays connected.
    Session,
    /// As a job of its own, which keeps running without Studio.
    #[default]
    Queue,
}

/// What was asked for, kept as it was when submitted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub id: String,
    /// The recipe as it was when the run was asked for.
    pub recipe: Recipe,
    pub scans: Vec<String>,
    #[serde(default)]
    pub extent: Extent,
    /// The step each branch stops after, by id; `None` runs every step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_after: Option<String>,
    #[serde(default, rename = "where")]
    pub place: Where,
    /// The jobs it made, one for each scan.
    #[serde(default)]
    pub jobs: Vec<String>,
    pub submitted: u64,
}

impl Run {
    pub fn new(
        recipe: &Recipe,
        scans: Vec<String>,
        extent: Extent,
        stop_after: Option<String>,
        place: Where,
    ) -> Self {
        Self {
            id: crate::project::new_id("run"),
            recipe: recipe.clone(),
            scans,
            extent,
            stop_after,
            place,
            jobs: vec![],
            submitted: crate::project::now_ms(),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_extent_fits_the_scan_it_applies_to() {
        let rows = Some(16);
        assert_eq!(Extent::Middle { count: 20 }.within(rows), Ok(Extent::Whole));
        assert_eq!(
            Extent::Middle { count: 4 }.within(rows),
            Ok(Extent::Middle { count: 4 })
        );
        assert_eq!(
            Extent::Range { start: 8, stop: 40 }.within(rows),
            Ok(Extent::Range { start: 8, stop: 16 })
        );
        assert_eq!(
            Extent::Range { start: 0, stop: 40 }.within(rows),
            Ok(Extent::Whole)
        );
        assert!(
            Extent::Range {
                start: 16,
                stop: 20
            }
            .within(rows)
            .is_err()
        );
        assert_eq!(
            Extent::Every { stride: 5 }.within(rows),
            Ok(Extent::Every { stride: 5 })
        );
        // A scan whose rows are not known yet is asked as written.
        assert_eq!(
            Extent::Middle { count: 20 }.within(None),
            Ok(Extent::Middle { count: 20 })
        );
    }

    use super::*;

    #[test]
    fn an_extent_is_the_workers_slices_and_reads_in_words() {
        assert_eq!(Extent::Whole.slices(), Value::Null);
        assert_eq!(
            Extent::Middle { count: 20 }.slices(),
            json!({"type": "middle", "count": 20})
        );
        assert_eq!(
            Extent::Range {
                start: 12,
                stop: 32
            }
            .slices(),
            json!({"type": "range", "start": 12, "stop": 32})
        );
        assert_eq!(Extent::Middle { count: 20 }.words(false), "20 slices");
        assert_eq!(Extent::Middle { count: 20 }.words(true), "20 rows");
        assert_eq!(Extent::Every { stride: 5 }.words(false), "Every 5th slice");
        assert_eq!(
            Extent::Every { stride: 2 }.words(false),
            "Every other slice"
        );
        assert_eq!(
            Extent::Range {
                start: 12,
                stop: 32
            }
            .words(false),
            "Slices 12 to 31"
        );
        let round: Extent = serde_json::from_value(json!({"type": "every", "stride": 3})).unwrap();
        assert_eq!(round, Extent::Every { stride: 3 });
    }
}
