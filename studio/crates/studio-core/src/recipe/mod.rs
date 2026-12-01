//! Recipes, runs and the records results keep.
//!
//! A recipe is a list of steps, each done one or more ways. A run applies it to scans, as
//! much of each and as far through the recipe as asked; each scan is one job, whose script
//! [`expand`] writes. Each result keeps a [`record::Record`] of what made it.
use std::collections::BTreeMap;

pub mod expand;
pub mod list;
pub mod record;
pub mod run;

pub use list::{Doing, Group, Recipe, RecipeStep, Way, fit_name, way_name};

use serde_json::Value;

/// The operation a recipe run is captured as.
pub const RUN: &str = "pipeline";

/// Two settings objects are the same when they differ only in unset (null) fields.
pub fn same(a: &Value, b: &Value) -> bool {
    let set = |v: &Value| -> BTreeMap<String, Value> {
        v.as_object()
            .map(|m| {
                m.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default()
    };
    set(a) == set(b)
}
