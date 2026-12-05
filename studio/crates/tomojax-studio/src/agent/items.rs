//! What the open project holds, as an agent reads it: each scan with its results, the
//! recipes and the runs, each with the link that opens it.
use crate::AppState;
use crate::app::links::{Target, View};

pub(crate) fn items(state: &AppState) -> String {
    let Some(project) = &state.project else {
        return "No project is open.".into();
    };
    let doc = &project.document;
    let mut out = format!("Project {}\n", doc.name);
    let link = |target: Target| state.link(&target).unwrap_or_default();
    let scans: Vec<_> = doc
        .assets
        .iter()
        .filter(|a| crate::app::scan_runs_recipe(a))
        .collect();
    out.push_str(&format!("\nScans ({})\n", scans.len()));
    for scan in scans {
        let recipe = state
            .scan_recipe(scan)
            .map(|r| r.name.as_str())
            .unwrap_or("none");
        out.push_str(&format!(
            "- {} (recipe {recipe}) {}\n",
            scan.name,
            link(Target::Scan(scan.id.clone()))
        ));
        for row in state.scan_results(scan) {
            let made = row
                .asset
                .as_deref()
                .and_then(|id| doc.asset(id))
                .and_then(|a| state.result_link(a, View::default()));
            out.push_str(&format!(
                "  - {} · {} · {} · {}{}\n",
                row.name,
                row.extent.words(row.rows),
                crate::app::scans::how_far(&row),
                if row.asset.is_some() {
                    "made"
                } else {
                    "being made"
                },
                made.map(|l| format!(" {l}")).unwrap_or_default(),
            ));
        }
    }
    // Volumes and other files added to the project, which no recipe runs on.
    let others: Vec<_> = doc
        .assets
        .iter()
        .filter(|a| !crate::app::scan_runs_recipe(a) && a.made.is_none())
        .collect();
    if !others.is_empty() {
        out.push_str(&format!("\nOther items ({})\n", others.len()));
        for item in others {
            out.push_str(&format!(
                "- {} {}\n",
                item.name,
                link(Target::Scan(item.id.clone()))
            ));
        }
    }
    out.push_str(&format!("\nRecipes ({})\n", doc.recipes.len()));
    for recipe in &doc.recipes {
        out.push_str(&format!(
            "- {} · {} · makes {} {}\n",
            recipe.name,
            crate::app::agent_panel::plural(recipe.steps.len(), "step"),
            crate::app::agent_panel::plural(recipe.combinations().len(), "result"),
            link(Target::Recipe {
                id: recipe.id.clone(),
                step: None,
                way: None
            })
        ));
    }
    if !doc.runs.is_empty() {
        out.push_str(&format!("\nRuns ({})\n", doc.runs.len()));
        for run in doc.runs.iter().rev().take(20) {
            out.push_str(&format!(
                "- {} on {} scan{} · {} · {}\n",
                run.recipe.name,
                run.scans.len(),
                if run.scans.len() == 1 { "" } else { "s" },
                run.extent.words(false),
                link(Target::Run(run.id.clone()))
            ));
        }
    }
    out
}
