use super::*;
use crate::protocol::{Grid, Placement};

pub(super) fn plan_details(state: &AppState, plan: &Product) -> El {
    let mut content = col().key("resolved-plan").w_full().gap(9.);
    let (reasons, placement) = match plan {
        Product::ReconstructionPlan {
            method,
            solver,
            reasons,
            iterations,
            grid,
            placement,
        } => {
            content = content.child(property("Method", crate::operations::method_name(method)));
            if method != solver {
                content = content.child(property("Solver", crate::operations::method_name(solver)));
            }
            if let Some(iterations) = iterations {
                content = content.child(property("Iteration limit", iterations.to_string()));
            }
            content = content.child(plan_grid(state, grid));
            (reasons, placement)
        }
        Product::JointPlan {
            reasons,
            levels,
            placement,
            ..
        } => {
            for (index, level) in levels.iter().enumerate() {
                content = content
                    .child(strong(format!("Level {}", index + 1), 11., ink()))
                    .child(plan_grid(state, &level.grid))
                    .child(property(
                        "Outer / image iterations",
                        format!("{} / {}", level.iterations, level.image_iterations),
                    ));
            }
            (reasons, placement)
        }
        Product::SinogramFocusPlan { registration, .. }
        | Product::OppositeViewsPlan(registration) => {
            content = content.child(property("Angular pairs", registration.pairs.to_string()));
            (&registration.reasons, &registration.placement)
        }
        _ => return el(),
    };
    for reason in reasons {
        content = content.child(help(reason));
    }
    if let Ok(Some(resources)) = state.job_resources(&state.ui.operation) {
        content = content.child(property_wrap("Requested resources", resources.summary()));
    }
    if !state.detached_jobs() {
        content = content.child(plan_placement(placement));
    }
    section("Plan", content)
}

fn plan_grid(state: &AppState, grid: &Grid) -> El {
    let unit = state.model.active().map_or("scan unit", |asset| {
        if asset.units.is_empty() {
            "scan unit"
        } else {
            unit_name(&asset.units)
        }
    });
    col()
        .w_full()
        .gap(7.)
        .child(property(
            "Grid (x × y × z)",
            format!("{} × {} × {}", grid.nx, grid.ny, grid.nz),
        ))
        .child(property(
            "Voxel size",
            format!(
                "{} × {} × {} {unit}",
                compact_number(grid.vx),
                compact_number(grid.vy),
                compact_number(grid.vz)
            ),
        ))
}

fn plan_placement(placement: &Placement) -> El {
    let mut content = col()
        .gap(7.)
        .w_full()
        .child(property(
            "Runs",
            match placement.strategy.as_str() {
                "resident" => "With the whole volume in memory",
                "slabbed" => "A slab at a time",
                other => other,
            },
        ))
        .child(property(
            "Devices",
            placement
                .devices
                .iter()
                .map(|d| device_name(d))
                .collect::<Vec<_>>()
                .join(", "),
        ))
        .child(property(
            "Memory needed",
            memory_bytes(placement.host_bytes),
        ))
        .child(property(
            "GPU memory needed",
            memory_bytes(placement.device_bytes),
        ));
    for snapshot in &placement.snapshot {
        if let Some(available) = snapshot.available {
            content = content.child(
                property(
                    &if snapshot.scope == "host" {
                        "Memory available".to_owned()
                    } else {
                        format!("Available on {}", device_name(&snapshot.device))
                    },
                    memory_bytes(available),
                )
                .help(format!("Measured {} seconds ago", snapshot.time)),
            );
        }
    }
    content
}

/// A JAX device as people name it: `gpu:0` reads GPU 0, the CPU reads CPU.
fn device_name(device: &str) -> String {
    match device.split_once(':') {
        Some(("cpu", _)) => "CPU".into(),
        Some((kind, index)) => format!("{} {index}", kind.to_uppercase()),
        None => device.into(),
    }
}

fn memory_bytes(bytes: u64) -> String {
    for (scale, unit) in [(1_u64 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB")] {
        if bytes >= scale {
            return format!("{:.1} {unit}", bytes as f64 / scale as f64);
        }
    }
    format!("{bytes} B")
}
