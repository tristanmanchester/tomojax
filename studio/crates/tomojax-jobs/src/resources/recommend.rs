//! What a run asks Slurm for when nobody has chosen: what the site offers, and at least the
//! memory TomoJAX's plan says the run needs.
use super::{Capacity, Partition, Resources, Site};

/// Memory above the plan's estimate, for Python, the file system's cache and allocator slack.
const HEADROOM: f64 = 1.25;

impl Site {
    /// A run's request when the person has not chosen one and the connection sets no job
    /// options: one GPU's share of a GPU node (its cores and memory divided by its GPUs) on
    /// the `preferred` partition when that has GPUs, otherwise on the GPU partition that
    /// allows the longest jobs; CPU only where the site has no GPUs. The memory rises to the
    /// plan's `host_mib` with headroom, up to what the node has. `None` on a site without
    /// Slurm partitions, where jobs take no request.
    pub fn recommend(&self, host_mib: Option<u64>, preferred: Option<&str>) -> Option<Resources> {
        let parts = self.partitions.as_ref()?;
        let usable =
            |p: &&Partition| p.gpu && p.nodes.iter().any(|n| n.gpus > 0) || !p.gpu && p.cpu;
        let gpu_parts = || parts.iter().filter(|p| p.gpu).filter(usable);
        let partition = parts
            .iter()
            .filter(usable)
            .find(|p| p.gpu && Some(p.name.as_str()) == preferred)
            .or_else(|| {
                gpu_parts().max_by_key(|p| {
                    (
                        p.max_minutes.unwrap_or(u32::MAX),
                        std::cmp::Reverse(index(parts, p)),
                    )
                })
            })
            .or_else(|| {
                parts
                    .iter()
                    .filter(usable)
                    .find(|p| Some(p.name.as_str()) == preferred)
                    .or_else(|| parts.iter().find(|p| p.cpu))
            })?;
        let gpu = partition.gpu;
        // Nodes of the kind the job runs on: GPU nodes for a GPU job.
        let nodes: Vec<&Capacity> = partition
            .nodes
            .iter()
            .filter(|n| !gpu || n.gpus > 0)
            .collect();
        let shares = |n: &Capacity| {
            if gpu {
                n.gpus.max(1)
            } else {
                (n.cores / 8).max(1)
            }
        };
        // The smallest share, so the job fits on every node of that kind.
        let node = nodes
            .iter()
            .min_by_key(|n| n.memory_mib / u64::from(shares(n)))
            .map_or(
                Capacity {
                    cores: 8,
                    memory_mib: 32 << 10,
                    gpus: u32::from(gpu),
                },
                |n| (*n).clone(),
            );
        let largest = nodes
            .iter()
            .map(|n| n.memory_mib)
            .max()
            .unwrap_or(node.memory_mib);
        let share = node.memory_mib / u64::from(shares(&node));
        let needed = host_mib.map_or(0, |mib| (mib as f64 * HEADROOM).ceil() as u64);
        let memory_mib = share.max(needed).next_multiple_of(1024).min(largest);
        Some(Resources {
            partition: Some(partition.name.clone()),
            gpus: Some(u32::from(gpu)),
            cores: Some((node.cores / shares(&node)).max(1)),
            memory_mib: Some(memory_mib),
            ..Resources::default()
        })
    }
}

fn index(parts: &[Partition], p: &Partition) -> usize {
    parts
        .iter()
        .position(|q| q.name == p.name)
        .unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::Memory;

    fn partition(name: &str, gpu: bool, max: u32, nodes: &[(u32, u64, u32)]) -> Partition {
        Partition {
            name: name.into(),
            cpu: true,
            gpu,
            nodes: nodes
                .iter()
                .map(|&(cores, gib, gpus)| Capacity {
                    cores,
                    memory_mib: gib << 10,
                    gpus,
                })
                .collect(),
            max_minutes: Some(max),
            default_minutes: None,
            default_memory: Memory::Unspecified,
            max_memory: Memory::Unspecified,
        }
    }

    /// Diamond's partitions as the saved wilson connection lists them.
    fn diamond() -> Site {
        Site {
            checked_at: 0,
            partitions: Some(vec![
                partition("cs04r", false, 11520, &[(32, 480, 0)]),
                partition(
                    "cs05r",
                    true,
                    11520,
                    &[(40, 735, 4), (96, 735, 8), (40, 357, 0)],
                ),
                partition("interactive5r", true, 480, &[(40, 735, 4)]),
                partition(
                    "k11",
                    true,
                    11520,
                    &[(40, 357, 4), (40, 357, 0), (40, 735, 4)],
                ),
            ]),
            devices: vec![],
        }
    }

    #[test]
    fn a_run_nobody_sized_gets_a_gpu_share_where_the_session_runs() {
        let site = diamond();
        // The session runs on k11: one of four GPUs on its smaller GPU node, so the job fits
        // on either kind.
        let r = site.recommend(None, Some("k11")).unwrap();
        assert_eq!(r.partition.as_deref(), Some("k11"));
        assert_eq!((r.gpus, r.cores), (Some(1), Some(10)));
        assert_eq!(r.memory_mib, Some(90 << 10));
        // A session on a CPU partition still sends a run to GPUs: the longest-allowed GPU
        // partition, the first of equals, not the CPU partition listed first.
        let r = site.recommend(None, Some("cs04r")).unwrap();
        assert_eq!(r.partition.as_deref(), Some("cs05r"));
        assert_eq!(r.gpus, Some(1));
        // A plan needing 300 GB raises the memory above one GPU's share, up to the node.
        let r = site.recommend(Some(300 << 10), Some("k11")).unwrap();
        assert_eq!(r.memory_mib, Some(375 << 10));
        let r = site.recommend(Some(900 << 10), Some("k11")).unwrap();
        assert_eq!(r.memory_mib, Some(735 << 10));
        // Every recommendation is a request the site accepts.
        for preferred in [None, Some("k11"), Some("cs04r"), Some("interactive5r")] {
            let r = site.recommend(Some(64 << 10), preferred).unwrap();
            site.resolve(&[], &r).unwrap();
        }
    }

    #[test]
    fn the_session_for_trying_settings_is_a_small_gpu_share() {
        let r = diamond().interactive_session().unwrap();
        assert_eq!(
            (
                r.partition.as_deref(),
                r.gpus,
                r.cores,
                r.memory_mib,
                r.time_minutes
            ),
            (Some("cs05r"), Some(1), Some(8), Some(32 << 10), Some(120))
        );
    }

    #[test]
    fn a_cpu_site_gets_an_eighth_of_a_node_and_a_workstation_none() {
        let site = Site {
            checked_at: 0,
            partitions: Some(vec![partition("cpu", false, 600, &[(64, 256, 0)])]),
            devices: vec![],
        };
        let r = site.recommend(None, None).unwrap();
        assert_eq!(
            (r.partition.as_deref(), r.gpus, r.cores, r.memory_mib),
            (Some("cpu"), Some(0), Some(8), Some(32 << 10))
        );
        site.resolve(&[], &r).unwrap();
        let workstation = Site {
            checked_at: 0,
            partitions: None,
            devices: vec!["GPU 0".into()],
        };
        assert!(workstation.recommend(None, None).is_none());
    }
}
