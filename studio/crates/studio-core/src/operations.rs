//! User-facing operation vocabulary, shared by projects and the processing forms.
pub struct Operation {
    pub id: &'static str,
    pub title: &'static str,
    pub help: &'static str,
}
pub struct Group {
    pub title: &'static str,
    pub reconstruction: bool,
    pub operations: &'static [Operation],
}
pub const GROUPS: &[Group] = &[
    Group {
        title: "Acquisition",
        reconstruction: false,
        operations: &[
            Operation {
                id: "open",
                title: "Open & calibrate",
                help: "Read scans or raw frames, with their flats, darks, angles and detector settings",
            },
            Operation {
                id: "inspect",
                title: "Acquisition check",
                help: "Check a file's frames, angles and settings, and report what it contains",
            },
            Operation {
                id: "simulate",
                title: "Simulation",
                help: "Make a test scan of a known object, with the object to compare against",
            },
            Operation {
                id: "combine",
                title: "Combined scans",
                help: "Join the selected scans into one, in order",
            },
        ],
    },
    Group {
        title: "Detector",
        reconstruction: false,
        operations: &[
            Operation {
                id: "correct",
                title: "Corrections",
                help: "Flat-field correct raw frames, remove rings and zingers, and retrieve phase",
            },
            Operation {
                id: "correction_preview",
                title: "Correction preview",
                help: "Compare detector rows before and after correction",
            },
            Operation {
                id: "crop",
                title: "Detector crop",
                help: "Keep a range of detector rows and columns",
            },
            Operation {
                id: "bin",
                title: "Detector binning",
                help: "Average blocks of detector pixels",
            },
            Operation {
                id: "select",
                title: "View selection",
                help: "Keep some of the views",
            },
        ],
    },
    Group {
        title: "Geometry",
        reconstruction: false,
        operations: &[
            Operation {
                id: "poses",
                title: "Pose table",
                help: "Replace or clear the per-view position corrections",
            },
            Operation {
                id: "align",
                title: "Alignment",
                help: "Fit the rotation center, the axis and the sample's motion between views",
            },
            Operation {
                id: "region_preview",
                title: "Object extent",
                help: "Estimate where the object sits in the volume",
            },
            Operation {
                id: "center_sweep",
                title: "Center sweep",
                help: "Reconstruct a slice at several rotation centers to compare them",
            },
        ],
    },
    Group {
        title: "Reconstruction",
        reconstruction: true,
        operations: &[
            Operation {
                id: "reconstruct",
                title: "Reconstruction",
                help: "Reconstruct the scan as a volume",
            },
            Operation {
                id: "reconstruct_slabs",
                title: "Slab reconstruction",
                help: "Reconstruct a large volume a slab at a time, so it never has to fit in memory at once",
            },
            Operation {
                id: "plan",
                title: "Reconstruction plan",
                help: "Show the method, grid, memory and GPUs a reconstruction would use, without running it",
            },
            Operation {
                id: "slice",
                title: "Slice preview",
                help: "Reconstruct one slice to check the settings",
            },
        ],
    },
    Group {
        title: "Projection",
        reconstruction: true,
        operations: &[
            Operation {
                id: "project",
                title: "Forward projection",
                help: "Compute the projections a volume gives with the scan's geometry",
            },
            Operation {
                id: "backproject",
                title: "Backprojection",
                help: "Spread projections back through the volume with the scan's geometry, without filtering",
            },
        ],
    },
];
pub fn lookup(id: &str) -> Option<(&'static Group, &'static Operation)> {
    GROUPS.iter().find_map(|group| {
        group
            .operations
            .iter()
            .find(|op| op.id == id)
            .map(|op| (group, op))
    })
}
pub fn title(id: &str) -> &str {
    lookup(id).map_or_else(
        || match id {
            "export" | "export_array" => "Export",
            "save" => "Save",
            other => other,
        },
        |(_, op)| op.title,
    )
}
pub fn method_name(id: &str) -> String {
    match id {
        "auto" => "Automatic".into(),
        "fourier" => "Fourier".into(),
        "joint" => "Joint alignment".into(),
        "opposite-views" => "Opposite views".into(),
        _ => id.to_uppercase(),
    }
}
