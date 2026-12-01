//! Bounded NPY/HDF5 selections and their physical registration. Called on the I/O thread.
use std::sync::atomic::{AtomicU64, Ordering};

use super::{AxisScale, PlaneData, Statistics, VolumeData};
use serde_json::{Value, json};
use studio_core::engine::FileReads;
use studio_core::pixels::PlaneSelection;
use studio_core::pixels::{Encoding, Pixels};
use studio_core::protocol::ResultValue;
use studio_core::protocol::{ArrayDescriptor, Coordinates, Fixed, Storage};

pub(super) fn identity() -> u64 {
    static ID: AtomicU64 = AtomicU64::new(1);
    ID.fetch_add(1, Ordering::Relaxed)
}

pub(super) fn validate(descriptor: &ArrayDescriptor) -> Result<(), String> {
    if !(2..=3).contains(&descriptor.shape.len())
        || descriptor.shape.contains(&0)
        || descriptor.shape.len() != descriptor.axes.len()
    {
        return Err(
            "Studio shows images with two or three axes, each at least one pixel long.".into(),
        );
    }
    if matches!(descriptor.storage, Storage::Member { .. }) {
        return Err("Keep this result in the project to view it on its own.".into());
    }
    for axis in &descriptor.axes {
        if let Coordinates::Uniform { origin, spacing } = axis.coordinates
            && (!origin.is_finite() || !spacing.is_finite() || spacing == 0.)
        {
            return Err(format!(
                "The {} axis has invalid physical registration.",
                axis.name
            ));
        }
    }
    Ok(())
}

fn pixels(files: &FileReads, command: Value) -> Result<Pixels, String> {
    match files.request(command)? {
        ResultValue::Pixels(frame) => Ok(frame),
        _ => Err("Expected a pixel terminal".into()),
    }
}
fn doubles(files: &FileReads, storage: &Storage, shape: &[usize]) -> Result<Vec<f64>, String> {
    pixels(
        files,
        json!({"type":"fetch","storage":storage,"shape":shape,"encoding":"float64"}),
    )?
    .doubles(shape)
}
mod coordinates;
pub(super) use coordinates::{CoordinateVectors, CoordinateWindow};

fn scale(
    files: &FileReads,
    descriptor: &ArrayDescriptor,
    dimension: usize,
    region: Option<[usize; 2]>,
    stride: usize,
    cached: &mut Option<CoordinateWindow>,
) -> Result<AxisScale, String> {
    let axis = &descriptor.axes[dimension];
    let count = descriptor.shape[dimension];
    let [start, end] = region.unwrap_or([0, count]);
    let (origin, spacing, positions) = match &axis.coordinates {
        Coordinates::Uniform { origin, spacing } => (
            *origin + *spacing * start as f64,
            *spacing * stride as f64,
            None,
        ),
        Coordinates::Coordinates { values } => {
            if count > 1_000_000 {
                return Err("The coordinate vector exceeds the registration budget.".into());
            }
            let positions =
                coordinates::selected(files, values, count, [start, end], stride, cached)?;
            if positions.iter().any(|v| !v.is_finite()) {
                return Err("The coordinate vector contains nonfinite positions.".into());
            }
            let origin = positions[0];
            let spacing = if positions.len() > 1 {
                positions[1] - origin
            } else {
                1.
            };
            (origin, spacing, Some(positions))
        }
    };
    Ok(AxisScale {
        name: axis.name.clone(),
        frame: axis.frame.clone(),
        unit: axis.unit.clone(),
        origin,
        spacing,
        coordinates: positions,
    })
}

pub fn plane(
    files: &FileReads,
    descriptor: &ArrayDescriptor,
    axis: usize,
    index: usize,
    max_edge: usize,
) -> Result<PlaneData, String> {
    validate(descriptor)?;
    let slab = PlaneSelection::new(&descriptor.shape, axis, index, max_edge)?;
    let values = pixels(files, slab.fetch(descriptor, Encoding::Float32, None))?
        .decode(&slab, Encoding::Float32)?;
    registered_plane(
        files,
        descriptor,
        (axis, index),
        &slab,
        values,
        true,
        &mut Default::default(),
    )
}

pub(super) fn registered_plane(
    files: &FileReads,
    descriptor: &ArrayDescriptor,
    (axis, index): (usize, usize),
    slab: &PlaneSelection,
    values: Vec<f32>,
    lossless: bool,
    coordinates: &mut CoordinateVectors,
) -> Result<PlaneData, String> {
    let dimensions = descriptor.shape.len();
    let remaining = slab.remaining;
    let stride = slab.stride;
    let count = &slab.count;
    let source_shape = remaining.map(|a| descriptor.shape[a]);
    let mut fixed = descriptor.fixed.clone();
    if dimensions == 3 {
        let fixed_axis = scale(
            files,
            descriptor,
            axis,
            Some([index, index + 1]),
            1,
            &mut coordinates[axis],
        )?;
        fixed.push(Fixed {
            name: fixed_axis.name.clone(),
            frame: fixed_axis.frame.clone(),
            unit: fixed_axis.unit.clone(),
            index,
            coordinate: fixed_axis.origin,
        });
    }
    let statistics = statistics(&values);
    Ok(PlaneData {
        lossless,
        id: identity(),
        values: values.into(),
        shape: [count[remaining[0]], count[remaining[1]]],
        source_shape,
        region: slab.region,
        detail: None,
        axes: [
            scale(
                files,
                descriptor,
                remaining[0],
                Some(slab.region[0]),
                stride,
                &mut coordinates[remaining[0]],
            )?,
            scale(
                files,
                descriptor,
                remaining[1],
                Some(slab.region[1]),
                stride,
                &mut coordinates[remaining[1]],
            )?,
        ],
        fixed,
        index: if dimensions == 3 { index } else { 0 },
        count: if dimensions == 3 {
            descriptor.shape[axis]
        } else {
            1
        },
        value_unit: descriptor.unit.clone(),
        domain: descriptor.domain.clone(),
        stride,
        averaged: 1,
        statistics,
    })
}

pub(crate) fn table(
    files: &FileReads,
    descriptor: &ArrayDescriptor,
) -> Result<super::TableData, String> {
    validate(descriptor)?;
    if descriptor.shape.len() != 2 || descriptor.columns.len() != descriptor.shape[1] {
        return Err("A registered table needs one column definition per stored column.".into());
    }
    if descriptor.shape[0]
        .checked_mul(descriptor.shape[1])
        .is_none_or(|n| n > 1_000_000)
    {
        return Err("The pose table is too large to show: it has over a million values.".into());
    }
    let values = doubles(files, &descriptor.storage, &descriptor.shape)?;
    Ok(super::TableData {
        values: values.into(),
        shape: [descriptor.shape[0], descriptor.shape[1]],
        axes: [
            scale(files, descriptor, 0, None, 1, &mut None)?,
            scale(files, descriptor, 1, None, 1, &mut None)?,
        ],
        columns: descriptor.columns.clone(),
        domain: descriptor.domain.clone(),
    })
}

/// Voxels a 3D preview may hold: 128 MB as a half-float texture, which every supported GPU
/// can keep beside the window, and which a strided read can gather in seconds.
pub(super) const VOLUME_VOXELS: usize = 64 << 20;

/// The sampling stride for a 3D preview at most `max_edge` voxels a side and within
/// [`VOLUME_VOXELS`].
pub(super) fn volume_stride(shape: [usize; 3], max_edge: usize) -> usize {
    let by_edge = shape
        .iter()
        .max()
        .map_or(1, |n| n.div_ceil(max_edge.max(1)));
    let total: usize = shape.iter().product();
    let by_budget = (total as f64 / VOLUME_VOXELS as f64).cbrt().ceil() as usize;
    let mut stride = by_edge.max(by_budget).max(1);
    while shape.iter().map(|n| n.div_ceil(stride)).product::<usize>() > VOLUME_VOXELS {
        stride += 1;
    }
    stride
}

/// Reads a 3D preview. `slab` bounds the bytes of each read; `proceed` runs before each,
/// waiting while other reads come first, and returns false once this one is superseded.
pub(super) fn volume(
    files: &FileReads,
    descriptor: &ArrayDescriptor,
    (max_edge, slab): (usize, usize),
    encoding: Encoding,
    proceed: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Result<VolumeData, String> {
    validate(descriptor)?;
    let &[depth, height, width] = descriptor.shape.as_slice() else {
        return Err("The 3D view needs a volume.".into());
    };
    let mut axis_order = [0; 3];
    for (i, name) in ["z", "y", "x"].into_iter().enumerate() {
        axis_order[i] = descriptor
            .axes
            .iter()
            .position(|a| a.name == name)
            .ok_or("The 3D view needs a volume with x, y and z axes.")?;
    }
    let stride = volume_stride([depth, height, width], max_edge);
    let count: Vec<_> = descriptor
        .shape
        .iter()
        .map(|n| n.div_ceil(stride))
        .collect();
    let read = (&count[..], stride, slab);
    let values = volume_samples(files, descriptor, read, encoding, proceed)?;
    let statistics = statistics(&values);
    if statistics.finite_count == 0 {
        return Err("The selected volume has no valid values.".into());
    }
    let range = [statistics.min, statistics.max];
    let span = (range[1] - range[0]).max(f32::EPSILON);
    let shape = axis_order.map(|a| count[a]);
    let source_shape = axis_order.map(|a| descriptor.shape[a]);
    let scales: Vec<_> = axis_order
        .iter()
        .map(|&a| scale(files, descriptor, a, None, 1, &mut None))
        .collect::<Result<_, _>>()?;
    if scales
        .iter()
        .any(|a| a.coordinates.is_some() || a.frame != scales[0].frame || a.unit != scales[0].unit)
    {
        return Err("The 3D view needs a volume on an evenly spaced grid.".into());
    }
    let mut texels = Vec::with_capacity(values.len());
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let mut source = [0; 3];
                for (i, position) in [z, y, x].into_iter().enumerate() {
                    source[axis_order[i]] = if scales[i].spacing < 0. {
                        shape[i] - 1 - position
                    } else {
                        position
                    };
                }
                let value = values[(source[0] * count[1] + source[1]) * count[2] + source[2]];
                texels.push(
                    half::f16::from_f32(if value.is_finite() {
                        (value - range[0]) / span
                    } else {
                        f32::NAN
                    })
                    .to_bits(),
                );
            }
        }
    }
    let origin_zyx: [f64; 3] = std::array::from_fn(|i| {
        scales[i]
            .origin
            .min(scales[i].coordinate((source_shape[i] - 1) as f64))
    });
    let spacing_zyx: [f64; 3] = std::array::from_fn(|i| scales[i].spacing.abs());
    let extent_zyx: [f32; 3] =
        std::array::from_fn(|i| (spacing_zyx[i] * source_shape[i] as f64) as f32);
    Ok(VolumeData {
        id: identity(),
        source: source_identity(descriptor),
        texels: texels.into(),
        shape,
        source_shape,
        extent: [extent_zyx[2], extent_zyx[1], extent_zyx[0]],
        origin: [origin_zyx[2], origin_zyx[1], origin_zyx[0]],
        spacing: [spacing_zyx[2], spacing_zyx[1], spacing_zyx[0]],
        scalar_range: range,
        statistics,
        value_unit: descriptor.unit.clone(),
        length_unit: scales[0].unit.clone(),
        stride,
    })
}

/// Equal for every preview of one stored array, whatever its stride.
fn source_identity(descriptor: &ArrayDescriptor) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (json!(descriptor.storage).to_string(), &descriptor.shape).hash(&mut hasher);
    hasher.finish()
}

fn volume_samples(
    files: &FileReads,
    descriptor: &ArrayDescriptor,
    (count, stride, slab): (&[usize], usize, usize),
    encoding: Encoding,
    proceed: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Result<Vec<f32>, String> {
    use std::sync::{Mutex, atomic::AtomicUsize};
    use studio_core::sync::Locked;

    let total = count.iter().product();
    let mut values = vec![0.; total];
    let row = count[2];
    let plane = count[1] * row;
    let capacity = slab / if encoding == Encoding::Float32 { 4 } else { 2 };
    let planes = (capacity / plane).max(1);
    // Balance the bands when a plane cannot fit, including the last band.
    let bands = count[1].div_ceil((capacity / row).max(1));
    let rows = count[1].div_ceil(bands);
    let regions = values
        .chunks_mut(planes * plane)
        .enumerate()
        .flat_map(|(i, block)| {
            let depth = block.len() / plane;
            block
                .chunks_mut(depth * rows * row)
                .enumerate()
                .map(move |(j, output)| {
                    let height = output.len() / (depth * row);
                    let start = [i * planes, j * rows, 0];
                    (start, [depth, height, row], output)
                })
        });
    let pending = Mutex::new(Some(regions));
    let done = AtomicUsize::new(0);
    let read = || -> Result<(), String> {
        loop {
            if !proceed(done.load(Ordering::Relaxed), total) {
                return Err("Volume loading was superseded.".into());
            }
            let next = pending.locked().as_mut().and_then(Iterator::next);
            let Some((start, shape, output)) = next else {
                return Ok(());
            };
            let roi: [_; 3] = std::array::from_fn(|a| {
                [start[a] * stride, (start[a] + shape[a] - 1) * stride + 1]
            });
            let command = json!({"type":"fetch","storage":descriptor.storage,"shape":descriptor.shape,
                "roi":roi,"stride":[stride,stride,stride],"encoding":encoding});
            let samples = pixels(files, command)
                .and_then(|frame| match encoding {
                    Encoding::Float32 => frame.floats(&shape),
                    _ => frame.volume(&shape),
                })
                .inspect_err(|_| {
                    pending.locked().take();
                })?;
            output.copy_from_slice(&samples);
            done.fetch_add(output.len(), Ordering::Relaxed);
        }
    };
    // Two remote reads overlap file I/O with delivery. Both drain before the request
    // releases its storage lease, including when a slice or a new volume supersedes it.
    if encoding == Encoding::Uint16 && total > capacity {
        std::thread::scope(|scope| {
            let second = scope.spawn(read);
            let first = read();
            first.and(
                second
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            )
        })?;
    } else {
        read()?;
    }
    Ok(values)
}

pub(super) fn statistics(values: &[f32]) -> Statistics {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut mean = 0.;
    let mut m2 = 0.;
    let mut count = 0;
    for &value in values.iter().filter(|v| v.is_finite()) {
        min = min.min(value);
        max = max.max(value);
        count += 1;
        let delta = f64::from(value) - mean;
        mean += delta / count as f64;
        m2 += delta * (f64::from(value) - mean);
    }
    if count == 0 {
        return Statistics {
            min: f32::NAN,
            max: f32::NAN,
            mean: f64::NAN,
            std: f64::NAN,
            finite_count: 0,
            missing_count: values.len(),
            histogram: Vec::new(),
            window: [0., 1.],
        };
    }
    let mut histogram = vec![0u64; 256];
    let span = (max - min).max(f32::EPSILON);
    for &value in values.iter().filter(|v| v.is_finite()) {
        // Equal-width bins match the scalar interval shown by the UI's histogram axis.
        let bin = (((value - min) / span * 256.).floor() as usize).min(255);
        histogram[bin] += 1;
    }
    let percentile = |fraction: f64| {
        let mut seen = 0;
        let target = (count as f64 * fraction).ceil() as u64;
        for (bin, n) in histogram.iter().enumerate() {
            seen += n;
            if seen >= target {
                return (min + span * (bin as f32 + 0.5) / 256.).clamp(min, max);
            }
        }
        max
    };
    let low = percentile(0.005);
    let high = percentile(0.995);
    let window = [
        low,
        if high > low {
            high
        } else {
            low + low.abs().max(1.) * 0.01
        },
    ];
    Statistics {
        min,
        max,
        mean,
        std: (m2 / count as f64).sqrt(),
        finite_count: count,
        missing_count: values.len() - count,
        histogram,
        window,
    }
}
