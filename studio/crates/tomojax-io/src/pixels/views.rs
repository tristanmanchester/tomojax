//! Side views: a large volume averaged over 2 × 2 × 2 and 4 × 4 × 4 voxels and stored
//! with x outermost, so a sagittal plane (fixed x) is one contiguous read.
//!
//! A volume stored slice after slice, `(z, y, x)`, gives its axial planes in a few long
//! reads and its coronal planes one stored row per read, but its sagittal planes one sample
//! per read. Over Diamond's NFS mount a sagittal plane of a 2160 × 2560 × 2560
//! reconstruction at a pane's sampling was about 600,000 separate 4-byte reads, 27 s,
//! against 1 s for a coronal plane. A job therefore writes `<volume file>.views.h5` beside a
//! large volume: datasets `level2` and `level4`, each `(x, z, y)` and contiguous, holding the
//! mean of the finite voxels in each block (NaN where there are none). The file records the
//! source's size and modification time and is ignored once they differ.
use super::{Selection, sec2};
use anyhow::{Context, Result};
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

/// Coarser first: a request takes the coarsest level its sampling allows.
const FACTORS: [usize; 2] = [4, 2];
/// Smaller volumes read their sagittal planes quickly enough without a second copy.
const MIN_BYTES: u64 = 1 << 30;
/// Source slices read and averaged together; a multiple of every factor, so no block
/// straddles two slabs.
const SLAB: usize = 64;
/// Source slices whose level rows are written together, so each x column of a level is
/// written in pieces of `BATCH / factor` rows rather than many short writes.
const BATCH: usize = 4 * SLAB;

/// Where the side views of `source` are kept.
pub fn sidecar(source: &Path) -> PathBuf {
    let mut name = source.file_name().unwrap_or_default().to_owned();
    name.push(".views.h5");
    source.with_file_name(name)
}

fn identity(source: &Path) -> Result<[i64; 3]> {
    let meta = std::fs::metadata(source)?;
    Ok([meta.len() as i64, meta.mtime(), meta.mtime_nsec()])
}

/// Write the side views of a large 3-D float volume beside its file. Returns whether it
/// wrote them: a smaller or non-float dataset needs none.
pub fn build(source: &Path, dataset: &str) -> Result<bool> {
    let file = crate::open_to_read(source)?;
    let data = file.dataset(dataset)?;
    let large = data.shape().len() == 3
        && data.dtype()?.is::<f32>()
        && (data.size() * size_of::<f32>()) as u64 >= MIN_BYTES;
    if large {
        write(source, dataset, &data)?;
    }
    Ok(large)
}

fn write(source: &Path, dataset: &str, data: &hdf5::Dataset) -> Result<()> {
    let [depth, height, width] = <[usize; 3]>::try_from(data.shape().as_slice())
        .map_err(|_| anyhow::anyhow!("side views need a 3-D volume"))?;
    let levels = FACTORS.map(|f| [depth, height, width].map(|n| n.div_ceil(f)));
    let target = sidecar(source);
    let partial = target.with_file_name(format!(
        ".{}.partial",
        target.file_name().unwrap_or_default().to_string_lossy()
    ));
    let offsets = {
        let views = hdf5::File::create(&partial)?;
        views
            .new_attr::<i64>()
            .shape(3)
            .create("source")?
            .write(&identity(source)?)?;
        views
            .new_attr::<hdf5::types::VarLenUnicode>()
            .create("dataset")?
            .write_scalar(&dataset.parse::<hdf5::types::VarLenUnicode>()?)?;
        let mut offsets = Vec::new();
        for (factor, [lz, ly, lx]) in FACTORS.iter().zip(levels) {
            let set = views
                .new_dataset::<f32>()
                .no_chunk()
                .alloc_time(Some(hdf5::plist::dataset_create::AllocTime::Early))
                .fill_time(hdf5::plist::dataset_create::FillTime::Never)
                .shape([lx, lz, ly])
                .create(format!("level{factor}").as_str())?;
            set.new_attr::<u64>()
                .create("factor")?
                .write_scalar(&(*factor as u64))?;
            offsets.push(set.offset().context("side views need contiguous storage")?);
        }
        offsets
    };
    let out = File::options().write(true).open(&partial)?;
    let source_file = super::sec2::descriptor(&data.file()?);
    let raw = data
        .offset()
        .filter(|_| data.filters().is_empty())
        .zip(source_file.as_ref());
    let [l4, l2] = levels;
    let [at4, at2] = <[u64; 2]>::try_from(offsets).expect("one offset per level");
    for b0 in (0..depth).step_by(BATCH) {
        let batch = BATCH.min(depth - b0);
        // Each level's rows for this batch, laid out [x, row, y] so each x column is one write.
        let rows = [batch.div_ceil(2), batch.div_ceil(4)];
        let mut fine = vec![f32::NAN; l2[2] * rows[0] * l2[1]];
        let mut coarse = vec![f32::NAN; l4[2] * rows[1] * l4[1]];
        for z0 in (b0..b0 + batch).step_by(SLAB) {
            let slices = SLAB.min(depth - z0);
            let slab = match raw {
                Some((offset, file)) => read_rows(file, offset, z0, slices, height * width)?,
                None => {
                    data.read_slice::<f32, _, ndarray::Ix3>(ndarray::s![z0..z0 + slices, .., ..])?
                        .into_raw_vec_and_offset()
                        .0
                }
            };
            let sums = block_sums(&slab, [slices, height, width], [l2[1], l2[2]]);
            let halves = coarser(&sums, [l2[1], l2[2]], [l4[1], l4[2]]);
            means(&sums, (z0 - b0) / 2, rows[0], [l2[1], l2[2]], &mut fine);
            means(&halves, (z0 - b0) / 4, rows[1], [l4[1], l4[2]], &mut coarse);
        }
        for (factor, level, values, offset, n) in
            [(2, l2, &fine, at2, rows[0]), (4, l4, &coarse, at4, rows[1])]
        {
            let [lz, ly, lx] = level;
            let row0 = b0 / factor;
            for x in 0..lx {
                let bytes: Vec<u8> = values[x * n * ly..][..n * ly]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                let at = offset + ((x * lz + row0) * ly * size_of::<f32>()) as u64;
                out.write_all_at(&bytes, at)?;
            }
        }
    }
    out.sync_all()?;
    drop(out);
    std::fs::rename(&partial, &target)?;
    Ok(())
}

/// Read `count` whole stored slices from `first` of a contiguous dataset on many threads.
fn read_rows(
    file: &File,
    offset: u64,
    first: usize,
    count: usize,
    slice: usize,
) -> Result<Vec<f32>> {
    let mut values = vec![0f32; count * slice];
    let parts = 16.min(count);
    let per = count.div_ceil(parts) * slice;
    std::thread::scope(|scope| {
        let tasks: Vec<_> = values
            .chunks_mut(per)
            .enumerate()
            .map(|(i, part)| {
                scope.spawn(move || {
                    let at = offset + ((first * slice + i * per) * size_of::<f32>()) as u64;
                    // SAFETY: f32 has no invalid bit patterns and the slice is exclusively ours.
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            part.as_mut_ptr().cast::<u8>(),
                            size_of_val(part),
                        )
                    };
                    file.read_exact_at(bytes, at)
                })
            })
            .collect();
        tasks
            .into_iter()
            .try_for_each(|t| t.join().expect("slice reader panicked"))
    })?;
    Ok(values)
}

/// Sums and counts of the finite voxels in each 2 × 2 × 2 block of a slab
/// (`[slices, height, width]`), one `[ly, lx]` plane per level row.
fn block_sums(
    slab: &[f32],
    [slices, height, width]: [usize; 3],
    [ly, lx]: [usize; 2],
) -> Vec<(Vec<f64>, Vec<u32>)> {
    let mut rows = vec![(vec![0.; ly * lx], vec![0; ly * lx]); slices.div_ceil(2)];
    std::thread::scope(|scope| {
        // One thread per level row: rows never share accumulators.
        for (row, (sum, count)) in rows.iter_mut().enumerate() {
            scope.spawn(move || {
                for z in 2 * row..(2 * row + 2).min(slices) {
                    for y in 0..height {
                        let line = &slab[(z * height + y) * width..][..width];
                        let out = (y / 2) * lx;
                        for (x, &v) in line.iter().enumerate() {
                            if v.is_finite() {
                                sum[out + x / 2] += f64::from(v);
                                count[out + x / 2] += 1;
                            }
                        }
                    }
                }
            });
        }
    });
    rows
}

/// The 2 × 2 × 2 block sums of the level-2 sums: the 4 × 4 × 4 sums of the voxels.
fn coarser(
    fine: &[(Vec<f64>, Vec<u32>)],
    [fy, fx]: [usize; 2],
    [ly, lx]: [usize; 2],
) -> Vec<(Vec<f64>, Vec<u32>)> {
    fine.chunks(2)
        .map(|pair| {
            let mut sum = vec![0.; ly * lx];
            let mut count = vec![0; ly * lx];
            for (s, c) in pair {
                for y in 0..fy {
                    for x in 0..fx {
                        let to = (y / 2) * lx + x / 2;
                        sum[to] += s[y * fx + x];
                        count[to] += c[y * fx + x];
                    }
                }
            }
            (sum, count)
        })
        .collect()
}

/// Write the means of `sums` into rows `first..` of a batch laid out `[x, row, y]`.
fn means(
    sums: &[(Vec<f64>, Vec<u32>)],
    first: usize,
    rows: usize,
    [ly, lx]: [usize; 2],
    out: &mut [f32],
) {
    for (row, (sum, count)) in sums.iter().enumerate() {
        for y in 0..ly {
            for x in 0..lx {
                let n = count[y * lx + x];
                if n > 0 {
                    out[(x * rows + first + row) * ly + y] =
                        (sum[y * lx + x] / f64::from(n)) as f32;
                }
            }
        }
    }
}

/// A sagittal plane from the side views of `source`, as means over `factor`³ voxels, when
/// the request samples at least that sparsely. `None` reads the volume itself.
pub(super) fn plane(source: &Path, dataset: &str, s: &Selection) -> Option<(Vec<f32>, usize)> {
    let [depth, height, width] = <[usize; 3]>::try_from(s.shape.as_slice()).ok()?;
    if s.count[2] != 1 {
        return None;
    }
    let factor = *FACTORS
        .iter()
        .find(|&&f| f <= s.stride[0].min(s.stride[1]))?;
    let path = sidecar(source);
    if !path.is_file() {
        return None;
    }
    let views = crate::open_to_read(&path).ok()?;
    let recorded: Vec<i64> = views.attr("source").ok()?.read_raw().ok()?;
    let name: hdf5::types::VarLenUnicode = views.attr("dataset").ok()?.read_scalar().ok()?;
    if recorded != identity(source).ok()? || name.as_str() != dataset {
        return None;
    }
    let [lz, ly, lx] = [depth, height, width].map(|n| n.div_ceil(factor));
    let offset = views.dataset(&format!("level{factor}")).ok()?.offset()?;
    let file = sec2::descriptor(&views)?;
    let level = |a: usize, limit: usize| -> Vec<usize> {
        (0..s.count[a])
            .map(|k| ((s.start[a] + k * s.stride[a]) / factor).min(limit - 1))
            .collect()
    };
    let (zs, ys) = (level(0, lz), level(1, ly));
    let x = (s.start[2] / factor).min(lx - 1);
    // The plane's rows from the first to the last asked for, in one read.
    let (first, last) = (*zs.first()?, *zs.last()?);
    let mut bytes = vec![0u8; (last - first + 1) * ly * size_of::<f32>()];
    let at = offset + ((x * lz + first) * ly * size_of::<f32>()) as u64;
    file.read_exact_at(&mut bytes, at).ok()?;
    let value = |z: usize, y: usize| {
        let i = ((z - first) * ly + y) * size_of::<f32>();
        f32::from_ne_bytes(bytes[i..i + 4].try_into().expect("four bytes"))
    };
    Some((
        zs.iter()
            .flat_map(|&z| ys.iter().map(move |&y| (z, y)))
            .map(|(z, y)| value(z, y))
            .collect(),
        factor,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sagittal_planes_are_the_block_means_of_the_stored_volume() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("volume.nxs");
        // Deeper than one batch of slabs, with a partial last slab.
        let (nz, ny, nx) = (301, 45, 67);
        let values = ndarray::Array3::from_shape_fn((nz, ny, nx), |(z, y, x)| {
            if (z, y, x) == (3, 4, 12) {
                f32::NAN
            } else {
                (z * 10_000 + y * 100 + x) as f32
            }
        });
        hdf5::File::create(&path)
            .unwrap()
            .new_dataset_builder()
            .with_data(&values)
            .create("data")
            .unwrap();
        // Below the size that needs them, a volume gets no side views; write them anyway.
        assert!(!build(&path, "data").unwrap());
        let file = hdf5::File::open(&path).unwrap();
        write(&path, "data", &file.dataset("data").unwrap()).unwrap();
        drop(file);
        let selection = |start: [usize; 3], count: [usize; 3], stride: [usize; 3]| Selection {
            shape: vec![nz, ny, nx],
            start: start.to_vec(),
            count: count.to_vec(),
            stride: stride.to_vec(),
        };
        for (start, count, stride, expected_factor) in [
            // Every 4th voxel at x = 13, from the level averaged over 4, past a NaN voxel.
            ([0, 0, 13], [76, 12, 1], [4, 4, 1], 4),
            // Every 2nd z and 3rd y from z = 1 at x = 66, from the level averaged over 2.
            ([1, 5, 66], [150, 14, 1], [2, 3, 1], 2),
        ] {
            let (got, factor) =
                plane(&path, "data", &selection(start, count, stride)).expect("side views apply");
            assert_eq!(factor, expected_factor);
            let mut k = 0;
            for i in 0..count[0] {
                for j in 0..count[1] {
                    let at = [start[0] + i * stride[0], start[1] + j * stride[1], start[2]];
                    let block = at.map(|p| p / factor * factor);
                    let mut finite = Vec::new();
                    for z in block[0]..(block[0] + factor).min(nz) {
                        for y in block[1]..(block[1] + factor).min(ny) {
                            for x in block[2]..(block[2] + factor).min(nx) {
                                let v = values[(z, y, x)];
                                if v.is_finite() {
                                    finite.push(f64::from(v));
                                }
                            }
                        }
                    }
                    let mean = finite.iter().sum::<f64>() / finite.len() as f64;
                    assert!((f64::from(got[k]) - mean).abs() < 1e-3, "{at:?}");
                    k += 1;
                }
            }
        }
        // Coronal planes, and a sagittal plane sampling every voxel, read the volume itself.
        assert!(plane(&path, "data", &selection([0, 9, 0], [18, 1, 17], [4, 1, 4])).is_none());
        let fine = selection([0, 0, 11], [301, 45, 1], [1, 1, 1]);
        assert!(plane(&path, "data", &fine).is_none());
        // A rewritten volume no longer matches its side views.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let file = hdf5::File::open_rw(&path).unwrap();
        file.dataset("data").unwrap().write(&values).unwrap();
        drop(file);
        let sagittal = selection([0, 0, 11], [18, 12, 1], [4, 4, 1]);
        assert!(plane(&path, "data", &sagittal).is_none());
    }
}
