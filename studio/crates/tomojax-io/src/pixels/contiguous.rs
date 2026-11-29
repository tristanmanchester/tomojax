//! A plane across a contiguous volume, such as a coronal or sagittal plane of a
//! reconstruction stored slice after slice, is many short reads at known offsets.
//! HDF5 issues them one after another; over NFS each waits a round trip, so a
//! sagittal plane of a full DIAD volume took a minute. Issued from many threads,
//! the round trips overlap.
use super::{Selection, rows::gather, sec2};

/// Fewer reads than this are quicker through HDF5 than through threads.
const MIN_READS: usize = 64;

pub(super) fn read<T: Copy + Send + From<u8> + From<u16> + From<f32>>(
    data: &hdf5::Dataset,
    s: &Selection,
) -> Option<Vec<T>> {
    let &[_, height, width] = s.shape.as_slice() else {
        return None;
    };
    if data.layout() != hdf5::dataset::Layout::Contiguous
        || !data.dcpl().ok()?.get_filters().ok()?.is_empty()
    {
        return None;
    }
    let file = data.file().ok()?;
    if file.create_plist().ok()?.get_userblock().ok()? != 0 {
        return None;
    }
    let dtype = data.dtype().ok()?;
    if !(dtype.is::<u16>() || dtype.is::<f32>() || dtype.is::<u8>()) {
        return None;
    }
    let base = data.offset()?;
    let element = dtype.size() as u64;
    let pitch = [
        height as u64 * width as u64 * element,
        width as u64 * element,
    ];
    // Each read is one stored row along the last axis, or one sample when that axis
    // is fixed: a sagittal plane reads one value per row.
    let columns = s.count[2];
    let row_span = (columns - 1) * s.stride[2] + 1;
    if row_span as u64 * element > 256 << 10 {
        return None;
    }
    let reads = s.count[0] * s.count[1];
    if reads < MIN_READS || columns > 1 && reads * columns < 4 * row_span {
        return None;
    }
    let mut offsets = Vec::with_capacity(reads);
    for i in 0..s.count[0] {
        let z = (s.start[0] + i * s.stride[0]) as u64;
        for j in 0..s.count[1] {
            let y = (s.start[1] + j * s.stride[1]) as u64;
            offsets.push(base + z * pitch[0] + y * pitch[1] + s.start[2] as u64 * element);
        }
    }
    let fd = sec2::descriptor(&file)?;
    if dtype.is::<u16>() {
        gather(&fd, &offsets, columns, s.stride[2], |b| {
            u16::from_ne_bytes(b).into()
        })
    } else if dtype.is::<f32>() {
        gather(&fd, &offsets, columns, s.stride[2], |b| {
            f32::from_ne_bytes(b).into()
        })
    } else {
        gather(&fd, &offsets, columns, s.stride[2], |[b]| b.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coronal_and_sagittal_planes_of_a_contiguous_volume_match_hdf5() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("volume.h5");
        let values = ndarray::Array3::from_shape_fn((97, 41, 53), |(z, y, x)| {
            (z * 10_000 + y * 100 + x) as f32
        });
        hdf5::File::create(&path)
            .unwrap()
            .new_dataset_builder()
            .with_data(&values)
            .create("data")
            .unwrap();
        let file = hdf5::File::open(&path).unwrap();
        let data = file.dataset("data").unwrap();
        assert_eq!(data.layout(), hdf5::dataset::Layout::Contiguous);
        for (start, count, stride) in [
            // Coronal at y = 7, every z from the second and every second x.
            ([1, 7, 0], [96, 1, 27], [1, 1, 2]),
            // Sagittal at x = 11, every z and every second y.
            ([0, 0, 11], [97, 21, 1], [1, 2, 1]),
        ] {
            let s = Selection {
                shape: vec![97, 41, 53],
                start: start.to_vec(),
                count: count.to_vec(),
                stride: stride.to_vec(),
            };
            let fast: Vec<f32> = read(&data, &s).expect("the threaded read applies");
            let expected: Vec<f32> = data
                .read_slice::<f32, _, ndarray::IxDyn>(s.slab(&s.stride, &s.count))
                .unwrap()
                .into_raw_vec_and_offset()
                .0;
            assert_eq!(fast, expected, "{start:?} {count:?} {stride:?}");
        }
    }
}
