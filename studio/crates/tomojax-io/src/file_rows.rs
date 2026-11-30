//! Overlap independent short reads of rows from one immutable file.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::thread;

pub(crate) fn read<T: Copy + Send>(
    file: &File,
    offsets: &[u64],
    columns: usize,
    stride: usize,
    bytes: usize,
    zero: T,
    convert: impl Fn(&[u8]) -> T + Sync,
) -> std::io::Result<Vec<T>> {
    let mut data = vec![zero; offsets.len() * columns];
    // Overlap NFS round trips while keeping enough reads per lane to amortize a thread.
    // Single samples, as across a contiguous volume, are all latency: use more lanes.
    let lanes = if columns == 1 { 128 } else { 32 };
    let per_thread = offsets.len().div_ceil(lanes).max(64);
    thread::scope(|scope| {
        let mut tasks = Vec::new();
        let convert = &convert;
        for (starts, output) in offsets
            .chunks(per_thread)
            .zip(data.chunks_mut(per_thread * columns))
        {
            tasks.push(thread::Builder::new().spawn_scoped(scope, move || {
                let mut row = vec![0; (columns - 1) * stride + bytes];
                for (&offset, samples) in starts.iter().zip(output.chunks_exact_mut(columns)) {
                    file.read_exact_at(&mut row, offset)?;
                    for (dest, bytes) in samples
                        .iter_mut()
                        .zip(row.chunks(bytes).step_by(stride / bytes))
                    {
                        *dest = convert(bytes);
                    }
                }
                std::io::Result::Ok(())
            })?);
        }
        for task in tasks {
            task.join().expect("row reader panicked")?;
        }
        std::io::Result::Ok(())
    })?;
    Ok(data)
}
