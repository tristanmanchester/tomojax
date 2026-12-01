//! Write a volume's side views, or time its coronal and sagittal planes as the worker reads
//! them: `side_views build FILE DATASET` or `side_views time FILE DATASET STRIDE`.
use std::time::Instant;
use tomojax_io::pixels::{PlaneCache, fetch, views};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [action, path, dataset, rest @ ..] = args.as_slice() else {
        anyhow::bail!("usage: side_views build|time FILE DATASET [STRIDE]");
    };
    if action == "build" {
        let started = Instant::now();
        let built = views::build(path.as_ref(), dataset)?;
        println!("built {built} in {:.1} s", started.elapsed().as_secs_f64());
        return Ok(());
    }
    let stride: usize = rest.first().map_or(Ok(4), |s| s.parse())?;
    let shape: Vec<usize> = hdf5::File::open(path)?.dataset(dataset)?.shape();
    for (name, fixed) in [("coronal", 1), ("sagittal", 2)] {
        let mut roi: Vec<[usize; 2]> = shape.iter().map(|&n| [0, n]).collect();
        roi[fixed] = [shape[fixed] / 2 + 3, shape[fixed] / 2 + 4];
        let mut strides = vec![stride; 3];
        strides[fixed] = 1;
        let request = serde_json::json!({
            "storage": {"type": "hdf5", "path": path, "dataset": dataset},
            "shape": shape, "roi": roi, "stride": strides, "encoding": "float32",
        });
        let started = Instant::now();
        let (reply, _) = fetch(&serde_json::from_value(request)?, &PlaneCache::default())?;
        println!(
            "{name}: {:.2} s, shape {}, averaged {}",
            started.elapsed().as_secs_f64(),
            reply["shape"],
            reply["averaged"]
        );
    }
    Ok(())
}
