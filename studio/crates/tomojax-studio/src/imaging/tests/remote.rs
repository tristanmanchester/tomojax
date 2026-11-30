use super::*;
use crate::imaging::PlanePriority;
use std::path::{Path, PathBuf};
use studio_core::engine::{Engine, EngineEvent};

fn worker(relay: &[String]) -> Engine {
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON").unwrap();
    Engine::spawn_through(PathBuf::from(python), relay, Arc::new(|| {})).unwrap()
}

pub(super) fn advance(imaging: &mut Imaging, engine: &mut Engine) -> bool {
    for event in engine.poll() {
        match event {
            EngineEvent::Reply { response, stale } => {
                imaging.worker_reply(response, stale);
            }
            EngineEvent::Disconnected { .. } => {
                imaging.disconnected();
                return false;
            }
            _ => {}
        }
    }
    imaging.dispatch(engine, &[Some([-2., 2.]); 8], PlanePriority::Main(1));
    imaging.poll();
    true
}

fn fixtures(directory: &Path) -> (ArrayDescriptor, ArrayDescriptor, ArrayDescriptor) {
    let shape = [4, 51, 73];
    let path = directory.join("ramp.npy");
    npy(&path, shape, true);
    let mut npy = descriptor(
        Storage::Npy {
            path: path.to_string_lossy().into(),
            artifact: None,
        },
        shape,
    );
    let coordinate_path = directory.join("z.npy");
    let mut coords = npyz::WriteOptions::new()
        .default_dtype()
        .shape(&[4])
        .writer(File::create(&coordinate_path).unwrap())
        .begin_nd()
        .unwrap();
    for value in [8.5f64, 6.75, 2., -0.125] {
        coords.push(&value).unwrap();
    }
    coords.finish().unwrap();
    npy.axes[0].coordinates = Coordinates::Coordinates {
        values: Storage::Npy {
            path: coordinate_path.to_string_lossy().into(),
            artifact: None,
        },
    };
    npy.axes[1].coordinates = Coordinates::Uniform {
        origin: 5.,
        spacing: -0.5,
    };
    let path = directory.join("ramp.h5");
    {
        // Other tests fork workers while this private fixture is written. A forked
        // HDF5 descriptor can retain a writer lock after this scope closes.
        let file = hdf5::File::with_options()
            .with_fapl(|p| p.file_locking(false))
            .create(&path)
            .unwrap();
        let mut detector = vec![0f32; 51 * 73];
        detector[74] = 1.; // An impulse between the displayed sample centers.
        file.new_dataset::<f32>()
            .shape([51, 73])
            .create("lines")
            .unwrap()
            .write_raw(&detector)
            .unwrap();
        file.new_dataset::<f32>()
            .shape(shape)
            .chunk([1, 17, 10])
            .create("plane")
            .unwrap()
            .write_raw(&ramp(shape))
            .unwrap();
    }
    let hdf = descriptor(
        Storage::Hdf5 {
            path: path.to_string_lossy().into(),
            dataset: "plane".into(),
        },
        shape,
    );
    let lines = descriptor(
        Storage::Hdf5 {
            path: path.to_string_lossy().into(),
            dataset: "lines".into(),
        },
        [51, 1, 73],
    );
    (npy, hdf, lines)
}

#[test]
#[ignore = "requires TOMOJAX_TEST_PYTHON with the real worker"]
fn the_main_pane_gets_its_first_picture_before_transverse_and_volume_reads() {
    let directory = tempfile::tempdir().unwrap();
    let (_, data, _) = fixtures(directory.path());
    let mut engine = worker(&[]);
    let mut images = Imaging::default();
    images.bind(&engine);
    let until = Instant::now() + Duration::from_secs(15);
    while engine.lifecycle() != &studio_core::engine::Lifecycle::Ready {
        engine.poll();
        assert!(Instant::now() < until);
        std::thread::sleep(Duration::from_millis(1));
    }
    images.request_plane(2, data.clone(), 1, 12, 64).unwrap();
    images.request_plane(1, data.clone(), 0, 2, 64).unwrap();
    images
        .request_volume(
            8,
            data,
            (32, 256 << 10),
            studio_core::pixels::Encoding::Uint16,
        )
        .unwrap();
    let before = engine.pending_count();
    images.dispatch(&mut engine, &[], PlanePriority::Main(1));
    assert_eq!(engine.pending_count(), before + 1);
    while [1, 2, 8]
        .iter()
        .any(|&s| images.status(s) != &ImagingStatus::Ready)
    {
        assert!(advance(&mut images, &mut engine) && Instant::now() < until);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(images.timings().front().unwrap().slot, 1);
    engine.drain_shutdown(Duration::from_secs(3));
}

#[test]
#[ignore = "requires TOMOJAX_TEST_PYTHON with the real worker"]
fn fetched_planes_match_native_npy_and_hdf5_bit_for_bit() {
    let directory = tempfile::tempdir().unwrap();
    let (npy, hdf, lines) = fixtures(directory.path());
    let mut engine = worker(&[]);
    let mut images = Imaging::default();
    images.bind(&engine);
    images
        .request_volume(
            8,
            hdf.clone(),
            (32, 256 << 10),
            studio_core::pixels::Encoding::Uint16,
        )
        .unwrap();
    images.request_plane(1, npy.clone(), 0, 0, 32).unwrap();
    // Scroll before polling either completion. Both slots must retain their registration.
    for desc in [&npy, &hdf] {
        for axis in 0..3 {
            let expected = reader::plane(&engine.files(), desc, axis, 2, 32).unwrap();
            images.request_plane(1, desc.clone(), axis, 2, 32).unwrap();
            let until = Instant::now() + Duration::from_secs(15);
            while !matches!(images.status(1), ImagingStatus::Ready) {
                assert!(advance(&mut images, &mut engine));
                assert!(
                    !matches!(images.status(1), ImagingStatus::Error(_)),
                    "{:?}",
                    images.status(1)
                );
                assert!(Instant::now() < until, "{:?}", images.status(1));
                std::thread::sleep(Duration::from_millis(1));
            }
            let actual = images.plane(1).unwrap();
            assert!(actual.lossless);
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(actual.fixed, expected.fixed);
            if std::ptr::eq(desc, &npy) && axis == 2 {
                assert_eq!(
                    actual.axes[0].coordinates.as_deref(),
                    Some([8.5, 2.].as_slice())
                );
                assert_eq!(actual.axes[1].spacing, -1.);
                assert_eq!(actual.fixed.last().unwrap().coordinate, -1.);
            }
            assert!(
                actual
                    .values
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.values.iter().map(|x| x.to_bits()))
            );
        }
    }
    assert!(images.volume(8).is_some());
    images.request_plane(2, lines, 1, 0, 32).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while images.status(2) != &ImagingStatus::Ready {
        assert!(
            advance(&mut images, &mut engine) && Instant::now() < deadline,
            "{:?}",
            images.status(2)
        );
    }
    let sinogram = images.plane(2).unwrap();
    assert_eq!((sinogram.shape, sinogram.stride), ([17, 25], 3));
    assert_eq!(sinogram.fixed.last().unwrap().coordinate, 4.);
    // The impulse at source (1, 1) falls between display texels after decimation.
    let cursor = [1.5 / 73., 1.5 / 51.];
    assert_eq!(sinogram.probe(cursor), Some(([0, 0], 0.)));
    assert_eq!(sinogram.probe([0.05, 0.08]), Some(([3, 3], 0.)));
    assert_eq!(sinogram.axes[1].coordinate(1.), -0.5);
    // Crop a strided irregular view axis and a signed regular detector axis.
    let selection = studio_core::pixels::PlaneSelection::for_region(
        &npy.shape,
        2,
        2,
        4,
        Some([[1, 4], [13, 19]]),
    )
    .unwrap();
    let p = reader::registered_plane(
        &engine.files(),
        &npy,
        (2, 2),
        &selection,
        vec![f32::NAN; 6],
        true,
        &mut Default::default(),
    )
    .unwrap();
    assert_eq!(
        p.axes[0].coordinates.as_deref(),
        Some([6.75, -0.125].as_slice())
    );
    assert_eq!((p.axes[1].origin, p.axes[1].spacing), (-1.5, -1.));
    assert_eq!(p.statistics.missing_count, 6);
    assert_eq!(p.probe([0.3, 0.7]), None);
    engine.drain_shutdown(Duration::from_secs(3));
}

#[test]
#[ignore = "requires TOMOJAX_TEST_PYTHON and tools/slowlink.py"]
fn killing_slowlink_mid_scroll_retires_old_frames() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ramp.npy");
    let shape = [8, 128, 128];
    npy(&path, shape, false);
    let desc = descriptor(
        Storage::Npy {
            path: path.to_string_lossy().into(),
            artifact: None,
        },
        shape,
    );
    let link = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tools/slowlink.py");
    let mut engine = worker(&[
        link.to_string_lossy().into(),
        "--kill-after".into(),
        "6".into(),
    ]);
    let mut images = Imaging::default();
    images.bind(&engine);
    let until = Instant::now() + Duration::from_secs(15);
    let mut shown = 0;
    let mut index = 0;
    loop {
        images
            .request_plane(1, desc.clone(), 0, index, 128)
            .unwrap();
        if !advance(&mut images, &mut engine) {
            break;
        }
        if images.plane(1).is_some() {
            shown += 1;
        }
        index = (index + 1) % 8;
        assert!(Instant::now() < until);
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(shown > 0);
    assert!(images.plane(1).is_none());
    // Reuse the same slot, path and channel with a new worker whose request IDs start over.
    let mut replacement = worker(&[]);
    images.request_plane(1, desc, 0, 7, 128).unwrap();
    let until = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(advance(&mut images, &mut replacement));
        if let Some(plane) = images.plane(1) {
            assert_eq!(plane.index, 7);
        }
        if matches!(images.status(1), ImagingStatus::Ready) {
            break;
        }
        assert!(Instant::now() < until);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(images.plane(1).unwrap().sample(0, 0), Some(700.));
    replacement.drain_shutdown(Duration::from_secs(3));
}

/// A 3D preview arrives coarse at once and refines to the pane's size while the main pane
/// keeps getting its planes. Set `TOMOJAX_TEST_LINK=slow` for the 1.2 MB/s relay and
/// `TOMOJAX_TEST_VOLUME` to a registered array descriptor (JSON) to measure a real volume.
/// The volume `TOMOJAX_TEST_VOLUME` describes, or a synthetic 48 × 640 × 640 one.
fn measured_volume(directory: &Path) -> ArrayDescriptor {
    if let Some(path) = std::env::var_os("TOMOJAX_TEST_VOLUME") {
        return serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    }
    let path = directory.join("volume.npy");
    let shape = [48, 640, 640];
    npy(&path, shape, false);
    let storage = Storage::Npy {
        path: path.to_string_lossy().into(),
        artifact: None,
    };
    descriptor(storage, shape)
}

/// tools/slowlink.py at 1.2 MB/s with 27 ms each way, as a relay for the worker.
fn slow_link() -> Vec<String> {
    let link = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tools/slowlink.py");
    [
        &*link.to_string_lossy(),
        "--rate",
        "1200000",
        "--delay-ms",
        "27",
    ]
    .map(String::from)
    .to_vec()
}

#[test]
#[ignore = "requires TOMOJAX_TEST_PYTHON with the real worker"]
fn a_3d_preview_refines_without_holding_back_the_main_pane() {
    let directory = tempfile::tempdir().unwrap();
    let desc = measured_volume(directory.path());
    let slow = std::env::var("TOMOJAX_TEST_LINK").is_ok_and(|v| v == "slow");
    let relay = if slow { slow_link() } else { vec![] };
    let mut engine = worker(&relay);
    let mut images = Imaging::default();
    images.bind(&engine);
    let until = Instant::now() + Duration::from_secs(60);
    while engine.lifecycle() != &studio_core::engine::Lifecycle::Ready {
        engine.poll();
        assert!(Instant::now() < until);
        std::thread::sleep(Duration::from_millis(1));
    }
    let depth = desc.shape[0];
    let encoding = studio_core::pixels::Encoding::Uint16;
    let started = Instant::now();
    images
        .request_plane(1, desc.clone(), 0, depth / 2, 512)
        .unwrap();
    images
        .request_volume(8, desc.clone(), (2048, 256 << 10), encoding)
        .unwrap();
    // Each pass the preview reaches, and each plane the main pane waits for meanwhile.
    let (mut passes, mut waits) = (vec![], vec![]);
    let (mut index, mut asked) = (depth / 2, Instant::now());
    let limit = Duration::from_secs(if slow { 600 } else { 120 });
    loop {
        assert!(advance(&mut images, &mut engine));
        if let Some(volume) = images.volume(8)
            && passes
                .last()
                .is_none_or(|&(stride, _)| stride != volume.stride)
        {
            passes.push((volume.stride, started.elapsed()));
            eprintln!(
                "3D preview at 1:{} after {:?}",
                volume.stride,
                started.elapsed()
            );
        }
        // Each plane once, so every wait is a read from the worker, not the cache.
        if waits.len() < depth
            && images.status(1) == &ImagingStatus::Ready
            && images.plane(1).is_some_and(|p| p.index == index)
        {
            waits.push(asked.elapsed());
            index = (index + 7) % depth;
            asked = Instant::now();
            images
                .request_plane(1, desc.clone(), 0, index, 512)
                .unwrap();
        }
        if images.status(8) == &ImagingStatus::Ready || started.elapsed() > limit {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    // From asking for a plane to its exact values on screen, while the preview refined.
    waits.sort();
    eprintln!(
        "planes while refining: {} read, median {:?}, max {:?}; passes {passes:?}",
        waits.len(),
        waits.get(waits.len() / 2),
        waits.last(),
    );
    assert_eq!(
        images.status(8),
        &ImagingStatus::Ready,
        "the preview finished"
    );
    assert!(passes.len() >= 2, "it arrived coarse first: {passes:?}");
    assert!(waits.len() > 3, "the main pane kept getting planes");
    engine.drain_shutdown(Duration::from_secs(3));
}
