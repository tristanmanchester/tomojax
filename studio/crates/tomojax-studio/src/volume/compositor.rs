//! Rune remains the window/input/layout owner; scientific pixels share its wgpu device.
use rune::compose::{Compositor, DeviceKey, Frame};
use std::collections::{HashMap, HashSet};

use crate::imaging::{DisplaySettings, PlaneData};

use super::{
    RenderItem,
    gpu::{ImageTexture, Pipelines},
    ray::{GpuFrame, VolumeGpu},
};

struct Resources {
    key: DeviceKey,
    pipes: Pipelines,
    planes: HashMap<(u32, bool), ImageTexture>,
    volumes: HashMap<u32, VolumeGpu>,
}

impl Resources {
    /// Readies each item's GPU resources for this frame and drops those no longer drawn;
    /// true while a volume still needs frames.
    fn prepare_items<S>(
        &mut self,
        frame: &mut Frame<'_, S>,
        items: &[RenderItem],
        sites: &HashMap<u32, [f32; 4]>,
        rest_ms: Option<f32>,
    ) -> bool {
        let mut uploading = false;
        let (mut planes, mut volumes) = (HashSet::new(), HashSet::new());
        for item in items {
            match item {
                RenderItem::Plane {
                    mark,
                    data,
                    display,
                } => {
                    if !sites.contains_key(mark) {
                        continue;
                    }
                    self.prepare_plane(frame, *mark, data, display, &mut planes);
                }
                RenderItem::Volume {
                    mark,
                    data,
                    settings,
                } => {
                    let Some(&rect) = sites.get(mark) else {
                        continue;
                    };
                    volumes.insert(*mark);
                    let volume = self
                        .volumes
                        .entry(*mark)
                        .or_insert_with(|| VolumeGpu::new(frame.device));
                    uploading |= volume.prepare(
                        GpuFrame {
                            device: frame.device,
                            queue: frame.queue,
                            encoder: frame.encoder,
                            dt: frame.dt,
                            rest_ms,
                        },
                        &self.pipes,
                        data.clone(),
                        settings,
                        rect,
                    );
                }
            }
        }
        // Offscreen datasets do not keep VRAM. Scalar arrays remain in the bounded CPU cache.
        self.planes.retain(|mark, _| planes.contains(mark));
        self.volumes.retain(|mark, _| volumes.contains(mark));
        uploading
    }

    fn prepare_plane<S>(
        &mut self,
        frame: &Frame<'_, S>,
        mark: u32,
        data: &PlaneData,
        display: &DisplaySettings,
        visible: &mut HashSet<(u32, bool)>,
    ) {
        for (detail, layer) in data.layers(display) {
            let key = (mark, detail);
            visible.insert(key);
            if self.planes.get(&key).is_none_or(|p| p.id != layer.id) {
                self.planes.insert(
                    key,
                    ImageTexture::plane(frame.device, frame.queue, &self.pipes, layer),
                );
            }
        }
    }
}

type Scene<S> = fn(&mut S, &[(u32, f32)]) -> Vec<RenderItem>;

pub struct ScientificCompositor<S: 'static> {
    source: Scene<S>,
    resources: Option<Resources>,
    uploading: bool,
    frame_count: u64,
    cpu_ms: f64,
    /// Times the rest of the frame: the interface and the images drawn in it.
    rest: super::timer::RestTimer,
}

impl<S: 'static> ScientificCompositor<S> {
    pub fn new(source: Scene<S>) -> Self {
        Self {
            source,
            resources: None,
            uploading: false,
            frame_count: 0,
            cpu_ms: 0.,
            rest: Default::default(),
        }
    }
}

impl<S: 'static> Compositor<S> for ScientificCompositor<S> {
    fn features(&self) -> wgpu::Features {
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
    }

    fn release_gpu(&mut self) {
        self.resources = None;
    }

    fn animating(&self) -> bool {
        self.uploading
    }

    fn render(&mut self, frame: &mut Frame<'_, S>) {
        let started = std::time::Instant::now();
        let sites: HashMap<_, _> = frame.effect_slots().map(|s| (s.mark, s.rect)).collect();
        let sizes: Vec<_> = sites
            .iter()
            .map(|(&mark, rect)| (mark, rect[2].max(rect[3])))
            .collect();
        let items = (self.source)(&mut frame.rt.state, &sizes);
        let device_key = frame.device_key();
        if self.resources.as_ref().is_none_or(|r| r.key != device_key) {
            self.resources = None;
        }
        let resources = self.resources.get_or_insert_with(|| Resources {
            key: device_key,
            pipes: Pipelines::new(frame.device, frame.format),
            planes: HashMap::new(),
            volumes: HashMap::new(),
        });
        resources.pipes.add_format(frame.device, frame.format);
        self.rest.poll(frame.device, frame.queue);
        self.uploading = resources.prepare_items(frame, &items, &sites, self.rest.ms);
        frame.ui.prepare(
            frame.device,
            frame.queue,
            &mut frame.rt.text.atlas,
            &frame.rt.instances,
            frame.size,
        );
        let timed = self.rest.start(frame.encoder);
        frame.ui.draw_with(
            frame.encoder,
            frame.target,
            frame.rt.clear_color(),
            &mut |pass, site| {
                for item in &items {
                    match item {
                        RenderItem::Plane {
                            mark,
                            data,
                            display,
                        } if *mark == site.mark => {
                            for (detail, layer) in data.layers(display) {
                                let image = &resources.planes[&(*mark, detail)];
                                image.draw(
                                    frame.queue,
                                    &resources.pipes,
                                    pass,
                                    site,
                                    Some((data, display, layer)),
                                );
                            }
                        }
                        RenderItem::Volume { mark, .. } if *mark == site.mark => {
                            if let Some(image) =
                                resources.volumes.get(mark).and_then(|v| v.frame.as_ref())
                            {
                                image.draw(frame.queue, &resources.pipes, pass, site, None);
                            }
                        }
                        _ => {}
                    }
                }
            },
        );
        if timed {
            self.rest.end(frame.encoder);
        }
        self.frame_count += 1;
        self.cpu_ms += started.elapsed().as_secs_f64() * 1000.;
    }

    fn summary(&mut self, _: &wgpu::Device) -> Option<String> {
        let mut text = format!(
            "Scientific compositor: {} frames; {:.3} ms mean CPU submission.",
            self.frame_count,
            self.cpu_ms / self.frame_count.max(1) as f64
        );
        for volume in self.resources.iter().flat_map(|r| r.volumes.values()) {
            for moving in [false, true] {
                let mut passes: Vec<_> = volume.timings.iter().filter(|t| t.0 == moving).collect();
                if passes.is_empty() {
                    continue;
                }
                passes.sort_by(|a, b| a.2.total_cmp(&b.2));
                let (sizes, last) = (
                    passes.iter().map(|t| t.1.0).collect::<Vec<_>>(),
                    passes[passes.len() / 2],
                );
                text += &format!(
                    "\n3D ray pass {}: {} timed, median {:.2} ms, p95 {:.2} ms, {}–{} px wide (median pass {}x{})",
                    if moving { "while moving" } else { "at rest" },
                    passes.len(),
                    last.2,
                    passes[(passes.len() - 1) * 95 / 100].2,
                    sizes.iter().min().unwrap_or(&0),
                    sizes.iter().max().unwrap_or(&0),
                    last.1.0,
                    last.1.1,
                );
            }
        }
        Some(text)
    }
}
