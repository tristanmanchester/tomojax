//! GPU time of a stretch of a frame, read back without waiting, where the device has
//! timestamp queries (Vulkan, Metal and D3D12 adapters usually do): the volume's ray pass,
//! or the rest of the window's frame between two commands.
use std::sync::{Arc, Mutex};

pub(super) struct GpuTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period: f32,
    state: State,
    /// A requested readback's result lands here.
    landed: Arc<Mutex<Option<Option<f32>>>>,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Idle,
    /// Timestamps copied out in a frame not yet known to be submitted.
    Resolved,
    /// Reading back.
    Mapping,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Volume ray pass time"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Volume ray pass time"),
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            queries,
            resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            readback: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            period: queue.get_timestamp_period(),
            state: State::Idle,
            landed: Arc::new(Mutex::new(None)),
        })
    }

    /// Timestamps for the next pass, unless the last reading is still on its way back.
    pub fn pass_writes(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        (self.state == State::Idle).then_some(wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        })
    }

    /// Marks the start of a stretch of commands; false while the last reading is on its way
    /// back, when the stretch is not timed. Needs `TIMESTAMP_QUERY_INSIDE_ENCODERS`.
    pub fn start(&self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let free = self.state == State::Idle;
        if free {
            encoder.write_timestamp(&self.queries, 0);
        }
        free
    }

    /// Marks the end of a stretch [`Self::start`] began, and copies it out for reading.
    pub fn end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.write_timestamp(&self.queries, 1);
        self.resolve(encoder);
    }

    /// After a timed pass: copies its timestamps out for reading.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, 16);
        self.state = State::Resolved;
    }

    /// The next frame, once the timed pass was submitted: starts reading it back, and
    /// returns the milliseconds of a reading that has landed.
    pub fn poll(&mut self, device: &wgpu::Device) -> Option<f32> {
        match self.state {
            State::Idle => None,
            State::Resolved => {
                self.request();
                None
            }
            State::Mapping => {
                let _ = device.poll(wgpu::PollType::Poll);
                let reading = self.landed.lock().ok()?.take()?;
                self.state = State::Idle;
                reading
            }
        }
    }

    fn request(&mut self) {
        self.state = State::Mapping;
        let landed = self.landed.clone();
        let readback = self.readback.clone();
        let period = self.period;
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let ms = result.ok().and_then(|()| {
                    let view = readback.slice(..).get_mapped_range().ok()?;
                    let ticks: [u64; 2] = bytemuck::pod_read_unaligned(&view[..16]);
                    Some(ticks[1].saturating_sub(ticks[0]) as f32 * period / 1e6)
                });
                readback.unmap();
                if let Ok(mut slot) = landed.lock() {
                    *slot = Some(ms);
                }
            });
    }
}

/// The GPU time of the rest of the window's frame (its interface and images), where the device
/// can time commands inside an encoder.
#[derive(Default)]
pub(super) struct RestTimer {
    timer: Option<GpuTimer>,
    /// Milliseconds the rest of the frame took lately.
    pub ms: Option<f32>,
}

impl RestTimer {
    /// Takes in a reading that has come back: a slower frame counts at once, a faster one half
    /// way, as the ray pass's cost does.
    pub fn poll(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let inside = wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if self.timer.is_none() && device.features().contains(inside) {
            self.timer = GpuTimer::new(device, queue);
        }
        if let Some(ms) = self.timer.as_mut().and_then(|t| t.poll(device)) {
            self.ms = Some(match self.ms {
                Some(known) if ms < known => (known + ms) / 2.,
                _ => ms,
            });
        }
    }

    /// Starts timing the rest of this frame; false when it is not timed.
    pub fn start(&self, encoder: &mut wgpu::CommandEncoder) -> bool {
        self.timer.as_ref().is_some_and(|t| t.start(encoder))
    }

    /// Ends a stretch [`Self::start`] began.
    pub fn end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(timer) = self.timer.as_mut() {
            timer.end(encoder);
        }
    }
}
