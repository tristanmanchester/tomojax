//! GPU time of the volume's ray pass, read back without waiting, where the device has
//! timestamp queries (Vulkan, Metal and D3D12 adapters usually do).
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
