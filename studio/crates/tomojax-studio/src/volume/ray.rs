//! Resident 3D scalar texture, transfer LUT, progressive upload, and cached ray-cast framebuffer.
use super::{
    VolumeSettings,
    gpu::{ImageTexture, Pipelines, color_at},
    timer::GpuTimer,
};
use crate::imaging::VolumeData;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RayUniform {
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    extent: [f32; 4],
    clip_min: [f32; 4],
    clip_max: [f32; 4],
    lighting: [f32; 4],
    dimensions: [f32; 4],
}

struct Resident {
    data: Arc<VolumeData>,
    texture: wgpu::Texture,
    bind: wgpu::BindGroup,
    uploaded_z: usize,
    /// Measured GPU milliseconds per framebuffer pixel of a ray pass through this volume.
    ms_per_pixel: Option<f32>,
}

pub(super) struct GpuFrame<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// Seconds since the previous frame, on the clock the frames run on.
    pub dt: f64,
    /// GPU milliseconds the rest of the window's frame took lately, where it can be timed.
    pub rest_ms: Option<f32>,
}

pub(super) struct VolumeGpu {
    active: Option<Resident>,
    pending: Option<Resident>,
    /// A coarser preview of the same array, kept for turning on a GPU too slow for the fine one.
    coarse: Option<Resident>,
    uniform: wgpu::Buffer,
    lut: wgpu::Texture,
    lut_view: wgpu::TextureView,
    pub frame: Option<ImageTexture>,
    last_settings: Option<VolumeSettings>,
    pub draws: u64,
    timer: Option<GpuTimer>,
    /// The size and motion of the pass being timed, and whether it read the coarse volume.
    timed: Option<((u32, u32), bool, bool)>,
    /// Measured passes: moving, framebuffer pixels, GPU milliseconds.
    pub timings: Vec<(bool, (u32, u32), f32)>,
    /// Seconds since the picture's settings last changed.
    still_for: f64,
    /// The last frame drawn was a moving one, so a sharp one is owed.
    drawn_moving: bool,
    /// The last frame drawn read the coarse volume.
    drawn_coarse: bool,
    /// The still picture at the pane's full pixels, drawn band by band behind the one shown.
    refine: Option<Refine>,
}

struct Refine {
    image: ImageTexture,
    rows_done: u32,
}

/// A frame's framebuffer size and the pane's full pixels.
type Sizes = ((u32, u32), (u32, u32));

/// Seconds a picture's settings stay unchanged before it is drawn at the pane's full pixels.
const SETTLE: f64 = 0.15;

/// GPU milliseconds a moving picture's ray pass may take at most, and at least.
const MOVING_BUDGET_MS: f32 = 6.;
const MIN_MOVING_BUDGET_MS: f32 = 1.;

/// GPU milliseconds a moving picture's ray pass may take: what a refresh of `period_ms` leaves
/// after the rest of the window's frame (`rest_ms`, its interface and images), with a tenth
/// spare. A frame that overruns the refresh waits for the next one, so a turn that cost more
/// than a slice step's frame would reach the screen a refresh later than the slice step.
pub(super) fn moving_budget(period_ms: f32, rest_ms: Option<f32>) -> f32 {
    (0.9 * period_ms - rest_ms.unwrap_or(0.)).clamp(MIN_MOVING_BUDGET_MS, MOVING_BUDGET_MS)
}
/// GPU milliseconds a still picture's ray pass may take: the frame after the hand stops may
/// run long, but never long enough to stall the window.
const STILL_BUDGET_MS: f32 = 25.;
/// The coarsest framebuffer scale a picture drops to.
const MIN_SCALE: f32 = 0.15;
/// Voxels a preview may hold to be kept as the coarse volume for turning.
const COARSE_VOXELS: usize = 256 * 256 * 256;

/// Whether a moving picture is drawn from the coarse volume: within the moving budget the fine
/// one would keep under two thirds of the pane's pixels a side, upscaled into blocks, and the
/// coarse one keeps more. Both costs per pixel must be measured.
pub(super) fn turns_on_coarse(
    fine: Option<f32>,
    coarse: Option<f32>,
    pixels: f32,
    budget: f32,
) -> bool {
    let (Some(fine), Some(coarse)) = (fine, coarse) else {
        return false;
    };
    let fine = fitting_scale(fine, pixels, budget);
    fine < 2. / 3. && fitting_scale(coarse, pixels, budget) > fine
}

/// The framebuffer scale whose ray pass fits `budget` milliseconds on a pane of `pixels`,
/// given the measured cost per pixel: ray cost grows with the pixel count, so the linear
/// scale is the square root of the fitting fraction.
pub(super) fn fitting_scale(ms_per_pixel: f32, pixels: f32, budget: f32) -> f32 {
    let full = ms_per_pixel * pixels;
    if !(full.is_finite() && full > 0.) {
        return 1.;
    }
    (budget / full).sqrt().clamp(MIN_SCALE, 1.)
}

impl VolumeGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Volume camera, clipping, lighting"),
            size: std::mem::size_of::<RayUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Opacity and color transfer function"),
            size: wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut.create_view(&Default::default());
        Self {
            active: None,
            pending: None,
            coarse: None,
            uniform,
            lut,
            lut_view,
            frame: None,
            last_settings: None,
            draws: 0,
            timer: None,
            timed: None,
            timings: Vec::new(),
            still_for: 0.,
            drawn_moving: false,
            drawn_coarse: false,
            refine: None,
        }
    }

    fn resident(
        &self,
        device: &wgpu::Device,
        pipes: &Pipelines,
        data: Arc<VolumeData>,
    ) -> Resident {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Normalized scalar volume"),
            size: wgpu::Extent3d {
                width: data.shape[2] as u32,
                height: data.shape[1] as u32,
                depth_or_array_layers: data.shape[0] as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Resident volume ray resources"),
            layout: &pipes.ray_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&pipes.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.lut_view),
                },
            ],
        });
        Resident {
            data,
            texture,
            bind,
            uploaded_z: 0,
            ms_per_pixel: None,
        }
    }

    /// Draws the volume for this frame. Returns true while it needs more frames: uploading,
    /// owing a sharp still frame, refining one, or waiting for a timing to come back.
    pub fn prepare(
        &mut self,
        frame: GpuFrame<'_>,
        pipes: &Pipelines,
        data: Arc<VolumeData>,
        settings: &VolumeSettings,
        canvas: [f32; 4],
    ) -> bool {
        let GpuFrame {
            device,
            queue,
            encoder,
            dt,
            rest_ms,
        } = frame;
        let mut dirty = self.upload(device, queue, pipes, data);
        if self.active.is_none() {
            return self.pending.is_some();
        }
        if self.timer.is_none() {
            self.timer = GpuTimer::new(device, queue);
        }
        self.measure(device);
        // The picture moves while the pointer drives it or while any of its settings keep
        // changing (a slider dragged in the inspector too); once still, it is drawn sharp.
        let changed = self
            .last_settings
            .as_ref()
            .is_none_or(|last| unmoved(last) != unmoved(settings));
        self.still_for = if changed { 0. } else { self.still_for + dt };
        let moving = settings.interacting || self.still_for < SETTLE;
        let limit = device.limits().max_texture_dimension_2d as f32;
        let (on_coarse, (size, full)) = self.plan(canvas, (moving, rest_ms), limit);
        // Motion alone does not change the picture; the switch from moving to still does.
        dirty |= changed || (self.drawn_moving && !moving);
        if self.frame.as_ref().is_none_or(|f| f.size != size) {
            let id = self.active.as_ref().map_or(0, |a| a.data.id);
            self.frame = Some(ImageTexture::new(device, pipes, id, size, FRAME_FORMAT));
            dirty = true;
        }
        let drawn = if on_coarse {
            &self.coarse
        } else {
            &self.active
        };
        let Some(drawn) = drawn else {
            return false;
        };
        dirty |= on_coarse != self.drawn_coarse;
        if dirty {
            queue.write_texture(
                self.lut.as_image_copy(),
                bytemuck::cast_slice(&transfer_table(settings)),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256 * 8),
                    rows_per_image: Some(1),
                },
                self.lut.size(),
            );
            let uniform = camera(&drawn.data, settings, size);
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
            if let Some(frame) = &self.frame {
                let timed = timed_pass(
                    &mut self.timer,
                    encoder,
                    pipes,
                    &drawn.bind,
                    &frame.view,
                    None,
                );
                if timed {
                    self.timed = Some((size, moving, on_coarse));
                }
            }
            self.drawn_coarse = on_coarse;
            self.last_settings = Some(settings.clone());
            self.draws += 1;
            self.drawn_moving = moving;
            super::note_drawn(size, moving);
        }
        // A still picture smaller than the pane is refined to the pane's full pixels behind the
        // one shown, a band of rows a frame within the still budget, then swapped in whole.
        if dirty || moving || self.frame.as_ref().is_some_and(|f| f.size == full) {
            self.refine = None;
        } else {
            self.refine_band(device, queue, encoder, pipes, settings, full);
        }
        self.pending.is_some() || self.drawn_moving || self.refine.is_some() || self.timed.is_some()
    }

    /// Which volume this frame draws (true for the coarse one) and its framebuffer and the
    /// pane's full sizes: a moving picture gets what the refresh leaves after `rest_ms`.
    fn plan(
        &self,
        canvas: [f32; 4],
        (moving, rest_ms): (bool, Option<f32>),
        limit: f32,
    ) -> (bool, Sizes) {
        let cost = |r: &Option<Resident>| r.as_ref().and_then(|r| r.ms_per_pixel);
        let budget = if moving {
            moving_budget(super::refresh_period_ms(), rest_ms)
        } else {
            STILL_BUDGET_MS
        };
        let pixels = canvas[2] * canvas[3];
        let on_coarse =
            moving && turns_on_coarse(cost(&self.active), cost(&self.coarse), pixels, budget);
        let source = if on_coarse {
            &self.coarse
        } else {
            &self.active
        };
        (
            on_coarse,
            self.sizes(canvas, (moving, budget), limit, cost(source)),
        )
    }

    /// Uploads a new volume, a few megabytes a frame; true once it is ready to draw.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipes: &Pipelines,
        data: Arc<VolumeData>,
    ) -> bool {
        if self.active.as_ref().is_none_or(|v| v.data.id != data.id)
            && self.pending.as_ref().is_none_or(|v| v.data.id != data.id)
        {
            self.pending = Some(self.resident(device, pipes, data));
        }
        let Some(pending) = self.pending.as_mut() else {
            return false;
        };
        let [nz, ny, nx] = pending.data.shape;
        let limit = if rune::tooling::is_headless() {
            nz
        } else {
            (4 * 1024 * 1024 / (nx * ny * 2)).max(1)
        };
        let planes = (nz - pending.uploaded_z).min(limit);
        let first = pending.uploaded_z * nx * ny;
        let last = first + planes * nx * ny;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &pending.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: pending.uploaded_z as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&pending.data.texels[first..last]),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(nx as u32 * 2),
                rows_per_image: Some(ny as u32),
            },
            wgpu::Extent3d {
                width: nx as u32,
                height: ny as u32,
                depth_or_array_layers: planes as u32,
            },
        );
        pending.uploaded_z += planes;
        if pending.uploaded_z < nz {
            return false;
        }
        let previous = std::mem::replace(&mut self.active, self.pending.take());
        if let Some(fine) = &mut self.active {
            // Until it is timed, a new volume costs what the last one did.
            fine.ms_per_pixel = previous.as_ref().and_then(|p| p.ms_per_pixel);
            // A coarser pass of the same array stays for turning; anything else goes.
            let coarser = |r: &Resident| {
                r.data.source == fine.data.source
                    && r.data.stride > fine.data.stride
                    && r.data.shape.iter().product::<usize>() <= COARSE_VOXELS
            };
            if let Some(previous) = previous.filter(coarser) {
                self.coarse = Some(previous);
            } else if !self.coarse.as_ref().is_some_and(coarser) {
                self.coarse = None;
            }
        }
        true
    }

    /// Takes in a timing that has come back: the cost per pixel the next sizes follow.
    fn measure(&mut self, device: &wgpu::Device) {
        let Some(ms) = self.timer.as_mut().and_then(|t| t.poll(device)) else {
            return;
        };
        let Some((size, moving, coarse)) = self.timed.take() else {
            return;
        };
        self.timings.push((moving, size, ms));
        let timed = if coarse {
            &mut self.coarse
        } else {
            &mut self.active
        };
        let Some(timed) = timed else {
            return;
        };
        // A pass slower than the last estimate counts at once; a faster one half way, so one
        // quick frame does not overshoot the next.
        let measured = ms / (size.0 * size.1).max(1) as f32;
        timed.ms_per_pixel = Some(match timed.ms_per_pixel {
            Some(known) if measured < known => (known + measured) / 2.,
            _ => measured,
        });
    }

    /// The framebuffer for this frame, and the pane's full pixels: as many as the budget
    /// allows, on a 16-pixel grid so a settling scale reuses its framebuffer. Until the cost is
    /// known, a half-size first frame measures it.
    fn sizes(
        &self,
        canvas: [f32; 4],
        (moving, budget): (bool, f32),
        limit: f32,
        ms_per_pixel: Option<f32>,
    ) -> Sizes {
        let scale = ms_per_pixel.map_or(0.5, |k| fitting_scale(k, canvas[2] * canvas[3], budget));
        let largest = limit / canvas[2].max(canvas[3]).max(1.);
        let snap = |n: f32, factor: f32| ((n * factor / 16.).round().max(1.) * 16.) as u32;
        let full = (
            snap(canvas[2], largest.min(1.)),
            snap(canvas[3], largest.min(1.)),
        );
        let size = (
            snap(canvas[2], scale.min(largest)),
            snap(canvas[3], scale.min(largest)),
        );
        // A still picture keeps its size through small changes in the estimate, so it is not
        // redrawn back and forth between two near sizes, and keeps the full size once refined.
        match &self.frame {
            Some(frame)
                if !moving
                    && !self.drawn_moving
                    && (frame.size == full
                        || (frame.size.0.abs_diff(size.0) * 8 < frame.size.0
                            && frame.size.1.abs_diff(size.1) * 8 < frame.size.1)) =>
            {
                (frame.size, full)
            }
            _ => (size, full),
        }
    }

    /// One band of the still picture at the pane's full pixels, swapped in once complete.
    fn refine_band(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipes: &Pipelines,
        settings: &VolumeSettings,
        full: (u32, u32),
    ) {
        let Some(active) = &self.active else {
            return;
        };
        let refine = self.refine.get_or_insert_with(|| Refine {
            image: ImageTexture::new(device, pipes, active.data.id, full, FRAME_FORMAT),
            rows_done: 0,
        });
        let rows = active
            .ms_per_pixel
            .map_or(64., |k| STILL_BUDGET_MS / (k * full.0 as f32));
        let band = (rows as u32).max(16).min(full.1 - refine.rows_done);
        let uniform = camera(&active.data, settings, full);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let rows = Some([refine.rows_done, band]);
        if timed_pass(
            &mut self.timer,
            encoder,
            pipes,
            &active.bind,
            &refine.image.view,
            rows,
        ) {
            self.timed = Some(((full.0, band), false, false));
        }
        refine.rows_done += band;
        if refine.rows_done >= full.1 {
            self.frame = self.refine.take().map(|done| done.image);
        }
    }
}

/// The volume's framebuffer format.
const FRAME_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Settings as they shape the picture: whether the pointer is moving it does not.
fn unmoved(settings: &VolumeSettings) -> VolumeSettings {
    VolumeSettings {
        interacting: false,
        ..settings.clone()
    }
}

/// Where the camera stands and looks, in the ray marcher's units: the volume's longest
/// physical edge spans two units, centred on the origin.
pub(super) struct Pose {
    pub eye: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// Tangent of half the vertical field of view.
    pub tangent: f32,
    pub aspect: f32,
    pub extent: [f32; 3],
}

impl Pose {
    pub(super) fn new(extent: [f32; 3], settings: &VolumeSettings, size: [f32; 2]) -> Self {
        // Yaw turns the camera about the vertical z axis and pitch raises it; the controller
        // (`orbit`) chooses their signs so the volume follows the pointer.
        let yaw = settings.yaw.to_radians();
        let pitch = settings.pitch.clamp(-89., 89.).to_radians();
        let direction = Vec3::new(
            pitch.cos() * yaw.sin(),
            -pitch.cos() * yaw.cos(),
            pitch.sin(),
        );
        let forward = -direction;
        let right = forward.cross(Vec3::Z).normalize();
        let up = right.cross(forward).normalize();
        let largest = extent.into_iter().fold(0f32, f32::max);
        let extent = extent.map(|n| n / largest * 2.);
        let aspect = size[0] / size[1];
        let tangent = 17.5f32.to_radians().tan();
        // Fit the physical bounding sphere at 100% zoom, including narrow panels.
        // Distance stays independent of orbit angle and clipping, so neither interaction
        // causes apparent automatic zooming or moves the specimen's frame of reference.
        let radius = Vec3::from_array(extent).length() * 0.5;
        let limiting_angle = (tangent * aspect.min(1.)).atan();
        let distance = radius / limiting_angle.sin() * 1.08
            / settings.zoom.clamp(super::ZOOM[0], super::ZOOM[1]);
        // Panning slides the camera across the view plane through the volume's centre, by
        // the pane fraction the pointer moved, so the centre stays under the pointer.
        let half_height = distance * tangent;
        let eye = direction * distance - right * (settings.pan[0] * 2. * aspect * half_height)
            + up * (settings.pan[1] * 2. * half_height);
        Self {
            eye,
            forward,
            right,
            up,
            tangent,
            aspect,
            extent,
        }
    }

    /// Where a point in the ray marcher's units appears, as fractions of the view from its
    /// top-left; `None` behind the camera.
    pub(super) fn project(&self, point: Vec3) -> Option<[f32; 2]> {
        let v = point - self.eye;
        let depth = v.dot(self.forward);
        (depth > 0.).then(|| {
            let x = v.dot(self.right) / (depth * self.tangent * self.aspect);
            let y = v.dot(self.up) / (depth * self.tangent);
            [(x + 1.) * 0.5, (1. - y) * 0.5]
        })
    }
}

/// A ray pass, timed when the timer is free; true when it was.
fn timed_pass(
    timer: &mut Option<GpuTimer>,
    encoder: &mut wgpu::CommandEncoder,
    pipes: &Pipelines,
    bind: &wgpu::BindGroup,
    view: &wgpu::TextureView,
    rows: Option<[u32; 2]>,
) -> bool {
    let writes = timer.as_ref().and_then(GpuTimer::pass_writes);
    let timed = writes.is_some();
    integrate(encoder, pipes, bind, view, writes, rows);
    if timed && let Some(timer) = timer.as_mut() {
        timer.resolve(encoder);
    }
    timed
}

/// One ray pass into `view`: the whole image, or the rows `[first, count]` of it (the rest of
/// the image is kept).
fn integrate(
    encoder: &mut wgpu::CommandEncoder,
    pipes: &Pipelines,
    bind: &wgpu::BindGroup,
    view: &wgpu::TextureView,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    rows: Option<[u32; 2]>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("Tomography volume integration"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: match rows {
                    Some([first, _]) if first > 0 => wgpu::LoadOp::Load,
                    _ => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                },
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&pipes.ray);
    pass.set_bind_group(0, bind, &[]);
    if let Some([first, count]) = rows {
        let width = view.texture().width();
        pass.set_scissor_rect(0, first, width, count);
    }
    pass.draw(0..3, 0..1);
}

fn camera(data: &VolumeData, settings: &VolumeSettings, size: (u32, u32)) -> RayUniform {
    let Pose {
        eye,
        forward,
        right,
        up,
        tangent,
        aspect,
        extent,
    } = Pose::new(data.extent, settings, [size.0 as f32, size.1 as f32]);
    let range = data.scalar_range;
    let span = (range[1] - range[0]).max(f32::EPSILON);
    let window = settings
        .window
        .filter(|w| w[0].is_finite() && w[1].is_finite() && w[1] > w[0])
        .unwrap_or(data.statistics.window);
    RayUniform {
        eye: [eye.x, eye.y, eye.z, aspect],
        forward: [forward.x, forward.y, forward.z, tangent],
        right: [right.x, right.y, right.z, (window[0] - range[0]) / span],
        up: [up.x, up.y, up.z, (window[1] - range[0]) / span],
        extent: [
            extent[0],
            extent[1],
            extent[2],
            settings.opacity.clamp(0., 5.),
        ],
        clip_min: [
            settings.clip_min[0].clamp(0., 1.),
            settings.clip_min[1].clamp(0., 1.),
            settings.clip_min[2].clamp(0., 1.),
            0.,
        ],
        clip_max: [
            settings.clip_max[0].clamp(0., 1.),
            settings.clip_max[1].clamp(0., 1.),
            settings.clip_max[2].clamp(0., 1.),
            384.,
        ],
        lighting: [
            settings.ambient,
            settings.diffuse,
            settings.specular,
            if settings.lighting { 1. } else { 0. },
        ],
        dimensions: [
            data.shape[2] as f32,
            data.shape[1] as f32,
            data.shape[0] as f32,
            0.7,
        ],
    }
}

fn transfer_table(settings: &VolumeSettings) -> Vec<u16> {
    let mut points = settings.transfer.clone();
    points.retain(|p| {
        p.position.is_finite() && p.opacity.is_finite() && p.color.iter().all(|v| v.is_finite())
    });
    points.sort_by(|a, b| a.position.total_cmp(&b.position));
    let mut table = Vec::with_capacity(256 * 4);
    for i in 0..256 {
        let t = i as f32 / 255.;
        let (color, opacity) = if points.is_empty() {
            let density = ((t - settings.threshold.clamp(0., 0.99))
                / (1. - settings.threshold.clamp(0., 0.99)))
            .clamp(0., 1.);
            let shade = if settings.invert { 1. - t } else { t };
            (color_at(settings.colormap, shade), density.powf(1.7))
        } else {
            let upper = points
                .partition_point(|p| p.position < t)
                .min(points.len() - 1);
            let lower = upper.saturating_sub(1);
            let (a, b) = (&points[lower], &points[upper]);
            let fraction = if b.position > a.position {
                ((t - a.position) / (b.position - a.position)).clamp(0., 1.)
            } else {
                0.
            };
            (
                std::array::from_fn(|c| a.color[c] + (b.color[c] - a.color[c]) * fraction),
                a.opacity + (b.opacity - a.opacity) * fraction,
            )
        };
        table.extend(
            [color[0], color[1], color[2], opacity]
                .map(|v| half::f16::from_f32(v.clamp(0., 1.)).to_bits()),
        );
    }
    table
}

#[cfg(test)]
mod invert_tests {
    use super::*;

    #[test]
    fn inverting_reverses_the_colors_but_keeps_dense_material_opaque() {
        let plain = transfer_table(&VolumeSettings::default());
        let inverted = transfer_table(&VolumeSettings {
            invert: true,
            ..Default::default()
        });
        let texel = |table: &[u16], i: usize| -> [f32; 4] {
            std::array::from_fn(|c| half::f16::from_bits(table[i * 4 + c]).to_f32())
        };
        // The densest value's color is the plain table's lowest color...
        assert_eq!(texel(&inverted, 255)[..3], texel(&plain, 0)[..3]);
        // ...and every value keeps its opacity.
        for i in [0, 128, 255] {
            assert_eq!(texel(&inverted, i)[3], texel(&plain, i)[3]);
        }
    }
}

#[cfg(test)]
mod scale_tests {
    use super::{
        MIN_MOVING_BUDGET_MS, MIN_SCALE, MOVING_BUDGET_MS, STILL_BUDGET_MS, fitting_scale,
        moving_budget, turns_on_coarse,
    };

    #[test]
    fn a_turn_takes_no_more_of_a_frame_than_the_refresh_leaves() {
        let at_120_hz = 1000. / 120.;
        // A fast GPU draws the rest of the window in under a millisecond: the turn keeps its
        // full budget at 120 Hz.
        assert_eq!(moving_budget(at_120_hz, Some(0.8)), MOVING_BUDGET_MS);
        // A slow one takes 5 ms for the rest: the turn gets what is left of the refresh.
        let left = moving_budget(at_120_hz, Some(5.));
        assert!((left - (0.9 * at_120_hz - 5.)).abs() < 1e-4, "{left}");
        // When the rest already overruns the refresh, the turn still draws a picture.
        assert_eq!(moving_budget(at_120_hz, Some(12.)), MIN_MOVING_BUDGET_MS);
        // At 60 Hz the same slow GPU leaves the turn more.
        assert!(moving_budget(1000. / 60., Some(12.)) > MIN_MOVING_BUDGET_MS);
        // Until the rest is timed, the turn has its full budget.
        assert_eq!(moving_budget(at_120_hz, None), MOVING_BUDGET_MS);
    }

    #[test]
    fn a_turning_picture_stays_sharp_on_a_gpu_too_slow_for_the_fine_volume() {
        let pixels = 1728. * 928.;
        // The fine volume costs 25 times the moving budget at full size: turning on it would
        // keep a fifth of the pane's pixels a side. The coarse one fits at full size.
        let fine = 25. * MOVING_BUDGET_MS / pixels;
        let coarse = 0.8 * MOVING_BUDGET_MS / pixels;
        assert!(turns_on_coarse(
            Some(fine),
            Some(coarse),
            pixels,
            MOVING_BUDGET_MS
        ));
        // A GPU that turns the fine volume at two thirds of the pane's pixels or more keeps it.
        assert!(!turns_on_coarse(
            Some(2. * MOVING_BUDGET_MS / pixels),
            Some(coarse),
            pixels,
            MOVING_BUDGET_MS
        ));
        // Until both costs are measured, the fine volume is drawn and its cost learned.
        assert!(!turns_on_coarse(
            None,
            Some(coarse),
            pixels,
            MOVING_BUDGET_MS
        ));
        assert!(!turns_on_coarse(Some(fine), None, pixels, MOVING_BUDGET_MS));
    }

    #[test]
    fn a_picture_keeps_as_many_pixels_as_its_frame_budget_allows() {
        let pixels = 1000. * 500.;
        // A full-size pass would take four times the moving budget: half the pixels on each
        // side fits it, while the still picture gets the pane's own pixels.
        let per_pixel = 4. * MOVING_BUDGET_MS / pixels;
        assert!((fitting_scale(per_pixel, pixels, MOVING_BUDGET_MS) - 0.5).abs() < 1e-6);
        assert_eq!(fitting_scale(per_pixel, pixels, STILL_BUDGET_MS), 1.);
        // However slow the GPU, a picture stays usable; an unknown cost takes full size.
        assert_eq!(fitting_scale(1., pixels, MOVING_BUDGET_MS), MIN_SCALE);
        assert_eq!(fitting_scale(f32::NAN, pixels, MOVING_BUDGET_MS), 1.);
    }
}
