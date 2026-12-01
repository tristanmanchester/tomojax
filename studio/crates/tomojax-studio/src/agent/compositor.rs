//! Studio's compositor with the agent's requests answered inside each frame, where the
//! runtime, the accessibility tree and the GPU target are all at hand.
use super::{Bridge, Reply};
use crate::AppState;
use crate::volume::ScientificCompositor;
use rune::{Compositor, Frame, render::Offscreen};
use std::sync::mpsc;

type Answer = mpsc::Sender<Result<Reply, String>>;

pub(crate) struct AgentCompositor {
    inner: ScientificCompositor<AppState>,
    bridge: Option<Bridge>,
    /// Pictures drawn last frame, read once their commands have run.
    drawn: Vec<(Offscreen, wgpu::TextureFormat, Answer)>,
}

impl AgentCompositor {
    pub(crate) fn new(bridge: Option<Bridge>) -> Self {
        Self {
            inner: ScientificCompositor::new(AppState::render_panes),
            bridge,
            drawn: Vec::new(),
        }
    }
}

impl Compositor<AppState> for AgentCompositor {
    fn features(&self) -> wgpu::Features {
        self.inner.features()
    }

    fn release_gpu(&mut self) {
        self.drawn.clear();
        self.inner.release_gpu();
    }

    fn animating(&self) -> bool {
        self.inner.animating()
            || !self.drawn.is_empty()
            || self.bridge.as_ref().is_some_and(Bridge::busy)
    }

    fn render(&mut self, f: &mut Frame<'_, AppState>) {
        for (target, format, answer) in self.drawn.drain(..) {
            let _ = answer.send(png(
                &target.read(f.device),
                target.width,
                target.height,
                format,
            ));
        }
        let pictures = match &mut self.bridge {
            Some(bridge) => bridge.serve(f.rt),
            None => Vec::new(),
        };
        for answer in pictures {
            let (w, h) = f.size;
            let target = Offscreen::with_format(f.device, w, h, f.format);
            {
                let mut copy = Frame {
                    device: f.device,
                    queue: f.queue,
                    encoder: &mut *f.encoder,
                    target: &target.view,
                    format: f.format,
                    size: f.size,
                    dt: f.dt,
                    update_ms: f.update_ms,
                    rt: &mut *f.rt,
                    ui: &mut *f.ui,
                };
                self.inner.render(&mut copy);
            }
            target.copy(f.encoder);
            self.drawn.push((target, f.format, answer));
        }
        self.inner.render(f);
    }
}

/// Encode a read-back target as PNG. Surfaces are often BGRA.
fn png(
    pixels: &[u8],
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<Reply, String> {
    let mut rgba = pixels.to_vec();
    if matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for px in rgba.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
    }
    let image = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or("The picture's size did not match its pixels.")?;
    let mut bytes = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut bytes, image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(Reply::Png(bytes.into_inner()))
}
