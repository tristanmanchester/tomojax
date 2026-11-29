//! The selected box on the large slice, measured on its registered scalar samples.
use super::*;
use crate::imaging::PlaneData;

#[derive(Default)]
pub(crate) struct PlaneBox {
    key: Option<(u64, [[f32; 2]; 2])>,
    pub stats: Option<Statistics>,
}

impl AppState {
    pub(crate) fn box_points(&self) -> [[f32; 2]; 2] {
        let kind = self.ui.main_view;
        self.model
            .measurements
            .iter()
            .rev()
            .find(|m| {
                m.tool == InspectTool::Region
                    && m.plane == kind
                    && Some(&m.asset) == self.model.active_asset.as_ref()
                    && self
                        .model
                        .planes
                        .get(&kind)
                        .is_some_and(|p| p.index == m.index)
            })
            .map_or_else(
                || {
                    let [h, w] = self
                        .model
                        .planes
                        .get(&kind)
                        .map_or([1; 2], |p| p.pixel_shape);
                    let bounds = [w, h].map(|n| {
                        let n = n.max(1);
                        let length = (n / 5).max(1);
                        let start = (n - length) / 2;
                        [start as f32 / n as f32, (start + length) as f32 / n as f32]
                    });
                    [[bounds[0][0], bounds[1][0]], [bounds[0][1], bounds[1][1]]]
                },
                |m| m.points,
            )
    }

    pub(super) fn refresh_box(&mut self) {
        let points = self.box_points();
        let Some(plane) = self.imaging.plane(self.ui.main_view.mark()).filter(|_| {
            self.ui.workspace == Workspace::Explore
                && self.active_volume().is_some()
                && self.ui.main_view.axis().is_some()
        }) else {
            self.plane_box = Default::default();
            return;
        };
        let fine = plane.layer_at(points[0]);
        let data = if std::ptr::eq(fine, plane.layer_at(points[1])) {
            fine
        } else {
            plane
        };
        let key = (data.id, points);
        if self.plane_box.key != Some(key) {
            self.plane_box = PlaneBox {
                key: Some(key),
                stats: statistics(data, points).ok(),
            };
        }
    }
}

pub(super) fn statistics(data: &PlaneData, points: [[f32; 2]; 2]) -> Result<Statistics, String> {
    if !data.lossless {
        return Err("Waiting for full-quality pixels".into());
    }
    let unclamped = points.map(|uv| data.texture_position(uv).map(|x| x - 0.5));
    let last = data.shape.map(|n| n.saturating_sub(1) as f64);
    // The samples whose centers lie inside the drawn box.
    let low: [f64; 2] =
        std::array::from_fn(|i| unclamped[0][i].min(unclamped[1][i]).ceil().max(0.));
    let high: [f64; 2] =
        std::array::from_fn(|i| unclamped[0][i].max(unclamped[1][i]).floor().min(last[i]));
    if low[0] > high[0] || low[1] > high[1] {
        return Err("Drag a box that covers at least one pixel".into());
    }
    let a = low.map(|v| v as usize);
    let b = high.map(|v| v as usize);
    let (mut n, mut mean, mut m2, mut min, mut max) =
        (0usize, 0f64, 0f64, f32::INFINITY, f32::NEG_INFINITY);
    for row in a[0]..=b[0].min(data.shape[0] - 1) {
        for col in a[1]..=b[1].min(data.shape[1] - 1) {
            if let Some(value) = data.sample(row, col) {
                n += 1;
                let delta = value as f64 - mean;
                mean += delta / n as f64;
                m2 += delta * (value as f64 - mean);
                min = min.min(value);
                max = max.max(value);
            }
        }
    }
    if n == 0 {
        return Err("The box contains no valid values".into());
    }
    Ok(Statistics {
        min: min.into(),
        max: max.into(),
        mean,
        std: (m2 / n as f64).sqrt(),
        sampled_pixels: n,
    })
}
