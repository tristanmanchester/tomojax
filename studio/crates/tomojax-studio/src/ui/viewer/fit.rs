//! Where an image sits in its pane. A pane fills its area; the image fits inside it at 100%
//! zoom and spreads over the whole pane when zoomed or panned, as the GPU draws it
//! (`imaging::image_rect`). Studio's image coordinates (`DisplaySettings::source_uv`, pan,
//! measurements) are fractions of that fitted frame; this converts pane fractions to them.

/// The fitted frame in pane fractions: pane = origin + frame × scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fit {
    origin: [f32; 2],
    scale: [f32; 2],
}

impl Fit {
    /// A frame that is the whole pane: the 3D view, or a pane not yet laid out.
    pub(crate) const WHOLE: Self = Self {
        origin: [0.; 2],
        scale: [1.; 2],
    };

    /// An image of width/height `aspect`, fitted and centred in a pane of `size` points.
    pub(crate) fn new(size: Option<[f32; 2]>, aspect: f32) -> Self {
        let Some([w, h]) = size.filter(|[w, h]| *w > 0. && *h > 0.) else {
            return Self::WHOLE;
        };
        if !(aspect.is_finite() && aspect > 0.) {
            return Self::WHOLE;
        }
        let width = w.min(h * aspect);
        let scale = [width / w, width / aspect / h];
        Self {
            origin: scale.map(|s| (1. - s) / 2.),
            scale,
        }
    }

    /// Frame fractions of a point given in pane fractions.
    pub(crate) fn to_frame(self, pane: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|i| (pane[i] - self.origin[i]) / self.scale[i])
    }

    /// Pane fractions of a point given in frame fractions.
    pub(crate) fn to_pane(self, frame: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|i| self.origin[i] + frame[i] * self.scale[i])
    }

    /// Frame fractions for a distance of `points` across a pane of `size` points.
    pub(crate) fn frame_distance(self, points: [f32; 2], size: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|i| points[i] / (size[i] * self.scale[i]).max(1.))
    }
}

/// Where a point of the image, in frame fractions, is drawn at `zoom` and `pan`, in pane
/// fractions.
pub(crate) fn drawn(fit: Fit, point: [f32; 2], zoom: f32, pan: [f32; 2]) -> [f32; 2] {
    fit.to_pane(std::array::from_fn(|i| {
        (point[i] - 0.5) * zoom + 0.5 + pan[i]
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tall_image_fits_the_height_of_a_wide_pane_and_maps_both_ways() {
        let fit = Fit::new(Some([800., 400.]), 0.5);
        assert_eq!(fit.to_pane([0., 0.]), [0.375, 0.]);
        assert_eq!(fit.to_pane([1., 1.]), [0.625, 1.]);
        assert_eq!(fit.to_frame([0.5, 0.5]), [0.5, 0.5]);
        let back = fit.to_frame(fit.to_pane([0.2, 0.9]));
        assert!((back[0] - 0.2).abs() < 1e-6 && (back[1] - 0.9).abs() < 1e-6);
        // 100 points across the pane are half the 200-point-wide fitted image.
        assert_eq!(fit.frame_distance([100., 100.], [800., 400.]), [0.5, 0.25]);
    }
}
