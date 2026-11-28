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

/// Fraction of the image, or of the square it fits at 100% when the image is smaller than
/// that, that always stays inside that square.
const KEPT: f32 = 0.25;

/// The pan nearest `pan` that keeps the image in view at `zoom`: whatever a drag, a zoom or
/// a restored view asks, the image overlaps the square it fits at 100% (which is always inside
/// the pane) by at least a quarter of the smaller of the two, so it can never be lost.
pub(crate) fn keep_in_view(pan: [f32; 2], zoom: f32) -> [f32; 2] {
    let half = zoom.max(0.) / 2.;
    let kept = KEPT * zoom.clamp(0., 1.);
    pan.map(|p| {
        let p = if p.is_finite() { p } else { 0. };
        p.clamp(kept - 0.5 - half, 0.5 - kept + half)
    })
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

    #[test]
    fn a_view_can_never_lose_the_image() {
        // A saved view panned far off: the image comes back to overlap its square by a quarter.
        let [x, y] = keep_in_view([40., -40.], 1.);
        assert!((x - 0.75).abs() < 1e-6 && (y + 0.75).abs() < 1e-6);
        // Zoomed in, the picture may be panned much further, but never off the square.
        let [x, _] = keep_in_view([40., 0.], 4.);
        let left_edge = 0.5 + x - 2.;
        assert!((left_edge - 0.75).abs() < 1e-6, "{left_edge}");
        // A view that already shows the image is left alone.
        assert_eq!(keep_in_view([0.3, -0.2], 2.), [0.3, -0.2]);
        assert_eq!(keep_in_view([f32::NAN, 0.], 1.), [0., 0.]);
    }
}
