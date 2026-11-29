use super::{VolumeSettings, gpu::color_at};

/// Three editable opacity samples at the centres of equal thirds of the scalar window.
pub const OPACITY_POSITIONS: [f32; 3] = [1. / 6., 0.5, 5. / 6.];

pub fn opacity_at(threshold: f32, curve: Option<[f32; 3]>, t: f32) -> f32 {
    let Some([low, middle, high]) = curve else {
        let cutoff = threshold.clamp(0., 0.99);
        return ((t - cutoff) / (1. - cutoff)).clamp(0., 1.).powf(1.7);
    };
    let mut previous = (0., low);
    for (x, y) in OPACITY_POSITIONS
        .into_iter()
        .zip([low, middle, high])
        .chain([(1., high)])
    {
        if t <= x {
            return previous.1 + (y - previous.1) * (t - previous.0) / (x - previous.0);
        }
        previous = (x, y);
    }
    high
}

pub(super) fn transfer_table(settings: &VolumeSettings) -> Vec<u16> {
    let mut points = settings.transfer.clone();
    points.retain(|p| {
        p.position.is_finite() && p.opacity.is_finite() && p.color.iter().all(|v| v.is_finite())
    });
    points.sort_by(|a, b| a.position.total_cmp(&b.position));
    let mut table = Vec::with_capacity(256 * 4);
    for i in 0..256 {
        let t = i as f32 / 255.;
        let (color, opacity) = if points.is_empty() {
            let shade = if settings.invert { 1. - t } else { t };
            (
                color_at(settings.colormap, shade),
                opacity_at(settings.threshold, settings.opacity_curve, t),
            )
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
