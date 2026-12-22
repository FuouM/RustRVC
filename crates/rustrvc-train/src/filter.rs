//! `train/preprocess.py`'s high-pass: `scipy.signal.butter(N=5, Wn=48, btype="high",
//! fs=sr)` designed for the training rate, applied once with `scipy.signal.lfilter`
//! (not `filtfilt`: the script avoids the zero-phase filter's pre-ringing).

/// A complex number, enough for the filter design.
#[derive(Debug, Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
}

/// `np.poly(roots)`: the monic polynomial with these roots, highest power first.
fn poly(roots: &[C]) -> Vec<C> {
    let mut p = vec![C(1.0, 0.0)];
    for &r in roots {
        let mut next = vec![C(0.0, 0.0); p.len() + 1];
        for (i, &c) in p.iter().enumerate() {
            next[i] = next[i].add(c);
            next[i + 1] = next[i + 1].sub(c.mul(r));
        }
        p = next;
    }
    p
}

/// `scipy.signal.butter(order, cutoff, btype="high", fs)` as `(b, a)`: the analogue
/// prototype (`buttap`), `lp2hp_zpk` at the pre-warped cutoff, `bilinear_zpk`, `zpk2tf`.
pub fn butter_highpass(order: usize, cutoff: f64, fs: f64) -> (Vec<f64>, Vec<f64>) {
    // Digital design with fs = 2 after normalising Wn, as SciPy does.
    let wn = 2.0 * cutoff / fs;
    let warped = 2.0 * 2.0 * (std::f64::consts::PI * wn / 2.0).tan();
    let n = order as f64;
    let proto: Vec<C> = (0..order)
        .map(|i| {
            let m = -(n - 1.0) + 2.0 * i as f64;
            let theta = std::f64::consts::PI * m / (2.0 * n);
            C(-theta.cos(), -theta.sin())
        })
        .collect();
    // lp2hp_zpk: poles wo / p, `order` zeros at the origin, gain 1 / real(prod(-p)).
    let hp: Vec<C> = proto.iter().map(|&p| C(warped, 0.0).div(p)).collect();
    let k_hp = 1.0 / proto.iter().fold(C(1.0, 0.0), |acc, &p| acc.mul(C(-p.0, -p.1))).0;
    // bilinear_zpk with fs = 2: z -> (4 + z) / (4 - z).
    let fs2 = C(4.0, 0.0);
    let poles: Vec<C> = hp.iter().map(|&p| fs2.add(p).div(fs2.sub(p))).collect();
    let zeros = vec![C(1.0, 0.0); order];
    let num = (0..order).fold(C(1.0, 0.0), |acc, _| acc.mul(fs2));
    let den = hp.iter().fold(C(1.0, 0.0), |acc, &p| acc.mul(fs2.sub(p)));
    let k = k_hp * num.div(den).0;
    let b = poly(&zeros).iter().map(|c| k * c.0).collect();
    let a = poly(&poles).iter().map(|c| c.0).collect();
    (b, a)
}

/// `scipy.signal.lfilter(b, a, x)` from rest (direct form II transposed), `a[0]` = 1.
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64]) -> Vec<f64> {
    let order = b.len().max(a.len());
    let (b, a) = (padded(b, order, a[0]), padded(a, order, a[0]));
    let mut z = vec![0.0f64; order - 1];
    x.iter()
        .map(|&xi| {
            let y = b[0] * xi + z.first().copied().unwrap_or(0.0);
            for k in 0..order - 1 {
                let next = if k + 1 < order - 1 { z[k + 1] } else { 0.0 };
                z[k] = b[k + 1] * xi + next - a[k + 1] * y;
            }
            y
        })
        .collect()
}

fn padded(c: &[f64], len: usize, a0: f64) -> Vec<f64> {
    let mut v: Vec<f64> = c.iter().map(|x| x / a0).collect();
    v.resize(len, 0.0);
    v
}

/// The 48 Hz, 5th-order high-pass at `sr`, applied once from rest.
pub fn highpass(x: &[f32], sr: u32) -> Vec<f64> {
    let (b, a) = butter_highpass(5, 48.0, sr as f64);
    lfilter(&b, &a, &x.iter().map(|&v| v as f64).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn designs_the_inference_filter_at_16k() {
        // rustrvc_core::dsp's constants: SciPy's butter(5, 48, "high", fs=16000).
        let b = [0.9699606451838447, -4.849803225919223, 9.699606451838447, -9.699606451838447, 4.849803225919223, -0.9699606451838447];
        let a = [1.0, -4.939001819168364, 9.757863526739543, -9.639544849413458, 4.761506797356209, -0.9408236532054606];
        let (gb, ga) = butter_highpass(5, 48.0, 16000.0);
        for (g, w) in gb.iter().zip(&b).chain(ga.iter().zip(&a)) {
            assert!((g - w).abs() < 1e-12, "{g} vs {w}");
        }
    }

    #[test]
    fn lfilter_impulse_starts_at_b0() {
        let (b, a) = butter_highpass(5, 48.0, 40000.0);
        let mut x = vec![0.0; 8];
        x[0] = 1.0;
        let y = lfilter(&b, &a, &x);
        assert!((y[0] - b[0]).abs() < 1e-15);
        assert!((y[1] - (b[1] - a[1] * b[0])).abs() < 1e-12);
    }
}
