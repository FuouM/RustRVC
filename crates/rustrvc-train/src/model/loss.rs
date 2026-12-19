//! `train/losses.py` and the mel L1 of `train/train.py`.

use burn::prelude::*;

/// `discriminator_loss`: least squares, real toward 1 and generated toward 0. Also the
/// per-discriminator terms for logging.
pub fn discriminator(real: &[Tensor<2>], fake: &[Tensor<2>]) -> (Tensor<1>, Vec<Tensor<1>>, Vec<Tensor<1>>) {
    let r: Vec<Tensor<1>> = real.iter().map(|d| (d.clone().neg() + 1.0).powi_scalar(2).mean()).collect();
    let g: Vec<Tensor<1>> = fake.iter().map(|d| d.clone().powi_scalar(2).mean()).collect();
    let total = r.iter().zip(&g).map(|(a, b)| a.clone() + b.clone()).reduce(|a, b| a + b).expect("discriminators");
    (total, r, g)
}

/// `generator_loss`: generated logits toward 1.
pub fn generator(fake: &[Tensor<2>]) -> (Tensor<1>, Vec<Tensor<1>>) {
    let l: Vec<Tensor<1>> = fake.iter().map(|d| (d.clone().neg() + 1.0).powi_scalar(2).mean()).collect();
    (l.iter().cloned().reduce(|a, b| a + b).expect("discriminators"), l)
}

/// `feature_loss`: twice the summed mean absolute difference of every feature map, the
/// real side detached.
pub fn feature(real: &[Vec<Tensor<3>>], fake: &[Vec<Tensor<3>>]) -> Tensor<1> {
    real.iter()
        .zip(fake)
        .flat_map(|(r, g)| r.iter().zip(g))
        .map(|(r, g)| (r.clone().detach() - g.clone()).abs().mean())
        .reduce(|a, b| a + b)
        .expect("feature maps")
        * 2.0
}

/// `kl_loss(z_p, logs_q, m_p, logs_p, z_mask)`.
pub fn kl(z_p: Tensor<3>, logs_q: Tensor<3>, m_p: Tensor<3>, logs_p: Tensor<3>, mask: Tensor<3>) -> Tensor<1> {
    let kl = logs_p.clone() - logs_q - 0.5 + (z_p - m_p).powi_scalar(2) * (logs_p * -2.0).exp() * 0.5;
    (kl * mask.clone()).sum() / mask.sum()
}

/// `F.l1_loss(a, b)`.
pub fn l1(a: Tensor<3>, b: Tensor<3>) -> Tensor<1> {
    (a - b).abs().mean()
}
