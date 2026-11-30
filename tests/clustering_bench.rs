//! Run with: cargo test --release --test clustering_bench -- --ignored --nocapture
//! Synthetic CPU comparison of the public fits, not a reproduction of the paper.
use boquilahub::api::ml::{EMeans, KMeans};
use std::{hint::black_box, time::Instant};

const CASES: [(usize, usize, usize); 6] = [
    (100, 2, 8),
    (1000, 2, 8),
    (10000, 2, 8),
    (10000, 3, 20),
    (100000, 3, 20),
    (10000, 64, 32),
];

fn timed<T>(fit: impl FnOnce() -> T) -> f64 {
    let start = Instant::now();
    let result = fit();
    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
    black_box(result);
    elapsed
}

// Alternate warmed fits; measure fitting without result destruction or scoring.
fn paired<A, B>(
    mut a: impl FnMut() -> A,
    mut b: impl FnMut() -> B,
    repeats: usize,
) -> [Vec<f64>; 2] {
    let mut times = [Vec::new(), Vec::new()];
    for repeat in 0..repeats {
        for index in if repeat % 2 == 0 { [0, 1] } else { [1, 0] } {
            times[index].push(if index == 0 {
                timed(&mut a)
            } else {
                timed(&mut b)
            });
        }
    }
    times
}

fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn points(n: usize, d: usize, k: usize, separated: bool, state: &mut u64) -> Vec<Vec<f64>> {
    let centers: Vec<Vec<f64>> = (0..k)
        .map(|_| (0..d).map(|_| uniform(state) * 20.0).collect())
        .collect();
    (0..n)
        .map(|_| {
            let group = (uniform(state) * k as f64) as usize;
            (0..d)
                .map(|j| {
                    if separated {
                        centers[group][j] + (uniform(state) - 0.5) * 0.1
                    } else {
                        uniform(state) * 2.0 - 1.0
                    }
                })
                .collect()
        })
        .collect()
}

fn mse(data: &[Vec<f64>], centers: &[Vec<f64>]) -> f64 {
    data.iter()
        .map(|p| {
            centers
                .iter()
                .map(|c| p.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
                .fold(f64::INFINITY, f64::min)
        })
        .sum::<f64>()
        / data.len() as f64
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

#[test]
#[ignore = "manual release benchmark"]
fn compare_clustering() {
    assert!(!cfg!(debug_assertions), "run with --release");
    println!("shape,n,d,k,e_ms,k_ms,speedup,k_mse,e_mse,relative_mse_pct");
    for (n, d, k) in CASES {
        for separated in [true, false] {
            let [mut e_times, mut k_times] = std::array::from_fn(|_| Vec::new());
            let [mut errors, mut e_losses, mut k_losses] = std::array::from_fn(|_| Vec::new());
            for seed in [17, 42, 1234] {
                let data = points(n, d, k, separated, &mut (seed as u64));
                // Warm both methods, then alternate order to reduce ordering bias.
                let e = EMeans::fit(&data, k).unwrap();
                let km = KMeans::fit(&data, k).unwrap();
                let e_loss = mse(&data, &e.centers);
                let k_loss = mse(&data, &km.centers);
                errors.push(100.0 * (e_loss / k_loss - 1.0));
                e_losses.push(e_loss);
                k_losses.push(k_loss);
                let [e, km] = paired(
                    || EMeans::fit(black_box(&data), black_box(k)).unwrap(),
                    || KMeans::fit(black_box(&data), black_box(k)).unwrap(),
                    5,
                );
                e_times.extend(e);
                k_times.extend(km);
            }
            let e = median(&mut e_times);
            let km = median(&mut k_times);
            println!(
                "{},{n},{d},{k},{e:.6},{km:.6},{:.3},{:.8},{:.8},{:.3}",
                if separated { "separated" } else { "uniform" },
                km / e,
                median(&mut k_losses),
                median(&mut e_losses),
                median(&mut errors)
            );
        }
    }
}
