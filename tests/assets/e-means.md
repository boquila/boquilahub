# E-means

CPU implementation based on [Bessa et al., Algorithm 1 / Appendix H](https://arxiv.org/html/2611.09501v1)
and [Faiss NumpyEmeans 1.16.0](https://github.com/facebookresearch/faiss/tree/v1.16.0/contrib/e_means).

For batch count `n`, sum `s`, mass `N`, center `c` and scheduled step `alpha`:

- `N_new = (1-alpha)*N + alpha*n`
- `c_new = c + (alpha*n/N_new)*(s/n-c)`

`EMeans::fit` uses seed 1234 and keeps the closing fit with the lowest assigned
SSE. A five-pass cosine schedule calibrates updates; a verified fixed point can
stop earlier. After five passes, two passes without 0.1% improvement stop the
run, capped at 25. One cluster returns its exact mean without EMA passes.
`epochs` counts executed passes; `fit_with_params` uses an exact budget and seed.
Closing centers are means of the returned labels, which need not be their nearest
assignments. SSE uses direct residuals to avoid cancellation.

Local choices: scaled f64 input, specialized 2D/3D distances, sampled farthest-first
seeds from at most `32*k` rows, and every row visited including batch tails.
Faiss defaults supply initial mass `2^-16`, split perturbation `1e-4`, and the
quality batch law through 16 dimensions (throughput law above that). Every five
batches, clusters below 0.1 times average mass can split mass-weighted donors.
Revival is disabled for batches smaller than k to avoid destroying valid groups.
Memory is O(nd + kd + n); each pass costs O(nkd). The GUI clusters PCA coordinates
and times only fitting. No Python runtime or new dependency is required.

## Verification

`cargo test --test e-means --test ml --lib`

[e-means-oracle.json](e-means-oracle.json) records Faiss inputs, settings, expected
centers/labels, revival counts, and source hashes (faiss-cpu 1.16.0, NumPy 2.5.5,
one thread). Tests check exact labels and centers within `2e-6*(1+abs(expected))`,
plus adaptive stopping, scaling, invalid input, separated groups and GUI behavior.
To regenerate, reproduce Rust scaling, seeding, shuffle order and split uniforms;
convert data/seeds to float32 and feed NumpyEmeans the same batches through
`begin`, `accumulate`, `update`, `end_epoch`, and `finalize`. Disable revival for
`B < k`, scatter final labels to input order, and restore the center scale.

## Benchmark

`cargo test --release --test clustering_bench -- --ignored --nocapture`

The synthetic comparison alternates warmed public fits across three seeds and
reports median timing and nearest-center error. Scoring is outside the timer.
Speed and quality depend on the data; this does not reproduce GPU paper results.
