# Resolved bulge and old populations

The model selects primaries of 0.7 ≤ M/M☉ < 1.5 in MIST phases 2–5. This includes
the base of the red giant branch, core helium burning and AGB evolution. Companions
and planets use the standard generation pipeline. A fixed sample of 100,000 candidates
per population sets the expected rate using the census mass weights. The thin disc
uses the solar-radius rate throughout, while the actual draws use the cell's metallicity
distribution. The radial variation of that rate remains an approximation.

Each tier draws an independent Poisson sample. Their shares sum to one. The map
and random walk exclude matching giant rows from ordinary sectors. Old sector IDs
remain readable, even for these excluded rows. Code combining raw sectors and tiers
should apply the same filter as `realstars.procedural_kept`.

| Tier | Cell width (pc) | Share | Bulge primaries in central cell | Phase 3 | Median L/L☉ | 95th percentile L/L☉ |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1280 | 1/8192 | 2308 | 7.9% | 3.29 | 58.1 |
| 5 | 320 | 31/8192 | 4691 | 8.0% | 3.26 | 62.0 |
| 6 | 80 | 480/8192 | 1242 | 8.8% | 3.29 | 65.4 |
| 7 | 30 | 15/16 | 1080 | 7.3% | 3.30 | 62.3 |

These are internal regression baselines for cells containing (8150, 0, 0) pc.
Integrating the bulge density on a finer 16³ grid gives expected counts of
2330, 4604, 1282 and 1091 respectively. All four samples lie within two Poisson
standard deviations of the expected values.
Phase 3 includes core-helium-burning stars and is a proxy for the red clump.
The checks assess consistency across tiers. Independent validation against an
observed bulge luminosity function remains open.

The viewer multiplies sampled giants’ display flux by the active sampling fraction
raised to −0.65. This exponent is a display choice. With the default camera centred
on the Galaxy at 40 kpc and 40° elevation, the magnitude cutoff selected 19,680 O/B
systems and 4,858 bulge giants. Full inverse weighting left only 2,799 O/B systems,
and without weighting the cutoff excluded all bulge giants. The regression test
checks that arm tracers exceed half the point budget and bulge giants exceed 5%
in that view.

The viewer reduces cloud opacity separately for each population as giants become
visible. This visual approximation does not conserve
photometric flux. Stellar properties and exports are unchanged.

At the central coordinates with an 8 pc camera distance, the viewer requested eight
10 pc sectors. Preparing all 28 non-global cells took 1.82 s in one headless run
with central giant cells already cached. At 40 pc the viewer requested no ordinary
sectors and the 40 non-global cells took 0.96 s. These timings exclude galaxy-wide
loading, rendering and GPU uploads.

Run the regression checks with
`QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_galaxy.py tests/test_view.py`.
