# Realistic Star System Generator — Design

Goal: a worldbuilding generator with the highest scientific accuracy reasonably
achievable. It must

1. draw random star systems (stars, planets, moons) with realistic abundances, and
2. draw systems *conditioned* on a real star (looked up in public catalogs) and its
   known planets, accounting for which surveys looked at that star and how
   sensitive they were.

Constraints: CPU-first (numpy/scipy/numba; LightGBM where a learned model helps),
no PyTorch unless it becomes clearly necessary.

## 1. Guiding principle

The He–Ford–Ragozzine catalogs are *simulated* populations drawn from explicit,
published generative models fitted to Kepler. A black-box network trained on
them could at best rediscover those models. So the core of this project is a
**modular probabilistic simulator** built from published population models. The
catalogs are used to **validate** our reimplementation (they are exact samples of
the target distribution) and to carry the posterior uncertainty of the model
parameters (each catalog = one ABC posterior draw, recorded in its header).

Machine learning is used where it adds something:

- amortised conditioning when many planets are known (where rejection sampling fails),
- fast emulators of expensive pieces (survey detection probability),
- optionally, an empirical conditional model of the inner system learned straight
  from the catalogs, as a cross-check of the reimplementation.

## 2. Data inventory (`catalogs/`)

| Path | What | Use |
|---|---|---|
| `He_Ford_2026_HM-C/depth_min_0.29/` | Paper IV hybrid model, clustered masses (HM-C), the 100 posterior catalogs with the deepest radius valleys | **primary inner-system model** |
| `stellar_tables/` | Kepler target tables; `star_id` = 1-based row index | join stellar Teff/colour/CDPP to catalogs |
| `stellar_models/`, `papers/` | MIST, BHAC15, ATMO, white-dwarf cooling tables; PDFs of every cited paper | stellar evolution; sources |
| `mr_model/` | Ning+2018 M–R table, Zeng+2019 rocky/iron curves | mass–radius |
| `observational/` | Kepler DR25 KOI table, NASA Exoplanet Archive `ps` and `pscomppars` (date in `RETRIEVED_DATE`) | validation and real-star conditioning |

HM-C's `star_id` maps to `q1_q17_dr25_gaia_berger_fgk_HFR2020b_cleaned.csv` (86,760 stars;
checked by matching masses and radii). The earlier papers' catalogs (H20, Papers I–II) were
only cross-checks and are no longer read.

## 3. Architecture

```
StarSampler ──► Star(s) ──► PlanetSystemSampler ──► MoonSampler ──► System
   (pop. synth)      │        ├─ InnerKeplerModel (HM-C, 3–300 d)
   or RealStar       │        ├─ OuterGiantModel (RV / imaging)
   lookup            │        ├─ ColdSmallPlanetModel (microlensing)
                     │        └─ Assembly + stability (Hill/AMD)
                     └─ Multiplicity (binaries) → S-/P-type planet suppression
Conditioning: SurveySensitivity (transit/RV/astrometry/imaging) + importance
sampling / MCMC over latent structure, LightGBM-amortised for many-planet cases.
```

Each module has: (a) cited source(s), (b) explicit valid range, (c) an
extrapolation rule outside that range with the uncertainty flagged, and (d) tests
against data.

### 3.1 Stars (naturalistic abundance)

Implemented in `starsys.stars` (validated: `docs/validation/census.md`).

- Component initial-mass function taken directly from the 20-pc census
  (Kirkpatrick+2024, table 18, 0.01–8 M☉), Salpeter above 8 M☉. The primary-mass
  function is deconvolved so that primaries + companions reproduce it.
- Ages: thin disk p(age) ∝ exp(−age/5.5 Gyr) over 0–10 Gyr plus 4% thick disk
  (10–12.5 Gyr), fitted to the census white-dwarf count and Teff distribution.
  [Fe/H] from an approximate local age–metallicity relation.
- Evolution: MIST v1.2 isochrones (≥0.1 M☉), BHAC15 (0.075–0.1 M☉), ATMO 2020
  (<0.075 M☉); white dwarfs via the Cummings+2018 MIST IFMR and Montreal cooling
  tables (Bédard+2020); crude NS/BH placeholders.
- Multiplicity fraction from the census (0.1–1.3 M☉) and Duchêne & Kraus 2013 at
  the mass extremes; separations and mass ratios from Duchêne & Kraus 2013;
  hierarchical triples/quadruples with ≥3× nested separations, stable by Mardling & Aarseth (2001).
- Spectral types from the Pecaut & Mamajek dwarf sequence plus luminosity class.

### 3.2 Inner planets, 3–300 d (FGK): HM-C reimplementation

Python/numba port of the Paper IV procedure (§2.2.4 there): f_swp(colour) →
ZTP clusters → ZTP planets per cluster → clustered initial masses → R(M) →
photoevaporation (Lopez+2012 / NR20) → Hill and MMR-overlap spacing → critical
AMD distributed among the planets → e, ω, i_m. Parameters are taken from the 100
catalog headers (posterior draws).

**Validation (done, `docs/validation/hmc_port.md`):** our port, run on the same
stars with each header's parameters, matches the published HM-C physical catalogs
at the noise level for multiplicity, P, R, M, period and radius ratios, e and i_m.
It also exposed that the published catalogs use the Hill-stability AMD criterion
(Julia method redefinition in `amd_stability.jl`), not the MMR-overlap one the
papers describe; the port defaults to the published behaviour.

Improvements the authors list as limitations, adopted where cheap: per-star ages
(instead of a fixed 5 Gyr; the default since 2026-10-15, `attach_planets(age="star")`, through
an effective age normalised to HM-C's Kepler fit and checked against Berger+2020's radius
valley vs age) and stellar XUV scaling with stellar type (not yet: bolometric flux already
scales per star, a separate XUV ratio would need α_pret re-fitted). HM-C's masses above ~4 R⊕
are rescaled to RV measurements (Otegi+2020; `starsys.inner.rv_masses`), as Kepler constrains
only radii there. A metallicity dependence (Petigura+2018; `starsys.inner.metallicity`) shifts
planet masses and the period distribution with [Fe/H], centred on the Kepler field mean so the
Kepler averages are kept.

Attachment to model stars (`starsys.planets`): host colour from Teff via the Mamajek
dwarf sequence with a Kepler-calibrated offset and scatter; validated on Kepler stars
(`docs/validation/planets.md`).

### 3.3 Extensions beyond the fitted domain (each flagged as extrapolation)

- **M dwarfs:** f_swp → ~1, multiplicity and period distribution recalibrated to
  Kepler/TESS M-dwarf occurrence rates (Hsu, Ford & Terrien 2020, which also uses
  SysSim; Dressing & Charbonneau 2015; Ment & Charbonneau 2023 for mid-to-late M).
  Implemented in `starsys.inner.mdwarf` (validated: `docs/validation/planets.md` §4.2):
  more clusters, a born-bare fraction, a lower inner period limit, planet mass ∝ M★
  below 0.5 M☉, and disk-mass-scaled occurrence below 0.1 M☉ (flagged). The four early-M
  parameters are degenerate and drawn per host from the sets that fit equally well.
- **Short periods (0.5–3 d) for FGK stars:** Hsu+2019 occurrence below HM-C's 3 d limit and
  Sanchis-Ojeda+2014's USP trend with stellar type. Implemented in `starsys.inner.short`
  (validated: `docs/validation/planets.md`, backlog B7).
- **Hot stars (F0 and earlier, A):** f_swp extrapolated with a floor; giant planet
  occurrence vs stellar mass from RV surveys of evolved intermediate-mass stars
  (Reffert+2015; Wolthoff+2022).
- **Giant planets, 0.03–30 AU:** occurrence vs semi-major axis from Fulton+2021
  (California Legacy Survey); scaling with stellar mass and metallicity per
  Johnson+2010 and Fischer & Valenti 2005; wide orbits capped by direct-imaging rates
  (Nielsen+2019, Vigan+2021).
  Implemented in `starsys.outer.giants` (validated: `docs/validation/planets.md` §4.3):
  CLS warm/cold giants to 30 au, hot Jupiters and direct-imaging wide giants to
  100 au. The latest and largest samples find no inner-small/outer-giant correlation at
  average metallicity (Bonomo+2025), so none is imposed beyond the shared metallicity
  dependence. Giants and inner systems are reconciled by stability (AMD-Hill or
  Petrovich 2015), redrawing the inner system and the giants' eccentricities.
- **Small planets beyond 300 d:** microlensing mass-ratio function (Suzuki+2016;
  Zang+2025) near and beyond the snow line; η⊕ constraints (Bryson+2021). Packing
  enforced with the same Hill/AMD machinery.
  Implemented in `starsys.outer.small` (validated: `docs/validation/planets.md` §4.4):
  Zang+2025's lower mass-ratio Gaussian beyond the snow line, HM-C's own density at
  300 d, and a log-linear bridge between them (flagged). η⊕ comes out at photoevaporation-aware
  values (Neil & Rogers 2020), below Bryson+2021: it is set by HM-C's envelope model.
- **Binaries:** S-type stability limit (Holman & Wiegert 1999); planet suppression
  in close binaries (Moe & Kratter 2021); circumbinary (P-type) occurrence.
  Implemented in `starsys.binaries` with host rows in `starsys.hosts` (validated:
  `docs/validation/planets.md` §4.5). Transit- and microlensing-fitted rates are field
  averages over binaries, so they are boosted to single-star rates (B ≈ 1.2–1.4, from a mock
  magnitude-limited Kepler sample of the population). The inner pair hosts circumbinary
  planets: the single-star models outside the HW99 limit, plus an empirical 4–10 R⊕ component
  calibrated to Armstrong+2014.
- **Evolved stars and white dwarfs:** engulfment inside the maximum stellar radius,
  adiabatic orbit expansion by M_initial/M_final; WD planet occurrence tied to
  pollution rates.
  Implemented in `starsys.evolved` (validated: §4.6): planets drawn on the progenitor's
  main-sequence state, MIST maximum radii, Mustill & Villaver (2012) tidal engulfment
  ratios, adiabatic expansion; rare flagged pulsar planets; none for black holes.

### 3.4 Derived properties and moons (built in phase 5; `starsys.derived`, `starsys.moons`)

- **Derived planet properties:** orbit-averaged insolation from every star of the system,
  equilibrium temperature, Kopparapu+2014 habitable zone (several stars combined as
  Haghighipour & Kaltenegger 2013), the time spent in an early runaway greenhouse while the
  young star was brighter (Luger & Barnes 2015, from MIST histories), and spin: primordial
  spins (Kokubo & Genda 2010 for rocky planets) slowed by the stellar tide (Gladman+1996) and
  by the moons' tidal migration (angular momentum), giving tidal locking, rotation periods and
  obliquities. Kozai–Lidov cycles from stellar
  companions, quenched by GR and planet–planet precession. Tidal decay on the giant branches
  (Villaver & Livio 2009).
- **Moons** (theory-driven; no exomoon detections to fit):
  - giant planets: regular satellite systems with a total mass ratio ~2e-4 (Canup & Ward
    2006) and 0–5 moons (Cilibrasi+2018);
  - ice giants: captured Triton-like moons;
  - terrestrial planets: giant-impact moons in ~1 of 12 (Elser+2011), only below ~6 Earth
    masses (Nakajima+2022);
  - survival: Hill stability (Domingos+2006) and tidal migration, including the loss of moons
    around close-in planets (Barnes & O'Brien 2002);
  - tidal heating of moons held eccentric in 2:1 chains (Io-like);
  - Kepler exomoon non-detections (Teachey+2018) as an upper-limit check.

### 3.5 Conditioning on a real star (built in phase 6; `starsys.real`)

`python -m starsys.real NAME` or `starsys.real.condition.condition(NAME)`.

1. **Star lookup** (`real.catalog`), offline first: the 20-pc census (Kirkpatrick+2024: system
   hierarchy, initial masses), the NASA Exoplanet Archive (hosts, adopted stellar parameters),
   PASTEL (literature Teff, log g, [Fe/H]), the Bright Star Catalogue (names, V) and the WDS
   (separations the census does not resolve); Gaia DR3 online and cached (GSP-Phot/FLAME
   parameters; white dwarfs from Gentile Fusillo+2021). SIMBAD is not used (not reachable).
2. **The star in the model** (`real.star`): posterior over the system's age and [Fe/H] and each
   component's initial mass, by importance sampling the population prior through the
   generator's own stellar evolution; masses integrated on a log grid plus the MIST isochrone
   nodes for evolved stars. Companion orbits deprojected from the projected separation.
3. **Known planets** (`real.known`): NASA archive, true masses, minimum masses and measured
   radii kept apart from mass–radius estimates.
4. **Survey sensitivity** (`real.surveys`): the star's archival RVs (HARPS RVBank, HIRES
   Butler+2017; CARMENES DR1 epochs) with an expected-Δχ² test, or a monitoring probability
   calibrated on the 20-pc census; TESS sectors (tess-point) with a noise budget; Kepler DR25
   detection efficiency for Kepler hosts; Gaia DR3 RUWE; direct imaging with ATMO 2020
   hot-start magnitudes and a typical deep contrast curve, for imaged systems.
5. **Inference** (`real.condition`): importance sampling of prior systems. Known planets are
   matched with kernels in (P or a, R, M or M sin i at the system's orientation) by the best
   assignment; transiting ones by viewing each system from within the matched planet's transit
   band (exact, since the orientation is free); unmatched known planets are inserted at a 5σ
   penalty; every other planet is weighted by (1 − p_det). Kernels are widened (and then the
   insertion penalty softened) only as far as needed for an effective sample size of 200. The
   chosen systems take the measured values; derived properties and moons are recomputed.
   The planned MCMC over cluster structure and a learned proposal were not needed: the
   view trick and the tempering keep systems with up to 8 known planets at ESS 200 from
   80,000 prior draws.

### 3.6 Output (step 4 of the plan; `starsys.generate`, `starsys.describe`, `starsys.export`)

`python -m starsys -n N [--seed S] [--spectral G] [--habitable] [--json F] [--tables D]` or
`starsys.generate.generate(N)`, which runs stars, planets (with derived properties) and moons
and returns a `Systems` bundle of the four tables; conditioned systems convert with
`Systems.from_conditioned` (`python -m starsys.real NAME --show K --json F`).

- **Summaries** (`describe.system_text`): one block per star (spectral type, mass, radius,
  Teff, L, its orbit, habitable-zone distances), a planet table (name, class, orbit, mass,
  radius, insolation, T_eq, illustrative surface temperature, notes) and the moons.
- **Labels:** names (A, B ...; planets b, c ... by period; circumbinary "AB b"; moons I, II ...),
  planet class ("temperate Earth-size", "hot Jupiter"), climate and the illustrative surface
  temperature of rocky planets (A9, `describe.surface_temperature`).
- **Exports** (`export`): nested JSON per system (schema `starsys.system/1`, units included;
  the input format of the planned viewer, §3.7), and flat CSV/Parquet tables with the labels
  as extra columns.

### 3.7 Viewer, galaxy and star map (phase 7; `starsys.ids`, `starsys.view`, `starsys.galaxy`, `starsys.realstars`)

- **Stable IDs** (`starsys.ids`): stars are drawn in blocks of 64 whose seed is a hash of the
  block address; planets and moons of one system alone from a seed derived from the block seed
  and the star's index. So a system is a pure function of its ID (`S<master>-<k>` for the
  sequence, `G<ix>.<iy>.<iz>-<j>` for a galaxy sector, `G<t>:<ix>.<iy>.<iz>-<j>` for a
  brightness-tier cell) and the star map can draw stars only, then planets on click,
  identically. A real star's one system (`R:<name>`) is conditioned with a seed fixed by its
  catalogue identifier, so it is the same in every session.
- **System viewer** (`python -m starsys.view`, PySide6): Pioneer-style hierarchical system map
  (one row per star, planets left to right, moons below; procedural artwork from
  `starsys.view.art`, deterministic per body, physics-guided palettes), an orbit view at true
  separations (face-on, linear/log, habitable zones, time controls), a body tree and a
  plain-language information panel; the Sun opens the real Solar System (`starsys.real.solar`) (stellar orbits barycentric, each in its star's colour: the members of each pair
  opposite about their centre of mass); Previous/Next over a seed sequence or a real star's
  conditioned realisations; opened from the star map, Next jumps to a random system of the
  galaxy (every system equally likely, a fixed sequence per starting star) and Previous walks
  back. Artwork is re-rendered at the zoom (up to 1024 px) in worker threads.
- **Galaxy** (`starsys.galaxy`): empirical Milky Way density (Reid et al. 2019 spiral arms,
  Bland-Hawthorn & Gerhard 2016 discs and bar, Juric et al. 2008 halo; local normalisation from
  the 20-pc census), coordinate-seeded 10-pc sectors with Poisson counts, populations (ages,
  [Fe/H]) by component and radius, young stars confined to the arms. Brightness tiers: systems
  whose primary is a living star of 1.5-3, 3-8 and >= 8 Msun are drawn in 80, 160 and 1280-pc
  cells of their own (the >= 8 Msun ones, ~2e5, for the whole galaxy), so the bright stars seen
  from afar are the ones found on arrival. Evolved primaries of 0.7 to below 1.5 solar
  masses occupy four additional tiers. The map scales loading radii with local density and
  adjusts displayed giant brightness for the sampling fraction. See
  [resolved bulge validation](docs/validation/bulge.md).
- **Real stars** (`starsys.realstars`): the 20-pc census and the Hipparcos Survey are placed as
  they are; a procedural system is removed exactly when those catalogues would contain it
  (their selection functions), so the generated stars fill only what the catalogues miss.
- **Star map** (`python -m starsys.view --galaxy`): pyqtgraph OpenGL; one star field at every
  zoom: the N brightest stars in view (6000, up to 30000 for the whole galaxy; every star in
  close views) of the real stars and the loaded tier cells, sized against a smooth function
  of the zoom (no jumps), each tier fading out as a whole once the view outgrows its
  cells, against the unresolved glow of the old stars; search, click or double-click to
  centre, right-drag to move, open a system (real stars run the conditioning of §3.5).

## 4. Phases

1. **Data layer:** catalog readers joined to stellar tables; loaders; tests (done).
2. **HM-C port + validation** against the HM-C catalogs (done).
3. **Star population synthesis** + 10/20-pc calibration (done).
4. **Extensions** (M dwarfs, giants, cold small planets, binaries, evolved stars) (done).
5. **Moons** and derived planet properties (T_eq, insolation, tidal locking,
   habitable-zone flags), plus Kozai–Lidov cycles and tidal decay around giant stars (done
   2026-10-15).
6. **Real-star conditioning** + survey-sensitivity models (done 2026-10-15).
7. **Learned components** (amortised conditioning, detection emulators) — added
   where profiling shows they pay off.
8. **Usability** (plan steps 4–5): summaries and exports (done 2026-10-15), interactive
   system viewer, procedural Milky Way and 3D star map (done 2026-10-15/16, §3.7).

Each phase ends with a validation report (plots + metrics against data).

Current status and the concrete plan for the next phase: `docs/NEXT_STEPS.md`. What the model
assumes where data run out, the alternatives, and the user settings that span them:
`docs/ASSUMPTIONS.md`.
