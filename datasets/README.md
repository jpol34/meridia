# `datasets/`

## `real_planets.json` — Phase 5.1-A real-confirmed-planet validation set

**Purpose.** A frozen, real-world validation set used to measure divergence between a champion
detector's recall on synthetic injections vs. its recall on real, confirmed transiting planets
(`docs/ROADMAP.md` Phase 5.1). Loaded/typed by `src/meridia/data/real_planet_set.py`
(`RealPlanetStar`/`RealPlanetSet`, built in Phase 5.1-B). This file is the actual curated data;
every field was pulled from a real source — nothing here is fabricated, estimated, or
hand-guessed.

### Data source and query

1. **Confirmed-TOI catalog**: NASA Exoplanet Archive TAP sync service, `toi` table, queried
   2026-09-09:

   ```
   https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=
     select tid, toi, tfopwg_disp, pl_orbper, pl_tranmid, pl_trandurh, pl_trandep, sectors
     from toi
     where tfopwg_disp in ('CP','KP')
   &format=csv
   ```

   `tfopwg_disp in ('CP','KP')` restricts to Confirmed Planet / Known Planet dispositions — the
   vetted, real TOIs (not candidates). This returned 1422 rows / 1281 unique TIC IDs. Note: the
   `sectors` column in this table was empty for every returned row (not populated by the archive
   for this query at the time of the pull) — sector count/cadence were instead determined directly
   from MAST (see step 2), not from this column.

2. **Real per-star MAST observation metadata**: of the 1281 unique TIC hosts, 1100 have a
   primary-TOI orbital period in [0.5, 15] days — this project's actual search range
   (`docs/ROADMAP.md`'s "Confirmed facts about the current data regime"). Those 1100 TIC IDs were
   queried in batches of 150 against `astroquery.mast.Observations.query_criteria` (`obs_collection
   ="TESS"`, `provenance_name="SPOC"`, `dataproduct_type="timeseries"`) — the real, live MAST
   archive, not a static/cached list. This returned every real SPOC timeseries observation
   (sector, exposure time, time baseline) for each star. **103** of the 1100 have observations in
   exactly one TESS sector (this project's single-sector-per-star data regime).

3. **Manifest disjointness** (`RealPlanetSet`/`assert_disjoint_from_manifest`): of those 103,
   3 TIC IDs (139375960, 44792534, 281408474) already appear in `configs/smoke_dataset.yaml`'s
   existing DEV/VALIDATION/HOLDOUT star list — dropped per the requirement that this set be
   disjoint from the existing manifest, rather than modifying that manifest. This left **100**
   final stars — landing exactly in the requested 50-100 range without needing to broaden the
   period window or relax the single-sector filter.

4. **Real per-star cadence** (`Cadence.TWO_MINUTE` / `Cadence.FAST_20S`): determined by actually
   invoking this project's own `data/download.py::download_light_curve` for each of the 100 stars
   (the same function `prepare-data`/`evaluation` use), downloading the real SPOC FITS light curve
   from MAST into `.cache/meridia/`, and reading the real `TIMEDEL` FITS header value from the
   downloaded file (0.0013888888... days = 120s = 2-minute cadence; 0.0002314814... days = 20s =
   fast cadence — both values landed exactly on these two constants across all 100 stars, with no
   ambiguous cases) plus confirming `a_fast` in the resolved local cache path for the 20s
   products, matching the mechanism `ROADMAP.md`'s data-regime note describes. All 100 downloads
   succeeded — no star had to be excluded for an unreachable/undetermined cadence.

5. **Ephemeris fields**: `period_days` (`pl_orbper`), `epoch_btjd` (`pl_tranmid`, converted from
   BJD to this project's BTJD time base via `BJD - 2457000`, matching
   `RealPlanetStar.epoch_btjd`'s documented convention), `duration_hours` (`pl_trandurh`),
   `depth_ppm` (`pl_trandep`) — all taken directly from the TOI catalog row, unmodified.
   `n_observed_events` is derived from the real MAST observation time baseline (`t_max - t_min`
   for that star's single sector) divided by the real catalog period, floored and +1 (an
   inclusive transit count over the real observed baseline) — not assumed from period alone.

### Resulting set

- **100 stars total**: **15 open** (dev-iteration subset) / **85 sealed** (held out, gated behind
  `allow_sealed=True`). Split is a deterministic hash of `tic_id` (not the project's
  `assign_split`, since `RealPlanetSet` is deliberately standalone — see
  `real_planet_set.py`'s module docstring), threshold 0.12, applied after sorting by `tic_id` for
  reproducibility.
- **Cadence**: 71 two-minute-cadence, 29 fast (20s)-cadence stars — cadence is per-star real data,
  not assumed uniform.
- **Disposition**: 46 `CP` (confirmed planet), 54 `KP` (known planet).
- **Period range**: 1.24 - 14.84 days (real single-sector confirmed TOIs happened to span this
  sub-range of the requested 0.5-15d window — no star in the raw single-sector candidate pool had
  a period under ~1.2d).
- **Observed-event-count range**: 2 - 40 real observed transits (derived from real MAST time
  baseline / real period, see above). The low end (2 events) is the real ceiling imposed by a
  single ~27-day TESS sector at these periods — an eventual sub-2-event / P>15d star does not exist
  in a single sector by construction, so it isn't in the requested 0.5-15d regime; this matches
  `ROADMAP.md`'s own note that "at P=15d, [a star has] 1-2" observed transits.
- **Depth range**: 635 - 166,590 ppm (real catalog depths — the top end is a very deep, likely
  grazing/small-star transit; included deliberately rather than filtered out, to keep the set's
  depth/SNR diversity real rather than curated toward "easy" cases).

### Caveats / what was NOT done

- No stars were excluded for missing/unreachable cadence data — all 100 downloads succeeded.
- The `sectors` column in the TOI table itself was not usable (empty); single-sector status was
  independently confirmed against live MAST observation records, not assumed from the catalog.
  Because of this, the search was restricted to TICs with a primary period in the project's actual
  0.5-15d regime before checking sector count (querying all 1281 unique TICs' full MAST records was
  not attempted — out of the 1100 in-period TICs, 103 turned out to be single-sector, of which 100
  survived the manifest-disjointness check; no attempt was made to search the ~181 out-of-period
  TOIs for additional single-sector candidates, since 100 already met the requested set size).
- `RealPlanetSet` is deliberately NOT checked against a project-wide injection-universe TIC list
  here (`assert_disjoint_from_injection_universe` exists but wasn't invoked at assembly time) —
  per `real_planet_set.py`'s own docs, for this project the DEV/VALIDATION/HOLDOUT manifest check
  already subsumes that for the single dataset (`configs/smoke_dataset.yaml`) currently in use. A
  caller assembling a stricter, multi-config guarantee should call it explicitly with the union of
  every `configs/*_dataset.yaml`'s star list.
