# Satellite greening at protected-area boundaries masks community erosion

![Figure 5 — Global 1-km protected-area boundary Green-Illusion Risk Atlas](figures/Fig5.png)

Reproducible cross-boundary econometric, Australian `CAPAD` same-polygon collision, longitudinal `BioTIME 2.0` BACI, global `sPlotOpen` flora, and `1-km` equal-area `30×30` Green-Illusion Risk Index (`GIRI`) scripts, audited Extended Data tables, and `159.20 mm` pure-vector figures for:

> **Wang, C.** (2026). *Satellite greening at protected-area boundaries masks community erosion*. Zenodo Preprint v1.3.0. Concept DOI: https://doi.org/10.5281/zenodo.24887506

## Key Findings
- **Pressure-gated boundary sign flip (`25,962` PREDICTS sites & `216,027` pairs; `15,141` dated sPlotOpen plots)**: Outside strict `IUCN Ia–II` reserves, `0–2 km` tree cover (`+10.17 pp`, *P* = 3.33 × 10⁻⁴) and MODIS NDVI (`+0.0475`, *P* = 6.00 × 10⁻⁵) stay positive while unweighted richness flattens (`+0.008`, *P* = 0.918) and primary-habitat specialist share turns negative (`-3.39 pp` at `2–5 km`, *P* = 0.0122; date-provable strict subset: `-3.81 pp`, 95% CI `[-7.76, +0.15]`, NDVI `+0.0078`, *P* = 0.576). Under high Human Footprint, `0–2 km` specialist Jaccard retention drops `-0.0767` (*P* = 4.60 × 10⁻⁸) via active species replacement ($eta_{\mathrm{sim}} = +0.0849$, *P* = 3.53 × 10⁻⁴).
- **Alien & invasive surge inside strictly positive Australian vegetation-spillover reserves (`14,205` CAPAD polygons × `10,987` sPlotOpen plots)**: Strictly positive two-criterion vegetation spillovers occur in `30.92%` of qualifying Australian reserves (`947 / 3,063`). Colliding those exact polygons with ground plots (`n = 3,314` across `604` clusters for tree cover; `n = 3,311` across `602` clusters for species-share models after multi-strata deduplication), `0–2 km` buffers gain tree cover (`+7.82 pp`, *P* = 0.0495) yet lose narrow-range native flora (`-0.99 pp` cover, *P* = 0.0348) while surging in GloNAF naturalized aliens (`+3.55 pp` cover, *P* = 0.0188) and GRIIS invasive weeds (`+1.23 pp` richness, *P* = 2.14 × 10⁻⁴), with null pre-gazettal placebos (`n = 2,412` plots).
- **Longitudinal turnover & temporal homogenization on greening edges (`175,301` BioTIME 2.0 plot-years across `282` studies)**: Absorbing plot and study-by-year fixed effects, any-edge switchers (`n = 1,013`) lose baseline Jaccard retention (`-0.0333`, *P* = 0.0416); restricting strictly to post-2000 switchers stratified on pre-designation year-2000 Human Footprint (`n = 632`) sharpens high-pressure loss to `-0.0411` (*P* = 0.0037). Satellite-greening high-pressure borders accelerate Baselga replacement (`+0.0323` to `+0.0394` per decade, *P* ≤ 3.59 × 10⁻⁴) and faster cross-plot homogenization (`-0.0417` Jaccard dissimilarity per decade, *P* = 0.0185).
- **Global 93,390-plot `sPlotOpen` biome pathways & `1-km` Target 3 accounting (`14,814,679 km²`)**: Across all `93,256` global flora plots (`10,425` clusters), `0–2 km` edges gain alien occurrence (`+4.65 pp`) and cover (`+2.11 pp`) while losing narrow-range natives (`-2.13 pp`). Across Earth's `14.81 M km²` terrestrial `0–5 km` protected-area perimeter, `95.96%` of high-erosion edges inside the Area of Applicability (AOA) appear green (`95.00%` AOA background greenness), `18.91%` of apparent-green AOA edges (`2.23 M km²`) carry high green-illusion risk, and `2.38 M km²` remain tropical and montane monitoring blind spots outside the AOA.
- **Strict governance & unified 2° out-of-fold AOA recalibration**: Low-risk green perimeter (`GIRI < 0.35` inside AOA) is higher along strict `IUCN Ia–II` edges than multiple-use edges by `+6.82 pp` at `0–2 km` (`48.77%` vs `41.95%`) and `+5.69 pp` at `2–5 km` (`44.54%` vs `38.84%`; cross-ring contrast `+9.93 pp`). Unified global 2° strictly out-of-fold AOA recalibration yields `85.88%` AOA coverage (`+1.95 pp`), `95.93%` apparent greenness among high-erosion edges (`-0.03 pp`), `18.63%` high-risk prevalence among green edges (`-0.28 pp`), and `2.25 M km²` of high-risk apparent-green perimeter.

## Figure Index (`v1.3.0`, Sequential Manuscript Order)
All six `159.20 mm` pure-vector TrueType (`Times New Roman`) PDFs and high-resolution PNG previews in `figures/` follow exact sequential manuscript appearance:
1. `figures/Fig1.{pdf,png}` — Global 135,089-plot observational network and satellite-vs-ground ruler divergence (`PREDICTS` & dated `sPlotOpen`).
2. `figures/Fig2.{pdf,png}` — Australian `CAPAD` same-polygon collision (`n = 3,311–3,314`), pressure amplification, three-way dose–response, and null pre-gazettal placebo.
3. `figures/Fig3.{pdf,png}` — `BioTIME 2.0` longitudinal BACI switching, decadal Baselga species replacement, and temporal homogenization on satellite-greening edges.
4. `figures/Fig4.{pdf,png}` — Global `93,390`-plot `sPlotOpen` biome invasion pathways, trait convergence, and cropland–reserve corridors.
5. `figures/Fig5.{pdf,png}` — Global `1-km` equal-area `30×30` Green-Illusion Risk Index (`GIRI`) atlas, Area of Applicability blind spots, biome/national breakdowns, and 2° spatial block-CV calibration.
6. `figures/EDFig1.{pdf,png}` — Ensemble uncertainty, fixed-distance `IUCN` governance contrasts, threshold sensitivity, and 120-model predictor-ablation robustness.

## Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python verify_replication_package.py
```

## Hardening Scripts and External Inputs
The five scripts in `scripts_v1_2_hardening/` preserve the methodological hardening workflow and its original relative project layout, with derived audit tables in `tables_v1_2_hardening/`. Run `verify_replication_package.py` to verify all packaged data digests, accounting totals, block-CV metrics, and pure-vector figure PDFs offline.

For full end-to-end recomputation from upstream public repositories (`PREDICTS`, `BioTIME 2.0`, `sPlotOpen`, `WDPA`, `CAPAD 2020`, `GloNAF`, `GRIIS`, `EarthEnv`, `MODIS`, `Human Footprint`), set `LINE9_PROJECT_ROOT` to the reconstructed project tree and `LINE9_DATA_CACHE` to the downloaded geospatial and biodiversity cache. Scripts 01 and 02 accept `LINE9_EXTERNAL_DIAGNOSTICS`, and script 01 reads `LINE9_EXTERNAL_AUDIT_SCRIPT`. Script 05 uses `LINE9_PROSE_AUDITOR` for optional text auditing. This archive contains derived tables, scripts, references, and publication-ready figures; raw upstream archives are obtained directly from their original open-access providers.

## Author, Funding & Licensing
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Center for Integrative Conservation, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences, Mengla, Yunnan 666303, China; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation, Mengla, Yunnan 666303, China; University of Chinese Academy of Sciences, Beijing 100049, China.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
- **License**: Software code is MIT licensed; author-created figures, tables, and documentation are CC BY 4.0.
