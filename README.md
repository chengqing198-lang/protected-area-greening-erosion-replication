# Satellite greening at protected-area boundaries masks community erosion

![Figure 5 — Global 1-km protected-area boundary Green-Illusion Risk Atlas](figures/Fig5.png)

Reproducible econometric, longitudinal `BioTIME 2.0` BACI, Australian `CAPAD` same-polygon collision, global `sPlotOpen` flora, and `1-km` equal-area `30×30` Green-Illusion Risk Index (`GIRI`) scripts, audited Extended Data tables, and `159.20 mm` pure-vector figures for:

> **Wang, C.** (2026). *Satellite greening at protected-area boundaries masks community erosion*. Zenodo Preprint v1.2.0. https://doi.org/10.5281/zenodo.24915920 (Concept DOI: https://doi.org/10.5281/zenodo.24887506)

## Key Findings
- **Pressure-gated boundary sign flip (`25,962` PREDICTS sites & `216,027` pairs)**: Outside strict `IUCN Ia–II` reserves, `0–2 km` tree cover (`+10.17 pp`, $P = 3.33 \times 10^{-4}$) and MODIS NDVI (`+0.0475`, $P = 6.00 \times 10^{-5}$) stay positive while unweighted richness flattens (`+0.008`, $P = 0.918$) and primary-habitat specialist share turns negative (`-3.39 pp` at `2–5 km`, $P = 0.0122$). Under high Human Footprint, `0–2 km` specialist Jaccard retention drops `-0.0767` ($P = 4.60 \times 10^{-8}$) via species replacement ($\beta_{\mathrm{sim}} = +0.0849$, $P = 3.53 \times 10^{-4}$).
- **Longitudinal turnover & temporal homogenization on greening edges (`175,301` BioTIME 2.0 plot-years across `282` studies)**: Absorbing plot and study-by-year fixed effects, satellite-greening high-pressure borders accelerate Baselga replacement (`+0.0323` to `+0.0394` per decade, $P \le 3.59 \times 10^{-4}$) and faster cross-plot compositional convergence (`-0.0417` Jaccard dissimilarity per decade, $P = 0.0185$).
- **Alien & invasive surge inside strictly positive Australian vegetation-spillover reserves (`14,205` CAPAD polygons × `10,987` sPlotOpen plots)**: Inside two-criterion positive satellite-spillover polygons (`30.92%` of qualifying reserves), `0–2 km` buffers gain tree cover (`+7.82 pp`) yet lose narrow-range native flora (`-0.99 pp` cover, $P = 0.0348$) while surging in GloNAF naturalized aliens (`+3.55 pp` cover, $P = 0.0188$) and GRIIS invasive weeds (`+1.23 pp` richness, $P = 2.14 \times 10^{-4}$), with null pre-gazettal placebos.
- **Global 1-km Target 3 accounting (14,814,679 km²)**. Inside the area of applicability (AOA), 95.96% of high-erosion edges appear green, against a 95.00% background greenness rate for all AOA edges. Among apparent-green edges inside the AOA, 18.91% carry high erosion risk.
- **Low-risk green and governance**. Low-risk green is apparent greenness inside the AOA with GIRI < 0.35. Strict IUCN Ia–II edges exceed multiple-use edges by +6.82 pp at 0–2 km (48.77% vs 41.95%) and +5.69 pp at 2–5 km (44.54% vs 38.84%). The cross-ring contrast between strict 0–2 km and multiple-use 2–5 km edges is +9.93 pp.
- **Strictly pre-designation BACI**. Using year-2000 Human Footprint (HFP) for plots designated after 2000 gives an estimate of -0.0411 (P = 0.0037, n = 632).
- **Unified global 2° strictly out-of-fold AOA recalibration**. The recalibrated AOA gives 95.93% apparent greenness among high-erosion AOA edges and 2.25M km² of high-risk apparent-green perimeter.

## Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python verify_replication_package.py
```

## Hardening scripts and external inputs

The five scripts in `scripts_v1_2_hardening/` preserve the analysis workflow and its original relative project layout. The derived hardening tables are in `tables_v1_2_hardening/`. Run the offline verifier to check the packaged data and figures.

For full recomputation, set `LINE9_PROJECT_ROOT` to the reconstructed project tree containing the original phase directories, manuscript sources and intermediate data. Set `LINE9_DATA_CACHE` to the downloaded geospatial and biodiversity cache. Scripts 01 and 02 accept `LINE9_EXTERNAL_DIAGNOSTICS`, and script 01 reads `LINE9_EXTERNAL_AUDIT_SCRIPT`. Script 05 uses `LINE9_PROSE_AUDITOR` for the prose audit. The archive contains derived tables and figures. Source archives, model matrices and external audit inputs are obtained separately.

## Author, Funding & Licensing
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation; University of Chinese Academy of Sciences.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
- **License**: Software code is MIT licensed; author-created figures, tables, and documentation are CC BY 4.0.
