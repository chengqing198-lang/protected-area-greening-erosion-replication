# Satellite greening at protected-area boundaries masks community erosion

![Figure 5 — Global 1-km protected-area boundary Green-Illusion Risk Atlas](figures/Fig5.png)

Reproducible econometric, longitudinal `BioTIME 2.0` BACI, Australian `CAPAD` same-polygon collision, global `sPlotOpen` flora, and `1-km` equal-area `30×30` Green-Illusion Risk Index (`GIRI`) scripts, audited Extended Data tables, and `159.20 mm` pure-vector figures for:

> **Wang, C.** (2026). *Satellite greening at protected-area boundaries masks community erosion*. Zenodo Preprint v1.0.0. https://doi.org/10.5281/zenodo.24887507 (Concept DOI: https://doi.org/10.5281/zenodo.24887506)

## Key Findings
- **Pressure-gated boundary sign flip (`25,962` PREDICTS sites & `216,027` pairs)**: Outside strict `IUCN Ia–II` reserves, `0–2 km` tree cover (`+10.17 pp`, $P = 3.33 \times 10^{-4}$) and MODIS NDVI (`+0.0475`, $P = 6.00 \times 10^{-5}$) stay positive while unweighted richness flattens (`+0.008`, $P = 0.918$) and primary-habitat specialist share turns negative (`-3.39 pp` at `2–5 km`, $P = 0.0122$). Under high Human Footprint, `0–2 km` specialist Jaccard retention drops `-0.0767` ($P = 4.60 \times 10^{-8}$) via species replacement ($\beta_{\mathrm{sim}} = +0.0849$, $P = 3.53 \times 10^{-4}$).
- **Longitudinal turnover & temporal homogenization on greening edges (`175,301` BioTIME 2.0 plot-years across `282` studies)**: Absorbing plot and study-by-year fixed effects, satellite-greening high-pressure borders accelerate Baselga replacement (`+0.0323` to `+0.0394` per decade, $P \le 3.59 \times 10^{-4}$) and faster cross-plot compositional convergence (`-0.0417` Jaccard dissimilarity per decade, $P = 0.0185$).
- **Alien & invasive surge inside strictly positive Australian vegetation-spillover reserves (`14,205` CAPAD polygons × `10,987` sPlotOpen plots)**: Inside two-criterion positive satellite-spillover polygons (`30.92%` of qualifying reserves), `0–2 km` buffers gain tree cover (`+7.82 pp`) yet lose narrow-range native flora (`-0.99 pp` cover, $P = 0.0348$) while surging in GloNAF naturalized aliens (`+3.55 pp` cover, $P = 0.0188$) and GRIIS invasive weeds (`+1.23 pp` richness, $P = 2.14 \times 10^{-4}$), with null pre-gazettal placebos.
- **Global `1-km` Kunming–Montreal Target 3 perimeter accounting (`14,814,679 km²` across `135,089` training plots)**: Under zero-leakage `2° × 2°` spatial block cross-validation (`AUC = 0.8811` alien cover, `0.8608` narrow-native absence) and Meyer–Pebesma applicability mapping (`83.93%` inside AOA; `2.38M km²` tropical/montane blind spots), **`95.96%` (`2,234,021 km²`)** of all `2.33M km²` high-erosion perimeter cells inside the AOA are masked beneath apparent satellite greenness or greening, whereas strict `IUCN Ia–II` governance lifts `0–2 km` verified positive spillover to **`48.77%`** (`+9.93 pp` above multiple-use `2–5 km` edges).

## Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python verify_replication_package.py
```

## Author, Funding & Licensing
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation; University of Chinese Academy of Sciences.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
- **License**: Software code is MIT licensed; author-created figures, tables, and documentation are CC BY 4.0.
