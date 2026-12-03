# Design Rationale

*Every design decision in histo2gene, the alternatives considered, the literature behind the choice, and what the code does today. Keys in square brackets refer to `docs/background/references.bib`. Draft of 2026-12-03.*

**Bottom line.** *(Update 2026-12-03: every **Change** item below is now implemented and marked **Done**; see WORKFLOW.md 2.5.)* Most decisions are well supported as they stand. They copy the HEST-Benchmark protocol, which keeps results comparable with 26 published encoders. Six places need changes before experiments start, all flagged **Change** below:
- Inner-CV grouping and the α grid in the tuned probe.
- Controls for the context probe.
- Head initialisation and number of seeds for LoRA.
- Stain-specific colour augmentation.
- Statistics and secondary metrics.

Status: **Keep** = supported, no action · **Document** = keep, but state it in the methods · **Change** = modify before Phase 3/4.

## 1 Problem, data and benchmark

| Decision | Alternatives | Why chosen | Evidence | Status / action |
|---|---|---|---|---|
| Predict spot-level expression from H&E | Bulk expression from whole slides; single-cell expression | Spot level is where morphology and expression are measured together at scale; bulk loses spatial detail; single-cell needs Xenium training data and is much harder (frozen linear probe r 0.375 → 0.065) | [he2020stnet; schmauch2020he2rna; fu2025ghist; tsang2026singlecell] | Keep |
| HEST-Benchmark as the evaluation | STimage-1K4M, SpaRED, Wang et al. datasets, STP-Bench | Only widely adopted benchmark whose unit is frozen patch embedding → spot expression; patient-level folds; public 26-model leaderboard to reproduce against | [jaume2024hest; hest2026leaderboard; chen2024stimage1k4m; mejia2024spared; wang2025benchmarking; chung2026stpbench] | Keep. **Document** the limits: 2–4 patients in 7 of 9 tasks, mixed Visium and Xenium, no robustness axis |
| Nine published tasks | Ten tasks (adding HCC), as some later papers use | The published leaderboard reports nine | [jaume2024hest; huang2025stflow] | **Document**: check the current HEST release and state the task set |
| Targets: top-50 most variable genes, log1p, no library-size normalisation | All genes; spatially variable genes; CP10k-normalised targets | Benchmark definition; library size carries tissue structure in ST, so removing it can remove biology | [jaume2024hest; bhuva2024librarysize; ahlmanneltze2023transformations] | Keep. **Done** (2026-12-03): add a library-size baseline and a CP10k sensitivity analysis. **Document** that HEST picks the genes using all samples, test patients included |
| Patient-stratified folds | Spot-level or section-level random splits | Spot or tile splits leak within-patient correlation and inflate scores by up to 41%; patient-wise re-evaluation collapsed some published methods | [bussola2021tiles; kapoor2023leakage; chung2024triplex] | Keep. Every fitted step (scaler, PCA, α, z-scoring, early stopping) stays inside the training patients |

## 2 Encoders

| Decision | Alternatives | Why chosen | Evidence | Status / action |
|---|---|---|---|---|
| Pathology FMs instead of ImageNet CNNs | Train end-to-end CNN/ViT; ImageNet features | Domain self-supervised pretraining beats ImageNet across studies; on HEST, ImageNet ResNet-50 ranks last | [kang2023benchmarking; ciga2022selfsupervised; jaume2024hest] | Keep |
| Eight encoders: ResNet50-trunc, Phikon, Phikon-v2, UNI, UNI2-h, H-optimus-0/1, Virchow2 | Add CONCH, Prov-GigaPath, Midnight, H0-mini, GenBio-PathFM | Covers the bottom-to-top leaderboard range and gives matched pairs that separate model size from data size: Phikon→v2, UNI→UNI2-h, H-optimus-0→1 | [hest2026leaderboard; filiot2024phikonv2; chen2024uni; mahmoodlab2025uni2h; saillard2024hoptimus0; scalbert2026hoptimus1; zimmermann2024virchow2] | Keep. Add the matched-pair comparison as a sub-question of RQ1 |
| ResNet50 truncated after layer3 (1024-d) | Full ResNet50 (2048-d) | Identical to HEST's and CLAM's baseline, so it compares directly with the leaderboard row | [lu2021clam; jaume2024hest] | Keep (verified identical) |
| Token pooling: class token, except Virchow2 (class token joined with the mean of the patch tokens, 2560-d) | Class token for all models; mean of patch tokens | Follows each model card | [zimmermann2024virchow2] | **Document / check**: confirm HEST's encoder code pools the same way for Virchow2, UNI2-h and H-optimus, otherwise the reproduction will drift |
| Treat scaling as correlational | Claim "bigger is better" | HEST finds R = 0.81 with model size, but size is confounded with data and recipe; clinical benchmarks find weak scaling; small distilled models compete | [jaume2024hest; campanella2025clinical; neidlinger2025benchmarking; filiot2025h0mini; karasikov2025midnight] | **Document** |

## 3 Probes (RQ1, RQ2)

| Decision | Alternatives | Why chosen | Evidence | Status / action |
|---|---|---|---|---|
| Linear probe on frozen embeddings | MLP head, XGBoost, k-NN | Standard test of representation quality; MLP heads rarely change rankings; HEST also reports XGBoost with the same top models | [alain2016probes; kolesnikov2019revisiting; jaume2024hest] | Keep |
| StandardScaler → PCA(256) → Ridge, fixed α = 100/(256·50), `lsqr`, no intercept (`hest` method) | Ridge on raw embeddings; tuned α | Exact HEST reproduction; PCA removes the advantage that larger embeddings get under a fixed penalty | [jaume2024hest; hoerl1970ridge] | Keep as the "HEST-comparable" column. **Document** that α ≈ 0.008 is effectively unregularised |
| Tuned-α ridge (`ridgecv`) as a fairer probe | Fixed α only | Rankings are sensitive to probe settings; a tuned L2 penalty is standard in rigorous linear evaluation | [kornblith2019transfer; kolesnikov2019revisiting; he2022mae] | **Done** (2026-12-03): (a) the inner loop leaves out one *sample*; group by *patient* instead (PRAD, COAD and READ have several samples per patient); (b) the grid `logspace(-1, 5)` does not reach HEST's α ≈ 0.008, so extend it to about 1e-3–1e5 and log how often the chosen α hits a grid edge; (c) consider a separate α per gene; (d) report a Spearman correlation between the encoder rankings from the two probes |
| Tuning nested within the outer fold | Tune on the full data | Tuning α with the same CV that scores it gives biased, optimistic estimates | [varma2006bias; cawley2010overfitting] | Keep (already nested). Minor: PCA is fitted on all outer-training spots before the inner split; acceptable, but document it |

## 4 Spatial context (RQ3)

| Decision | Alternatives | Why chosen | Evidence | Status / action |
|---|---|---|---|---|
| Concatenate each spot's embedding with the mean of its k nearest spots, k ∈ {0, 6, 18} | Graph networks, transformers over spots, multi-scale crops (TRIPLEX), flow matching (STFlow) | Smallest controlled test of context, with encoder and probe held fixed; k = 6 is the first Visium hexagonal ring (100 µm) and k = 18 the second (about 0.45 mm across) | [chung2024triplex; zeng2022hist2st; mejia2023sepal; song2024asgnn; huang2025stflow; wang2025benchmarking; armingol2021cellcell] | Keep. PCA is already applied after concatenation, which avoids a dimension confound |
| Controls for smoothing and slide effects | None | Averaging over neighbours smooths predictions, which raises Pearson against smooth, noisy targets without adding information; larger windows drift toward slide-level identity | [ploton2020spatial; roberts2017cv; dip2026leakage] | **Done** (2026-12-03): add (1) smoothing the k = 0 predictions over the same neighbours, (2) shuffled same-slide neighbours, (3) a slide-mean-embedding baseline; report per-slide Pearson alongside pooled |
| Neighbours by k-NN on patch coordinates | Fixed physical radius | Simple; with k fixed, the pixel scale does not change who the neighbours are | — | **Document**: spots on tissue edges get farther neighbours; a radius-based ring is an optional robustness check |

## 5 Fine-tuning (RQ4)

| Decision | Alternatives | Why chosen | Evidence | Status / action |
|---|---|---|---|---|
| LoRA on attention projections (r = 8) | Full fine-tuning; adapters; partial (early-layer) tuning | Far fewer trainable parameters; beats linear probes in pathology, especially with few labels; for expression, +0.007 to +0.063 Pearson on HEST-derived data (preprint) | [hu2022lora; dutt2024peftmedical; lee2024benchmarkingpfm; ammeling2026mitotic; pan2025peka] | Keep. Optional ablation: early-layer or MLP-block LoRA, since stain shift is an input-level shift [lee2023surgical] |
| Randomly initialised linear head trained jointly | Fit the head first, then fine-tune (LP-FT) | — | Random heads distort pretrained features (+2% in-distribution, −7% out-of-distribution versus linear probe); LP-FT fixes most of this [kumar2022finetuning] | **Done** (2026-12-03): initialise the head from the fold's ridge solution, or warm it up with the encoder frozen |
| MSE on z-scored log1p, z-stats from training spots; best epoch on a held-out training sample | Pearson loss; select on the test patient | No test information used | [varma2006bias] | Keep (already correct). The spot-level fallback when only one training sample exists is optimistic and is already flagged in the output; report it |
| Report the fine-tuned head and a ridge probe on fine-tuned embeddings | Head only | Separates "better representation" from "better head" | — | Keep. **Document** that the probe on fine-tuned embeddings is optimistic, because the training embeddings were fitted to the same labels; treat the head as primary |
| One seed | Several seeds | — | Seed and split variance can flip conclusions [bouthillier2021variance] | **Done** (2026-12-03): run at least 3 seeds |
| Augmentations: flips, 90° rotations, RGB colour jitter | HED/HSV stain augmentation; stain normalisation | Flips and rotations are exact symmetries of histology; colour augmentation is the most important stain-robustness intervention; normalisation is not needed and does not remove FM site signatures | [veeling2018rotation; tellez2019quantifying; tellez2018mitosis; komen2024batch] | **Done** (2026-12-03): replace RGB jitter with light HED or HSV jitter. Optionally give the frozen probe test-time augmentation (average over the 8 flip/rotation variants) so both arms get the same invariances |
| Check for site encoding after fine-tuning | None | FMs encode the hospital strongly; fine-tuning could make it worse | [dejong2025unrobust; komen2026pathorob; stacke2021domainshift] | Optional: probe slide or patient identity from the embeddings before and after fine-tuning |

## 6 Metrics and statistics

| Decision | Alternatives | Why chosen | Evidence | Status / action |
|---|---|---|---|---|
| Per-gene Pearson r, mean over 50 genes, then over folds | Spearman; MSE; per-spot r; structural similarity (SSIM) | Benchmark standard, so results compare with the literature | [jaume2024hest; wang2025benchmarking] | Keep as primary. **Done** (2026-12-03): also report Spearman and z-space MSE; state the order of averaging; report per-slide alongside pooled r; report prediction variance to catch over-smoothing [zhu2025stem] |
| Comparing methods | Naive paired t-test over folds | Naive fold t-tests inflate false positives | [dietterich1998tests; nadeau2003inference; bouckaert2004replicability; demsar2006statistical; benjamini1995fdr; efron1993bootstrap; zou2007correlations] | **Done** (2026-12-03): within a task, a patient-cluster bootstrap CI on the paired per-gene difference; across the 9 tasks, a Wilcoxon signed-rank test (two methods) or Friedman test with critical-difference diagrams; Benjamini–Hochberg FDR for per-gene tests; Nadeau–Bengio correction for any fold-level t-test |

## Open checks before Phase 3

1. HEST task count in the current release: nine or ten.
2. Token pooling in HEST's encoder code for Virchow2, UNI2-h and H-optimus.
3. Whether MINT's HEST training samples overlap HEST-Bench test patients, before comparing with its 0.440.
4. GPU access for embedding extraction and LoRA: the local `.venv` has CPU-only PyTorch.
