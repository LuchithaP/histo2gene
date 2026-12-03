# Background and Related Work

*histo2gene: predicting spatial gene expression from H&E histology with pathology foundation models.*
*Synthesised from the three literature notes in `docs/literature/` (A: problem and methods, B: foundation models and benchmarks, C: adaptation, context and evaluation). Citation keys in square brackets refer to `docs/background/references.bib`. Draft of 2026-12-03.*

**In one paragraph.** Spatial transcriptomics (ST) measures where genes are expressed in tissue, but it is expensive and rare, while H&E slides exist for almost every tumour. A decade of work shows that morphology carries real but partial information about expression. Recent evidence points to the **image encoder**, not the prediction architecture, as the main driver of accuracy, and pathology foundation models (FMs) are now the strongest encoders. Two questions remain open, and both matter for how FMs should be used for this task. First, does tissue context beyond a single spot help? Published results disagree. Second, does adapting the encoder with parameter-efficient fine-tuning beat a frozen encoder with a linear probe? The evidence is almost entirely preprints. This project answers both under one controlled protocol, the official HEST-Benchmark, after first reproducing its published baselines.

---

## 1 Spatial transcriptomics and why it is worth predicting

**What ST measures.** Array-based ST captures RNA on spatially barcoded spots. The original platform used 100 µm spots on a 200 µm grid [stahl2016st]. 10x Visium uses 55 µm spots on a 100 µm hexagonal grid, so each spot still mixes several cells [osta_visium]. Imaging-based platforms such as Xenium reach single-cell resolution for a targeted gene panel [janesick2023xenium]. Moses and Pachter review the field's development [moses2022museum].

**Why it is limited.** Reagent and consumable cost alone is roughly USD 1.4k (fresh-frozen Visium) to USD 3k (Visium HD) per sample, before overheads of a further 20–25% [smith2024clinicalst]. Specialised instruments, small capture areas and long turnaround keep cohorts at tens of slides. Translation to the clinic is still an open problem [pentimalli2025clinicalst].

**Why predict it from H&E.** H&E is routine, cheap and archived for nearly every resected tumour. Predicting expression from it ("virtual ST") would add molecular read-outs to cohorts that will never be sequenced:
- Bulk expression predicted from whole-slide images has improved MSI detection [schmauch2020he2rna], stratified recurrence risk [pizurica2024sequoia] and predicted therapy response [hoang2024deeppt].
- Spot-level predictions trained on ST transferred to TCGA without retraining [he2020stnet].
- Super-resolution and imputation reduce how much tissue has to be sequenced [monjo2022deepspace; zhang2024istar].

The largest independent assessment also sets the bar: survival models built on predicted expression came close to bulk RNA-seq in some settings, but were judged **not ready for clinical use** [wang2025benchmarking].

## 2 What morphology can and cannot tell us about expression

**The basis.** H&E shows tissue composition (tumour, lymphocytes, stroma, vessels, necrosis) and architecture. Pan-cancer studies found widespread links between histology and bulk expression that reflect composition [fu2020pcchip]. Joint image–expression analysis found gene sets tied to tissue morphology [ash2021imagecca]. Even mutations leave morphological traces [coudray2018nsclc].

**Which genes are predictable.** The evidence is consistent across studies:
- Highly variable, highly expressed and spatially variable genes that track cell type or composition are predicted best. Sparse, low-expressed and cell-state genes are predicted worst [wang2025benchmarking].
- Tissue matters as much as the model. On HEST-Benchmark the best encoder reaches Pearson r ≈ 0.64 on melanoma (SKCM) but ≈ 0.23 on rectal cancer (READ) [jaume2024hest].

**Fundamental limits.**
- *Many-to-one mapping:* similar-looking tissue can differ in expression [zhu2025stem].
- *Resolution mismatch:* a spot is a composition-weighted average of many cells.
- *Noisy, sparse targets:* gene capture dropout corrupts ST measurements [mejia2024spared].
- *Library size:* total counts per spot track tissue structure [bhuva2024librarysize], so part of any "predicted gene" may be cell density.

These limits shape the analysis here: per-gene results are interpreted biologically, not only averaged (§6, G4).

## 3 Methods for predicting expression from histology

The field has moved from single-spot CNNs towards ever more context and ever larger encoders. Reported numbers come from different splits, gene sets and metrics, so they are **not directly comparable** across papers.

| Era | Representative methods | Context used | Encoder |
|---|---|---|---|
| Bulk precursors (2018–2020) | HE2RNA [schmauch2020he2rna] | Tiles → slide | ImageNet CNN |
| First spot-level model (2020) | ST-Net [he2020stnet] | Single spot | ImageNet DenseNet-121, fine-tuned |
| Adding context (2021–2024) | HisToGene [pang2021histogene], Hist2ST [zeng2022hist2st], THItoGene [jia2024thitogene], SEPAL [mejia2023sepal], asGNN [song2024asgnn] | Neighbours or whole slide (ViT, GNN) | Small CNN/ViT trained from scratch or ImageNet |
| Retrieval and contrastive (2023–2024) | EGN/EGGN [yang2023egn; yang2024eggn], BLEEP [xie2023bleep], mclSTExp [min2024mclstexp] | Exemplars / joint embedding | ImageNet CNN, ViT |
| Multi-scale and graph (2024–2025) | TRIPLEX [chung2024triplex], iStar [zhang2024istar], MERGE [ganguly2025merge] | Spot + neighbourhood + slide | Pathology-pretrained ResNet-18 or SimCLR |
| Generative (2025) | Stem [zhu2025stem], STFlow [huang2025stflow] | Spot (Stem); whole slide via local k-NN attention (STFlow) | **Frozen FMs** (UNI, CONCH, Gigapath) |
| FM era (2024–2026) | SEQUOIA [pizurica2024sequoia], Loki [chen2025loki], GHIST [fu2025ghist], STPath [huang2025stpath], PEKA [pan2025peka], MINT [lee2026mint] | Spot to slide; some single-cell | FMs, frozen or adapted |

Three lessons from this history motivate the project:
1. **Encoder effects have been confounded with architecture effects.** Most context-heavy models were introduced with weak encoders and compared against re-run baselines. STP-Bench put one FM encoder under 21 methods and found that this "substantially re-orders model rankings" [chung2026stpbench] (preprint).
2. **Split design changes conclusions.** Re-run with patient-wise instead of section-wise cross-validation, Hist2ST fell to mean Pearson ≈ 0.004 on one dataset [chung2024triplex].
3. **Pearson rewards over-smoothed predictions.** Regression models can output near-flat, low-variance maps and still score well [zhu2025stem].

## 4 Pathology foundation models

**Self-supervised pretraining on histology beats ImageNet.** Across contrastive, self-distillation and masked-image-modelling families, domain-specific pretraining beats ImageNet transfer [kang2023benchmarking; ciga2022selfsupervised; filiot2023phikon]. On HEST-Benchmark the truncated ImageNet ResNet-50 baseline is last of 26 entries [jaume2024hest; hest2026leaderboard].

**One recipe now dominates.** DINOv2 [oquab2024dinov2] (self-distillation [caron2021dino] plus iBOT masked tokens [zhou2022ibot]) on large ViTs underlies UNI [chen2024uni], UNI2-h [mahmoodlab2025uni2h], Phikon-v2 [filiot2024phikonv2], Virchow2 [zimmermann2024virchow2] and H-optimus-0 [saillard2024hoptimus0]. Differences between models therefore come mostly from **data** (amount, diversity, stains, magnifications) and **model size**.

**Whether scale helps is contested.**
- On HEST, accuracy scales log-linearly with parameter count (R = 0.81). The link with pretraining data size is weaker and not significant (R = 0.48) [jaume2024hest].
- Slide-level clinical benchmarks find weak or no scaling, and conclude that data diversity beats volume [campanella2025clinical; neidlinger2025benchmarking].
- Small models can compete. H0-mini (86M parameters), distilled from H-optimus-0, beats UNI (300M) on HEST [filiot2025h0mini]. Midnight-12k (12k slides) matches models trained on 100× more data [karasikov2025midnight].

**All FMs encode the hospital.** Embeddings are organised more by medical centre than by biology [dejong2025unrobust]. Hospital signatures survive stain normalisation [komen2024batch]. Across 20 FMs, robustness varies widely: Virchow2 and H-optimus-0 are among the most robust, Phikon and Phikon-v2 among the least [komen2026pathorob]. This predates FMs: deep models detect TCGA submitting sites despite colour normalisation [howard2021site].

## 5 Benchmarks, and why HEST-Benchmark

**HEST-1k** [jaume2024hest] pairs 1,229 ST profiles with H&E whole-slide images across 26 organs. Its benchmark has nine cancer tasks:

| Element | HEST-Benchmark protocol |
|---|---|
| Input | 112 × 112 µm patches (224 px at 0.5 µm/px), centred on each spot |
| Targets | 50 most variable genes, after dropping genes detected in < 10% of spots; log1p |
| Splits | Patient-stratified folds (leave-one-patient-out; ccRCC 12 folds) |
| Probe | StandardScaler → PCA(256) → Ridge with fixed α = 100/(256·50) ≈ 0.008, no intercept |
| Metric | Pearson r per gene, averaged over genes, reported per task and across tasks |

It is the right choice here for four reasons:
1. It measures exactly this project's unit of analysis: frozen patch embedding → spot expression.
2. Its probe is simple, deterministic and equalises embedding sizes through PCA.
3. Its patient-level splits prevent within-patient leakage.
4. Code, splits and a public 26-model leaderboard (dated 03.04.26) make reproduction checkable [hest2026leaderboard].

**Its limits, to be discussed rather than ignored:**
- Seven of nine tasks have only 2–4 patients, so fold variance is large.
- Visium and Xenium targets are mixed.
- The genes are chosen using all samples, including test patients.
- There is a single linear probe and no robustness axis.

**Alternatives.** These answer different questions, so they serve as context or later external tests:
- STimage-1K4M [chen2024stimage1k4m]: a large paired image–expression corpus.
- SpaRED/SpaCKLE [mejia2024spared; ruiz2025spared]: Visium-only, with completion of dropped-out gene counts.
- Wang et al. [wang2025benchmarking]: end-to-end methods rather than encoders.
- HESCAPE [gindra2025hescape]: cross-modal pretraining.
- STP-Bench [chung2026stpbench]: more slides per task (preprint).

## 6 Open questions this project addresses

**G1. Can the published encoder ranking be reproduced? (RQ1)** HEST has become the standard axis on which FM developers report expression prediction [mahmoodlab2025uni2h; filiot2025h0mini; lee2026mint]. An independent reproduction with the official folds and probe is the foundation for everything else. The leaderboard's top encoders lie within 0.02 Pearson of each other, so any claim about rank needs paired statistics.

**G2. Is the fixed-α probe a fair test of representations? (RQ2)** With PCA(256) and thousands of spots, α ≈ 0.008 is close to no regularisation. Two lines of evidence make this matter:
- Linear-probe rankings are sensitive to probe settings and need not agree with fine-tuning rankings [kolesnikov2019revisiting; kornblith2019transfer; he2022mae].
- Tuning α is standard practice, but it must be **nested** inside the outer patient folds, or the estimate is biased [varma2006bias; cawley2010overfitting].

**G3. Does tissue context beyond the 112 µm patch help? (RQ3)** The evidence conflicts:
- *For context:* neighbourhood and global context help in TRIPLEX ablations, Hist2ST, SEPAL and asGNN [chung2024triplex; zeng2022hist2st; mejia2023sepal; song2024asgnn]. STFlow reports large gains from local k-NN attention over frozen FMs [huang2025stflow]. Cell–cell interactions and the microenvironment extend over hundreds of µm [armingol2021cellcell].
- *Against context:* the largest independent benchmark found strong single-spot models beat neighbour-based ones [wang2025benchmarking].

Nobody has isolated context with the encoder and probe held fixed. Concatenating the mean embedding of the k nearest spots onto the same frozen probe is that minimal test. It needs controls, because averaging over neighbours smooths predictions, and smoothing alone raises Pearson against spatially smooth, noisy targets [ploton2020spatial; roberts2017cv; dip2026leakage].

**G4. Does LoRA beat a frozen encoder, and where does the gain sit? (RQ4)** The evidence so far:
- Fine-tuning can distort pretrained features, and fitting the head first (LP-FT) mitigates this [kumar2022finetuning].
- LoRA [hu2022lora] and other parameter-efficient methods beat linear probes in pathology, especially with few labels [dutt2024peftmedical; lee2024benchmarkingpfm; ammeling2026mitotic].
- For expression specifically, LoRA gained +0.007 to +0.063 Pearson over a frozen PCA–ridge baseline on HEST-derived data [pan2025peka] (preprint). MINT reached r = 0.440 on HEST-Bench, but trained on HEST samples [lee2026mint] (preprint).
- Contrastive image–expression pretraining **worsened** direct expression prediction [gindra2025hescape].

No published study runs plain LoRA with a linear head on HEST-Benchmark's own patient folds. Comparing the fine-tuned head with a ridge probe on the fine-tuned embeddings separates two possible sources of gain: a better representation, or a better head.

**Cross-cutting: evaluation hygiene.** These choices can change headline numbers by large factors:
- Tile-level leakage inflates scores by up to 41% [bussola2021tiles].
- Pooling correlations across slides lets a slide-mean baseline recover most of the reported score [dip2026leakage].
- Site signatures inflate cross-site estimates [howard2021site].
- Naive fold-wise t-tests have inflated type-I error [dietterich1998tests].

The study design (Phase 2) therefore uses:
- Patient-level nesting for every fitted step (scaler, PCA, α, early stopping).
- Per-slide alongside pooled Pearson.
- Paired tests: a patient-cluster bootstrap within a task [efron1993bootstrap], Wilcoxon or Friedman tests across tasks [demsar2006statistical], the Nadeau–Bengio correction for any fold-level t-test [nadeau2003inference], and Benjamini–Hochberg FDR across genes [benjamini1995fdr].

---

### Research gap (statement for the thesis)

> Pathology foundation models are now the strongest encoders for predicting spatial gene expression from H&E, and HEST-Benchmark has made frozen-encoder comparisons routine. Yet two decisions every practitioner must make, whether to add tissue context and whether to fine-tune the encoder, have not been tested under a single controlled, patient-stratified protocol. Published evidence on context is contradictory, and evidence on parameter-efficient fine-tuning rests mainly on preprints with heterogeneous splits. This project reproduces the HEST-Benchmark baselines, then isolates the effect of (i) probe regularisation, (ii) spatial context and (iii) LoRA adaptation with everything else held fixed, using paired statistics and controls for smoothing and leakage.

*Full references: `docs/background/references.bib`. Detailed evidence, tables and per-paper numbers: the three notes in `docs/literature/`.*
