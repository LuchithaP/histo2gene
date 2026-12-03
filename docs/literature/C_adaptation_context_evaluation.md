# Theme C: Adaptation, spatial context and evaluation methodology

Literature note for **histo2gene: predicting spatial gene expression from H&E histology with pathology foundation models** (evaluated on HEST-Benchmark).

Scope: (1) linear probing vs full fine-tuning vs parameter-efficient fine-tuning (PEFT); (2) ridge/PCA probes and regularisation; (3) spatial context; (4) evaluation pitfalls and statistics; (5) augmentation and stain variability; (6) what this means for the project's design.

Every reference in Section 7 was checked online in December 2026 (arXiv API, Crossref, Europe PMC, publisher or proceedings pages). Statements about a paper's findings come from its abstract or full text as retrieved. Statements marked *(our analysis)* are reasoning about this project and are not claims from the cited papers. Bracketed numbers [n] refer to Section 7.

---

## Summary

- **The HEST protocol's ridge is close to unregularised.** HEST-Benchmark uses PCA(256) → ridge with λ = 100/(M·C), where M is the embedding dimension and C = 50 targets [14]. With M = 256 that gives λ ≈ 0.008. *(Our analysis)* After standardisation, and with sklearn's unnormalised penalty, that λ is negligible next to thousands of training spots, so the "fixed-alpha ridge" is close to OLS on 256 PCs. Tuning alpha is therefore a real methodological change, but it must be nested inside the patient-level outer folds [20, 21].
- **Linear-probe rankings are protocol-sensitive.** Rankings of representations change with probe optimisation and regularisation choices [10, 11]. Linear-probe accuracy can be "largely uncorrelated" with fine-tuning accuracy [9]. Small-data settings favour frozen features with a regularised linear head [10]. Report both probes, and state ranking stability explicitly.
- **Fine-tuning can distort pretrained features.** Full fine-tuning gave about 2% higher accuracy in-distribution (ID) but about 7% lower out-of-distribution (OOD) than linear probing. LP-FT (fit the head first, then fine-tune) fixes much of this [1]. In pathology, PEFT/LoRA is consistently competitive or better than linear probing, especially with little data [5, 6, 7]. For expression prediction specifically, LoRA on UNI and H-optimus-0 improved PCC over a frozen PCA-ridge baseline by about +0.01 to +0.06 on HEST Visium subsets [15].
- **Spatial context has mixed evidence.** Neighbourhood and global context help in several architectures (TRIPLEX ablations, Hist2ST, SEPAL, asGNN) [24, 27, 28, 29]. However, the largest independent benchmark found that strong single-spot models (DeepPT) beat methods that add neighbouring-spot information [32]. The gain is task- and tissue-dependent, and needs controls for smoothing and slide-level effects.
- **Evaluation design can move the headline number by an order of magnitude.** Holdout unit, pooling correlations across slides and gene reliability all matter. A slide-mean-only baseline recovered 59–99% of reported scores in one 360-slide study [38]. Tile- or spot-level splits inflate scores by up to 41% [39], and site signatures inflate them further [41]. Patient-level folds are necessary but not sufficient.
- **Statistics need care.** Naive paired t-tests over resampled or CV folds have inflated type-I error [45]. Use corrected resampled t-tests [46, 47], or Wilcoxon/Friedman across tasks [48]. Use a bootstrap over patients/slides [50], and control FDR when testing many genes [49]. Variance from seeds and data splits is large enough to flip conclusions [51].
- **Stain augmentation is the evidence-backed default; normalisation is optional.** HED/HSV colour augmentation was "crucial", and stain normalisation was "not a necessary condition" for top performance [53]. Pathology foundation models still encode strong medical-centre signatures that survive stain normalisation [41, 61, 62]. Flips and 90° rotations are label-preserving symmetries of histology [60].
- **Log1p without library-size normalisation is defensible but confounded.** In ST, library size tracks tissue structure, so normalising it away can remove biology [42]. Without normalisation, however, part of what an image model "predicts" may be total UMI depth or cell density, not gene-specific signal.

---

## 1 Probing vs fine-tuning vs PEFT

### 1.1 General theory and evidence

- **Feature distortion and LP-FT.** Kumar et al. [1] show that fine-tuning with a randomly initialised head lets "the lower layers ... change simultaneously and distort the pretrained features". Across 10 distribution-shift datasets, fine-tuning averaged 2% higher ID but 7% lower OOD accuracy than linear probing. LP-FT (linear probe first, then full fine-tune) beat both, by about 1% ID and 10% OOD over fine-tuning. They prove the mechanism in overparameterised two-layer linear networks. *Relevance:* a randomly initialised linear head trained jointly with LoRA is the setting where distortion is predicted. Initialising the head from the ridge solution (LP-FT style) is a cheap mitigation.
- **Surgical (partial) fine-tuning.** Lee et al. [8] find that tuning a chosen subset of layers matches or beats full fine-tuning under distribution shift. For input-level shifts (image corruptions), "fine-tuning only the first few layers works best". Their theory attributes this to forgetting when many parameters are tuned on a small target set. Stain and scanner differences are input-level shifts, which argues against assuming that late attention layers are where adaptation should happen.
- **LoRA.** Hu et al. [2] freeze the pretrained weights and inject trainable low-rank matrices into Transformer layers. Model quality is on par with or better than full fine-tuning on the tested models, with about 10,000× fewer trainable parameters (GPT-3 175B), about 3× lower GPU memory, and no extra inference latency.
- **PEFT surveys.** Han et al. [3] survey PEFT for large models across additive, selective, reparameterised (LoRA family) and hybrid methods. Xin et al. [4] survey and benchmark PEFT specifically for pretrained vision models (ViTs).
- **Linear probes vs fine-tuning as evaluation.** In MAE [9], linear-probing and fine-tuning results were "largely uncorrelated". Fine-tuning a single Transformer block raised ViT-L accuracy from 73.5% to 81.0%. The authors note that regularisation is "in general harmful for linear probing" (no colour jitter, mixup or weight decay in their linear-probe recipe). Kornblith et al. [10] found fine-tuning beat L2-regularised logistic regression on fixed features in 179/192 dataset–model pairs. In the low-data regime (47–800 examples), however, "logistic regression is a strong baseline, achieving accuracy comparable to or better than fine-tuning".

### 1.2 Evidence in computational pathology and medical imaging

- **PEFT in medical imaging.** Dutt et al. [5] evaluated 17 PEFT algorithms on six medical datasets in more than 700 experiments. PEFT was effective, especially when labelled data are scarce, with gains of up to 22%.
- **Pathology foundation-model adaptation benchmark.** Lee et al. [6] benchmarked four pathology FMs on 14 datasets. They found PEFT "both efficient and effective" for within-task adaptation. Under few-shot conditions, methods that modify the model only at test time were preferable.
- **LoRA vs linear probing on a pathology task.** Ammeling et al. [7] (mitotic figures) report that LoRA-adapted FMs outperform linear probing and reach close to full-data performance with only 10% of the training data. On unseen tumour domains, LoRA on recent FMs nearly closes the gap to in-domain performance. End-to-end CNN/ViT baselines remained competitive.
- **Frozen features at scale.** Neidlinger et al. [13] benchmarked 19 pathology FMs as frozen feature extractors (13 cohorts, 6,818 patients). Rankings depended on the data regime: CONCH was best overall, but its advantage was smaller in low-data and low-prevalence tasks. Ensembling complementary FMs helped, and data diversity mattered more than data volume.

### 1.3 Fine-tuning FMs for spatial expression prediction

- **HEST-1k** [14]. The benchmark itself uses frozen encoders with PCA+ridge (and XGBoost). The paper separately fine-tunes the last three layers of CONCH with contrastive alignment to Xenium expression (with flips and colour jitter), but evaluates it on downstream slide-level biomarker tasks, not on HEST-Benchmark.
- **PEKA** [15]. Teaches pathology FMs to predict expression via block-affine adaptation and knowledge distillation from a single-cell FM. It is evaluated on four HEST Visium subsets (206,123 tiles). Its baselines include a frozen backbone with a PCA-ridge head, LoRA and AdaLoRA. LoRA improved PCC over the frozen baseline for UNI (+0.038 to +0.051) and for H-optimus-0 (+0.007 to +0.063). AdaLoRA was occasionally below the frozen baseline. PEKA reports at least 5% over baseline FMs. *Caveat:* split protocol and venue were not verified (preprint).
- **MINT** [16]. Fine-tunes pathology ViTs with a dedicated ST token, plus DINO self-distillation and feature anchoring to the frozen encoder to limit catastrophic forgetting. Trained on 577 HEST samples, it reports mean Pearson r = 0.440 on HEST-Bench. *Caveat (our analysis):* training on HEST-1k samples raises the question of patient overlap with HEST-Bench test patients. Check before comparing numbers.
- **SEAL** [17]. A parameter-efficient vision–omics fine-tuning framework for existing pathology FMs, trained on more than 700k spot–tissue pairs from 14 organs. It reports consistent gains over vision-only baselines on 15 patch-level and 38 slide-level tasks.
- **HESCAPE** [18]. A large cross-modal benchmark, with a cautionary result: contrastive image–expression pretraining improved mutation classification but *worsened* direct gene-expression prediction relative to baseline encoders. Batch effects interfered with cross-modal alignment.

**Take-away.** The direction of evidence favours PEFT over frozen probes for expression prediction, but the gains are modest (a few hundredths of PCC). They come from preprints with heterogeneous splits, and can turn negative for some encoder/organ pairs [15]. No verified study was found that applies plain LoRA + linear head with MSE on HEST-Benchmark's own patient-level folds. This project's experiment would therefore fill a real gap.

---

## 2 Linear probes and regularisation

- **Why linear probes.** Alain and Bengio [12] introduced linear classifier probes for measuring how linearly decodable information is at each layer. Linear evaluation on frozen features has since been the default representation-quality protocol. Kolesnikov et al. [11] found MLP heads gave "only marginal improvement" over linear heads, with relative orderings "mostly unchanged", and concluded that "the linear model is adequate for evaluation purposes".
- **Sensitivity of probes and rankings.**
  - Kolesnikov et al. [11] report that SGD-trained linear evaluation "is sensitive to the learning rate schedule and may take many epochs to converge". Optimisation hyperparameters "play an important role and need to be reported". The ranking of architectures was not consistent across pretext methods (and vice versa).
  - Kornblith et al. [10] showed that the correlation between ImageNet accuracy and fixed-feature transfer accuracy (r = 0.99 under controlled training) collapsed to non-significance with public checkpoints, because of differences in regularisation during pretraining. They used L2-regularised logistic regression with the penalty chosen on a validation split.
  - MAE [9] shows linear-probe and fine-tune rankings can diverge (MoCo v3 > MAE under linear probing, MAE > MoCo v3 under any partial fine-tuning).
- **Ridge and PCA.** Ridge regression [19] shrinks coefficients to stabilise estimation under collinearity, which FM embeddings exhibit strongly. HEST [14] applies PCA to 256 components before ridge because "directly applying Ridge regression may unfairly penalize models with larger embedding dimensions". It sets λ = 100/(M·C) and solves with sklearn's regularised least squares. HEST also reports XGBoost, with the same top models.
  - *(Our analysis)* The fixed λ is not tuned and is tiny once M = 256. A tuned alpha can therefore only help or match in-sample, and its out-of-sample effect is an empirical question that is worth reporting.
  - *(Our analysis)* PCA fitted on training-fold embeddings only is required to avoid using test-patient feature statistics.
- **Hyperparameter tuning must be nested.** Varma and Simon [20] showed that the CV error of a classifier tuned by the same CV is "a substantially biased estimate". On null data, tuned SVMs showed less than 30% CV error on 38% of datasets while performing at chance on independent data. Nested CV removes most of this bias. Cawley and Talbot [21] show that overfitting the model-selection criterion can be as large as the differences between learning algorithms, and that common evaluation practices carry this selection bias.

---

## 3 Spatial context

### 3.1 Geometry

Visium spots are 55 µm in diameter, spaced 100 µm centre-to-centre on a hexagonal grid, with about 5,000 spots on a 6.5 × 6.5 mm array. A spot covers about 0–10 cells (human brain) to about 50 cells (mouse brain) [34]. HEST uses 112 × 112 µm patches (224 px at 20×, about 0.5 µm/px) centred on spots [14]. ST-Net originally reported predictability "at a resolution of 100 µm" [22].

*(Our analysis)* The image patch is about 2× the spot diameter, so it already includes about 28 µm of context beyond the spot edge on each side. Adjacent patches overlap by about 12 µm because 112 > 100. The first hexagonal ring (k = 6) lies at 100 µm. The second ring (12 more spots, k = 18 cumulative) lies at about 173 µm and 200 µm. A k = 18 mean therefore summarises a disc of roughly 0.45 mm diameter.

### 3.2 Evidence that context helps

- **Hist2ST** [24]. A Convmixer for the spot patch, a Transformer for whole-image relations and a GNN for neighbouring patches, with a ZINB output and self-distillation. It outperformed earlier methods on cancer and normal datasets.
- **HisToGene** [23]. Applies a Vision Transformer over all spots of a slide, so attention spans the whole section (preprint).
- **EGN** [25]. Uses exemplars (nearest reference patches in embedding space), not spatial neighbours: retrieval-based "context".
- **BLEEP** [26]. Contrastive image–expression embedding that imputes a query patch's expression from reference profiles. Like EGN, its context is retrieved, not spatial.
- **SEPAL** [27]. GNN over local graphs of neighbouring patches. It predicts deviations from mean expression, restricts targets to genes with spatial patterns (Moran's I), and outperformed state-of-the-art methods and "other mechanisms of including spatial context" on two breast cancer datasets. The authors argue expression depends predominantly on *local* context.
- **asGNN** [28]. Learns the spot graph adaptively during training, and improved over the state of the art on two breast cancer cohorts.
- **TRIPLEX** [29]. Fuses target-spot, neighbour-region (1120 × 1120 px, 5 × 5 sub-patches) and global-slide features. In leave-one-patient-out ablations, removing the neighbour module cut mean PCC on SCC from 0.374 to 0.330, and removing the global module cut BC2 from 0.206 to 0.159. Removing the *target* module slightly *improved* BC1 (0.315 vs 0.314), and the contribution of each view varied by dataset.
- **iStar** [30]. Uses hierarchical (multi-scale) image features to reach near-single-cell super-resolution.
- **HE2RNA** [31]. Predicts bulk RNA-seq from whole-slide images, an earlier slide-level / multiple-instance precedent.
- **Biological rationale.** Expression depends on cell–cell communication and on the tissue microenvironment, which is inferred from expression of ligand–receptor and other interaction programmes [33]. Immune infiltration, stromal reaction and hypoxia gradients extend over hundreds of µm, beyond a single 55 µm spot. This makes a 1–2 ring summary biologically plausible.

### 3.3 Evidence against, and cautions

- **Benchmark finding.** The largest independent benchmark (11 methods, 5 datasets plus TCGA) concluded that "methods effectively capturing both local and global features within single-spot patches, as exemplified by DeepPT, outperform methods attempting to incorporate additional spatial information from neighbouring spots" [32]. On low-heterogeneity normal tissue, neighbourhood information was "less valuable due to the uniformity of surrounding tissues".
- **Spatial autocorrelation.** Expression and image features are both spatially smooth.
  - In ecology, ignoring spatial autocorrelation in validation produced "overoptimistic" estimates. A random forest appeared to explain more than half of biomass variance, but showed "quasi-null predictive power" under spatial validation [36].
  - Roberts et al. [35] recommend blocked CV whenever dependence structures exist. They warn that blocking can also force extrapolation and overestimate error.
  - Wadoux et al. [37] argue that spatial CV has no design-based justification and can be biased the other way.
  - *Relevance (our analysis):* patient-level folds already block at the strongest dependence unit, so within-slide autocorrelation does not leak labels across train/test. Autocorrelation can still inflate *apparent context gains*, because neighbour-averaging smooths predictions. Against noisy, spatially smooth targets, smoothing alone raises Pearson r even if no new morphological information is used.
- **Slide-level effects.** Dip and Zhang [38] show that pooling correlations across slides inflates scores, with a slide-mean baseline recovering 59–99% of the reported score. A larger context window (k = 18) increasingly encodes slide identity and slide-level composition, which can masquerade as spatial gain when correlations are pooled.

---

## 4 Evaluation pitfalls and statistics

### 4.1 Leakage and split design

- **Tile-level leakage.** Bussola et al. [39] found predictive scores "inflated up to 41%" when tiles from the same subject appear in both training and validation, even within a repeated-CV design.
- **Leakage in ML-based science.** Kapoor and Narayanan [40] document leakage in 17 fields (294 papers). They give an eight-type taxonomy and propose model info sheets. Preprocessing on the full dataset, feature selection on test data and non-independence between train and test all apply here.
- **Site signatures.** Howard et al. [41] show that TCGA submitting sites are detectable from histology "despite commonly used color normalization and augmentation". These signatures yield "overoptimistic estimates of model performance" unless train and test sites are separated.
- **Holdout unit.** Dip and Zhang [38] (NeurIPS 2026 workshop) report that moving from random-spot splits to held-out studies lowers scores by 1.3–6.7×. They note that patient splits add little when most slides come from one donor, and a large share of the study-level drop survives a control for training-set size.
- *(Our analysis)* HEST selects the 50 genes by normalised variance "across all samples" [14]. Gene selection therefore sees test-patient expression. The effect is likely small and is part of the fixed benchmark definition, but it should be stated. For any non-benchmark gene set, select genes on training folds only. The same applies to PCA, z-scoring statistics and any alpha or early-stopping selection.

### 4.2 Gene selection, sparsity and normalisation

- **Gene sets.** Wang et al. [32] found that most methods have higher PCC and SSIM on highly variable genes (HVGs) and spatially variable genes (SVGs) than on all genes. They argue "correlation is meaningful only among signals and not at all for noise". Gene-set choice therefore changes both levels and comparisons.
- **Sparsity.** SpaRED [44] highlights that gene capture yields "high corruption" in ST data, and that inconsistent preprocessing and hyperparameters hinder fair comparisons. Imputing missing values boosted prediction metrics. *(Our analysis)* This also shows how target preprocessing changes the reported scores.
- **Normalisation.**
  - Bhuva et al. [42] show that library size is associated with tissue structure. Normalising it away with scRNA-seq methods hurts spatial-domain identification, and "spatial data should not be specifically corrected for library size prior to analysis".
  - Ahlmann-Eltze and Huber [43] find that the simple shifted logarithm with a pseudo-count, followed by PCA, performs as well as or better than more sophisticated transforms. Their framing includes adjusting counts for sampling efficiency.
  - Wang et al. [32] note that method-specific normalisation can reduce the correlation between the training targets and the original expression.
  - *(Our analysis)* log1p of raw counts keeps biologically meaningful depth variation, but makes each gene's target partly a proxy for total UMIs, which are themselves image-predictable through cell density. A depth-only baseline is needed to interpret per-gene r.

### 4.3 Metrics and aggregation

- Wang et al. [32] use PCC, SSIM, NRMSE and others (28 metrics).
- Dip and Zhang [38] show pooling across slides is a major inflation source, and that gene measurement reliability bounds attainable correlation.
- *(Our analysis)*
  - Pearson is scale- and shift-invariant per gene, so it ignores calibration. MSE in z-space captures calibration. Spearman is robust to the zero-inflated, heavy-tailed distribution of log1p counts.
  - Per-gene r, the standard choice, measures spatial-pattern recovery. Per-spot r across genes is dominated by mean-expression differences between genes and is not comparable.
  - The order of averaging (genes then folds, or folds then genes), and whether r is computed per slide or on pooled test spots, should be fixed and reported.
  - NaN r for constant predictions or targets must be handled explicitly.

### 4.4 Statistical comparison of models

- **Fold-based t-tests.** Dietterich [45] showed that paired t-tests on repeated random train/test splits "should never be used" (high type-I error), and that the 10-fold CV paired t-test has somewhat elevated type-I error.
- **Corrected tests.** Nadeau and Bengio [46] derived the corrected resampled t-test, which inflates the variance by (1/J + n₂/n₁) to account for overlapping training sets. Bouckaert and Frank [47] extend this to a corrected repeated k-fold CV test.
- **Many tasks.** Demšar [48] recommends the Wilcoxon signed-rank test for two methods across multiple datasets, and the Friedman test with post-hoc tests and critical-difference diagrams for several methods. This fits a comparison across the nine HEST tasks.
- **Many genes.** Benjamini and Hochberg [49] control the false discovery rate for per-gene tests. The bootstrap [50] gives confidence intervals. *(Our analysis)* With few patients per task, resample at the patient/slide level (cluster bootstrap), not at the spot or gene level.
- **Variance.** Bouthillier et al. [51] show variance from data sampling, initialisation and hyperparameters "impact[s] markedly the results". Randomising more sources of variation improves comparisons. *Relevance:* LoRA results need several seeds.
- **Dependent correlations.** Zou [52] gives confidence intervals for differences between correlations, including dependent (overlapping) correlations. This applies when two models' per-gene r are computed against the same measured expression.

---

## 5 Augmentation and stain variability

- **Augmentation vs normalisation.** Tellez et al. [53] compared colour augmentation and normalisation across four organs and nine labs. Colour augmentation (HSV or HED) "was crucial to obtain top classification performance, regardless of the stain color normalization technique". Light and strong augmentation performed similarly, with a slight edge for light. Overall top performance was achieved without normalisation, which "is not a necessary condition". They recommend light augmentation if normalisation is used, and strong if not.
- **HED augmentation.** Tellez et al. [54] introduced augmentation that perturbs the haematoxylin and eosin channels directly after colour deconvolution, producing stain-invariant detectors.
- **Classical normalisation.** Macenko [55], Reinhard colour transfer [56] and Vahadane structure-preserving sparse stain separation [57] are the standard methods.
- **Automated augmentation.** Faryna et al. [58] found automatic augmentation search matched (metastasis detection) or significantly beat (tissue-type classification) manually curated pathology augmentation, across 25 centres.
- **Measuring shift.** Stacke et al. [59] propose "representation shift", a model-specific domain-shift measure that correlates with performance drop. It could quantify how fine-tuning changes encoder sensitivity to centre or stain.
- **Rotation and flips.** Veeling et al. [60] build in rotation equivariance (the p4m group: 90° rotations and reflections) because histology has no canonical orientation. This supports flips and 90° rotations as label-preserving augmentations.
- **Foundation models and site effects.**
  - de Jong et al. [61] found that all ten evaluated pathology FMs represent the medical centre "to a strong degree", with embedding spaces organised more by centre than by biology. Only one scored above 1 on their robustness index.
  - Kömen et al. [62] found that hospital signatures persist in FM embeddings, survive stain normalisation, dominate embedding distances and appear across principal components.
  - Howard et al. [41] showed this for CNNs on TCGA.
  - *Relevance:* PCA(256) on raw FM embeddings may spend leading components on site/stain variation. Colour augmentation during LoRA training is one way to push the encoder towards stain invariance.

---

## 6 Implications for this project's design

**Frozen encoder → StandardScaler → PCA(256) → Ridge with fixed alpha (HEST protocol).**
Well supported as a *benchmark-comparable* baseline: linear probes are the accepted representation test [11, 12], and this exactly reproduces HEST [14].
Watch out for three things:
1. The fixed λ = 100/(M·C) ≈ 0.008 is effectively no regularisation. Results may be noisy for encoders whose top-256 PCs are dominated by site/stain variance [61, 62].
2. Rankings from one probe setting are fragile [9, 10, 11].
3. Scaler and PCA must be fitted on training patients only.

Suggested changes:
- State explicitly whether M is the raw embedding dimension or 256.
- Report the effective alpha.
- Keep this as the "HEST-comparable" column, and add the tuned-alpha column as the main analysis.
- Add a Spearman rank-correlation of encoder rankings between the two probe settings to quantify ranking sensitivity.

**Ridge with alpha tuned by leave-one-sample-out grouped CV.**
Well motivated: tuned L2 penalties are standard in rigorous linear evaluation [10]. The selection must, however, be **nested**: an inner grouped CV within each outer training fold, never selecting alpha on the outer test patient [20, 21].
Watch out:
- If a patient contributes several samples, "leave-one-*sample*-out" in the inner loop leaks patient identity across inner folds. Group the inner loop by **patient** (consistent with the outer loop), and fall back to sample-level grouping only when a fold has a single training patient.
- Tuning per gene vs one shared alpha changes the comparison. Per-gene alpha (e.g. `RidgeCV` with `alpha_per_target=True` inside the inner loop) is cheap and defensible; report which you use.
- Use a log-spaced grid that spans HEST's λ (about 1e-3) up to about 1e5, and report how often the chosen alpha lands on a grid edge.

**Spatial-context probe (concatenate own embedding with mean of k nearest spots, k = 6 and k = 18).**
Partly supported. Neighbourhood and global context helped in TRIPLEX, Hist2ST, SEPAL and asGNN [24, 27, 28, 29], and there is a clear biological rationale [33]. A large benchmark nevertheless found strong single-spot models beat neighbour-based ones [32]. With k = 18 the summary spans about 0.45 mm and drifts towards slide-level information that can inflate pooled correlations [38].

Watch out:
- Define neighbours by physical distance (µm, from the spot-grid coordinates), not pixel distance at differing resolutions.
- Handle edge and missing spots, for example with a radius-based ring and a count feature.
- Fit PCA on the concatenated vector, or PCA each half separately. Otherwise the doubled dimension changes regularisation, a confound flagged by HEST itself [14].
- Neighbour features use only test-slide *images*, never test labels, so they are legitimate at inference.

Suggested controls:
1. **Prediction smoothing:** average the k = 0 model's *predictions* over the same neighbours. If this matches the context probe, the gain is smoothing, not new information.
2. **Slide-mean baseline:** predict each spot with the training-fit model applied to the slide-mean embedding [38].
3. **Shuffled-neighbour control:** use random same-slide spots in place of the ring.
4. Report per-slide (not pooled) r alongside the HEST-style aggregate.
5. Optionally add k = 0 / 6 / 18 as an ordered series to show a dose–response.

**LoRA fine-tuning (attention layers + linear head, MSE on z-scored log1p, augmentations); report the fine-tuned head and a ridge probe on fine-tuned embeddings.**
Supported in direction: PEFT/LoRA beats or matches linear probing in pathology, particularly with few labels [5, 6, 7]. LoRA improved expression PCC over frozen PCA-ridge by about 0.01–0.06 on HEST subsets [15]. The expected gain is small, however, and can be negative for some encoder/organ pairs [15]. Features can distort under a randomly initialised head [1], and with few training patients per HEST task overfitting is the main risk.

Suggested changes:
1. **Initialise the linear head from the fold's ridge solution (LP-FT [1])**, or warm up the head with the encoder frozen before enabling LoRA.
2. Select epochs/early stopping and LoRA rank/learning rate on an **inner validation patient**, never the outer test patient [20, 21].
3. Compute z-scoring means and SDs on training patients only.
4. Use ≥3 seeds and report seed variance [51].
5. For the "ridge on fine-tuned embeddings" probe, note that training-patient embeddings were optimised on the same labels the ridge is then fitted to. Train-fold features are therefore optimistically separable, a mismatch with test features. Report it, but treat the fine-tuned head as primary. If budget allows, cross-fit (fine-tune on half the training patients, fit ridge on the other half).
6. Consider a surgical/early-layer LoRA variant, or adding the MLP blocks, as an ablation [8]. Stain shift is input-level, and MAE shows MLP-block tuning carries much of the gain [9].
7. Check that fine-tuning does not increase site encoding, for example with a centre/slide-ID probe on embeddings before and after [59, 61, 62].

**Augmentations (flips, 90° rotations, colour jitter).**
Well supported: flips and 90° rotations are exact symmetries of histology [60], and colour augmentation is the single most important stain-robustness intervention [53]. Normalisation is unnecessary for top performance [53] and does not remove FM site signatures [62].

Watch out:
- Generic RGB colour jitter is not the same as HED/HSV stain augmentation. Prefer light HED or HSV jitter [53, 54], or tune the strength.
- Keep augmentations consistent between the fine-tuned and frozen arms where relevant.

Suggested addition: test-time augmentation for the frozen probe (average embeddings over the 8 dihedral transforms). This makes the frozen baseline fairer by giving it the same invariances the LoRA arm learns.

**Metric: per-gene Pearson r over the 50 most variable genes, averaged over patient-level folds.**
Standard for HEST [14] and comparable with the literature, but known to be fragile [38]. It favours high-variance genes [32], and the order of aggregation matters.

Suggested changes:
1. Report per-gene Pearson **and** Spearman, plus MSE in z-space.
2. State whether r is computed per test slide or on pooled test spots, and add the per-slide variant [38].
3. Add a **library-size baseline** (predict each gene from the log total UMI of the spot, and from an image model trained to predict log total UMI) to show how much of r is depth/cell-density [42]. As a sensitivity analysis, also evaluate on library-size-normalised log1p targets (CP10k) [43].
4. For statistics:
   - Within a task, use a paired comparison of per-gene r between methods, with a patient-cluster bootstrap CI on the mean difference [50]. Per-gene Wilcoxon tests are acceptable only with BH-FDR [49], and genes are not independent.
   - Across the nine tasks, use Wilcoxon signed-rank (two methods) or Friedman + post-hoc with critical-difference diagrams [48].
   - If reporting fold-level t-tests, use the Nadeau–Bengio correction [46, 47], never the naive paired t-test [45].
5. Disclose that HEST's gene panel was chosen on all samples [14], and select any additional gene sets on training folds only [40].

---

## 7 Reference list

1. Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. *ICLR* 2022 (oral). arXiv:2202.10054. https://arxiv.org/abs/2202.10054
2. Hu EJ, Shen Y, Wallis P, Allen-Zhu Z, Li Y, Wang S, Wang L, Chen W. LoRA: Low-Rank Adaptation of Large Language Models. *ICLR* 2022. arXiv:2106.09685. https://arxiv.org/abs/2106.09685 ; https://openreview.net/forum?id=nZeVKeeFYf9
3. Han Z, Gao C, Liu J, Zhang J, Zhang SQ. Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey. arXiv:2403.14608, 2024. https://arxiv.org/abs/2403.14608
4. Xin Y, Yang J, Luo S, Du Y, Qin Q, Cen K, et al. Parameter-Efficient Fine-Tuning for Pre-Trained Vision Models: A Survey and Benchmark. arXiv:2402.02242, 2024. https://arxiv.org/abs/2402.02242
5. Dutt R, Ericsson L, Sanchez P, Tsaftaris SA, Hospedales T. Parameter-Efficient Fine-Tuning for Medical Image Analysis: The Missed Opportunity. *MIDL* 2024 (oral). arXiv:2305.08252. https://arxiv.org/abs/2305.08252
6. Lee J, Lim J, Byeon K, Kwak JT. Benchmarking Pathology Foundation Models: Adaptation Strategies and Scenarios. arXiv:2410.16038, 2024. https://arxiv.org/abs/2410.16038
7. Ammeling J, Ganz J, Rosbach E, Lausser L, Bertram CA, Breininger K, et al. Benchmarking Foundation Models for Mitotic Figure Classification. *Machine Learning for Biomedical Imaging (MELBA)* 2026. doi:10.59275/j.melba.2026-a3eb ; arXiv:2508.04441. https://arxiv.org/abs/2508.04441
8. Lee Y, Chen AS, Tajwar F, Kumar A, Yao H, Liang P, Finn C. Surgical Fine-Tuning Improves Adaptation to Distribution Shifts. *ICLR* 2023. arXiv:2210.11466. https://arxiv.org/abs/2210.11466
9. He K, Chen X, Xie S, Li Y, Dollár P, Girshick R. Masked Autoencoders Are Scalable Vision Learners. *CVPR* 2022, 15979–15988. doi:10.1109/CVPR52688.2022.01553 ; arXiv:2111.06377
10. Kornblith S, Shlens J, Le QV. Do Better ImageNet Models Transfer Better? *CVPR* 2019, 2656–2666. doi:10.1109/CVPR.2019.00277 ; arXiv:1805.08974
11. Kolesnikov A, Zhai X, Beyer L. Revisiting Self-Supervised Visual Representation Learning. *CVPR* 2019, 1920–1929. doi:10.1109/CVPR.2019.00202 ; arXiv:1901.09005
12. Alain G, Bengio Y. Understanding intermediate layers using linear classifier probes. arXiv:1610.01644, 2016. https://arxiv.org/abs/1610.01644
13. Neidlinger P, El Nahhas OSM, Muti HS, Lenz T, Hoffmeister M, et al. Benchmarking foundation models as feature extractors for weakly supervised computational pathology. *Nature Biomedical Engineering* 10, 1113–1123 (published online 2025). doi:10.1038/s41551-025-01516-3
14. Jaume G, Doucet P, Song AH, Lu MY, Almagro-Pérez C, Wagner SJ, Vaidya AJ, Chen RJ, Williamson DFK, Kim A, Mahmood F. HEST-1k: A Dataset for Spatial Transcriptomics and Histology Image Analysis. *NeurIPS* 2024 (spotlight), 53798–53833. doi:10.52202/079017-1704 ; arXiv:2406.16192
15. Pan S, Chen J, Secrier M. Teaching pathology foundation models to accurately predict gene expression with parameter efficient knowledge transfer. arXiv:2504.07061, 2025. https://arxiv.org/abs/2504.07061
16. Lee M, Kim J, Yun J, Yu S, Jang J. MINT: Molecularly Informed Training with Spatial Transcriptomics Supervision for Pathology Foundation Models. arXiv:2603.07895, 2026. https://arxiv.org/abs/2603.07895
17. Hemker K, Song AH, Almagro-Pérez C, Jaume G, Wagner SJ, Vaidya A, et al. Towards Spatial Transcriptomics-driven Pathology Foundation Models (SEAL). arXiv:2602.14177, 2026. https://arxiv.org/abs/2602.14177
18. Gindra RH, Palla G, Nguyen M, Wagner SJ, Tran M, Theis FJ, et al. A Large-Scale Benchmark of Cross-Modal Learning for Histology and Gene Expression in Spatial Transcriptomics (HESCAPE). arXiv:2508.01490, 2025. https://arxiv.org/abs/2508.01490
19. Hoerl AE, Kennard RW. Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics* 12(1), 55–67, 1970. doi:10.1080/00401706.1970.10488634
20. Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 7, 91, 2006. doi:10.1186/1471-2105-7-91
21. Cawley GC, Talbot NLC. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *JMLR* 11, 2079–2107, 2010. https://jmlr.org/papers/v11/cawley10a.html
22. He B, Bergenstråhle L, Stenbeck L, Abid A, Andersson A, Borg Å, Maaskola J, Lundeberg J, Zou J. Integrating spatial gene expression and breast tumour morphology via deep learning. *Nature Biomedical Engineering* 4(8), 827–834, 2020. doi:10.1038/s41551-020-0578-x
23. Pang M, Su K, Li M. Leveraging information in spatial transcriptomics to predict super-resolution gene expression from histology images in tumors (HisToGene). bioRxiv 2021. doi:10.1101/2021.11.28.470212
24. Zeng Y, Wei Z, Yu W, Yin R, Yuan Y, Li B, Tang Z, Lu Y, Yang Y. Spatial transcriptomics prediction from histology jointly through Transformer and graph neural networks (Hist2ST). *Briefings in Bioinformatics* 23(5), bbac297, 2022. doi:10.1093/bib/bbac297
25. Yang Y, Hossain MZ, Stone EA, Rahman S. Exemplar Guided Deep Neural Network for Spatial Transcriptomics Analysis of Gene Expression Prediction (EGN). *WACV* 2023, 5028–5037. doi:10.1109/WACV56688.2023.00501 ; arXiv:2210.16721
26. Xie R, Pang K, Chung SW, Perciani CT, MacParland SA, Wang B, et al. Spatially Resolved Gene Expression Prediction from H&E Histology Images via Bi-modal Contrastive Learning (BLEEP). *NeurIPS* 2023. arXiv:2306.01859. https://arxiv.org/abs/2306.01859
27. Mejia G, Cárdenas P, Ruiz D, Castillo A, Arbeláez P. SEPAL: Spatial Gene Expression Prediction from Local Graphs. *ICCV Workshops (CVAMD)* 2023, 2294–2303. arXiv:2309.01036. https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/html/Mejia_SEPAL_Spatial_Gene_Expression_Prediction_from_Local_Graphs_ICCVW_2023_paper.html
28. Song T, Cosatto E, Wang G, Kuang R, Gerstein M, Min MR, Warrell J. Predicting spatially resolved gene expression via tissue morphology using adaptive spatial GNNs (asGNN). *Bioinformatics* 40(Suppl 2), ii111–ii119, 2024. doi:10.1093/bioinformatics/btae383
29. Chung Y, Ha JH, Im KC, Lee JS. Accurate Spatial Gene Expression Prediction by Integrating Multi-Resolution Features (TRIPLEX). *CVPR* 2024, 11591–11600. arXiv:2403.07592. https://arxiv.org/abs/2403.07592
30. Zhang D, Schroeder A, Yan H, Yang H, Hu J, Lee MYY, et al. Inferring super-resolution tissue architecture by integrating spatial transcriptomics with histology (iStar). *Nature Biotechnology* 42(9), 1372–1377, 2024. doi:10.1038/s41587-023-02019-9
31. Schmauch B, Romagnoni A, Pronier E, Saillard C, Maillé P, et al. A deep learning model to predict RNA-Seq expression of tumours from whole slide images (HE2RNA). *Nature Communications* 11, 3877, 2020. doi:10.1038/s41467-020-17678-4
32. Wang C, Chan AS, Fu X, Ghazanfar S, Kim J, Patrick E, Yang JYH. Benchmarking the translational potential of spatial gene expression prediction from histology. *Nature Communications* 16, 1544, 2025. doi:10.1038/s41467-025-56618-y
33. Armingol E, Officer A, Harismendy O, Lewis NE. Deciphering cell–cell interactions and communication from gene expression. *Nature Reviews Genetics* 22(2), 71–88, 2021. doi:10.1038/s41576-020-00292-x
34. *Orchestrating Spatial Transcriptomics Analysis with Bioconductor* (OSTA), chapter "Introduction" (sequencing-based ST / 10x Visium). Bioconductor online book. https://bioconductor.org/books/release/OSTA/pages/seq-introduction.html (accessed Dec 2026)
35. Roberts DR, Bahn V, Ciuti S, Boyce MS, Elith J, et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8), 913–929, 2017. doi:10.1111/ecog.02881
36. Ploton P, Mortier F, Réjou-Méchain M, Barbier N, Picard N, et al. Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications* 11, 4540, 2020. doi:10.1038/s41467-020-18321-y
37. Wadoux AMJ-C, Heuvelink GBM, de Bruin S, Brus DJ. Spatial cross-validation is not the right way to evaluate map accuracy. *Ecological Modelling* 457, 109692, 2021. doi:10.1016/j.ecolmodel.2021.109692
38. Dip SA, Zhang L. Measuring What Histology Can Predict: Leakage-Stratified Evaluation for Spatial Transcriptomics. NeurIPS 2026 Workshop (Agentic AI for Biological Discovery), poster. https://neurips.cc/virtual/2026/172559 ; OpenReview id mkRl0rIn01
39. Bussola N, Marcolini A, Maggio V, Jurman G, Furlanello C. AI Slipping on Tiles: Data Leakage in Digital Pathology. In *Pattern Recognition. ICPR International Workshops and Challenges*, LNCS, 167–182, 2021. doi:10.1007/978-3-030-68763-2_13 ; arXiv:1909.06539
40. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 100804, 2023. doi:10.1016/j.patter.2023.100804
41. Howard FM, Dolezal J, Kochanny S, Schulte J, Chen H, et al. The impact of site-specific digital histology signatures on deep learning model accuracy and bias. *Nature Communications* 12, 4423, 2021. doi:10.1038/s41467-021-24698-1
42. Bhuva DD, Tan CW, Salim A, Marceaux C, Pickering MA, et al. Library size confounds biology in spatial transcriptomics data. *Genome Biology* 25, 99, 2024. doi:10.1186/s13059-024-03241-7
43. Ahlmann-Eltze C, Huber W. Comparison of transformations for single-cell RNA-seq data. *Nature Methods* 20(5), 665–672, 2023. doi:10.1038/s41592-023-01814-1
44. Mejia G, Ruiz D, Cárdenas P, Manrique L, Vega D, Arbeláez P. SpaRED benchmark: Enhancing Gene Expression Prediction from Histology Images with Spatial Transcriptomics Completion. arXiv:2407.13027, 2024. https://arxiv.org/abs/2407.13027
45. Dietterich TG. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation* 10(7), 1895–1923, 1998. doi:10.1162/089976698300017197
46. Nadeau C, Bengio Y. Inference for the Generalization Error. *Machine Learning* 52(3), 239–281, 2003. doi:10.1023/A:1024068626366
47. Bouckaert R, Frank E. Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*, LNCS, 3–12. doi:10.1007/978-3-540-24775-3_3
48. Demšar J. Statistical Comparisons of Classifiers over Multiple Data Sets. *JMLR* 7, 1–30, 2006. https://jmlr.org/papers/v7/demsar06a.html
49. Benjamini Y, Hochberg Y. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *JRSS-B* 57(1), 289–300, 1995. doi:10.1111/j.2517-6161.1995.tb02031.x
50. Efron B, Tibshirani RJ. *An Introduction to the Bootstrap*. Chapman & Hall/CRC, 1993. doi:10.1007/978-1-4899-4541-9
51. Bouthillier X, Delaunay P, Bronzi M, Trofimov A, Nichyporuk B, Szeto J, et al. Accounting for Variance in Machine Learning Benchmarks. arXiv:2103.03098, 2021 (submitted to MLSys 2021). https://arxiv.org/abs/2103.03098
52. Zou GY. Toward using confidence intervals to compare correlations. *Psychological Methods* 12(4), 399–413, 2007. doi:10.1037/1082-989X.12.4.399
53. Tellez D, Litjens G, Bándi P, Bulten W, Bokhorst J-M, Ciompi F, van der Laak J. Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. *Medical Image Analysis* 58, 101544, 2019. doi:10.1016/j.media.2019.101544 ; arXiv:1902.06543
54. Tellez D, Balkenhol M, Otte-Höller I, van de Loo R, Vogels R, et al. Whole-Slide Mitosis Detection in H&E Breast Histology Using PHH3 as a Reference to Train Distilled Stain-Invariant Convolutional Networks. *IEEE TMI* 37(9), 2126–2136, 2018. doi:10.1109/TMI.2018.2820199
55. Macenko M, Niethammer M, Marron JS, Borland D, Woosley JT, et al. A method for normalizing histology slides for quantitative analysis. *IEEE ISBI* 2009, 1107–1110. doi:10.1109/ISBI.2009.5193250
56. Reinhard E, Adhikhmin M, Gooch B, Shirley P. Color transfer between images. *IEEE Computer Graphics and Applications* 21(4), 34–41, 2001. doi:10.1109/38.946629
57. Vahadane A, Peng T, Sethi A, Albarqouni S, Wang L, et al. Structure-Preserving Color Normalization and Sparse Stain Separation for Histological Images. *IEEE TMI* 35(8), 1962–1971, 2016. doi:10.1109/TMI.2016.2529665
58. Faryna K, van der Laak J, Litjens G. Automatic data augmentation to improve generalization of deep learning in H&E stained histopathology. *Computers in Biology and Medicine* 170, 108018, 2024. doi:10.1016/j.compbiomed.2024.108018
59. Stacke K, Eilertsen G, Unger J, Lundström C. Measuring Domain Shift for Deep Learning in Histopathology. *IEEE JBHI* 25(2), 325–336, 2021. doi:10.1109/JBHI.2020.3032060
60. Veeling BS, Linmans J, Winkens J, Cohen T, Welling M. Rotation Equivariant CNNs for Digital Pathology. *MICCAI* 2018, LNCS, 210–218. doi:10.1007/978-3-030-00934-2_24 ; arXiv:1806.03962
61. de Jong ED, Marcus E, Teuwen J. Current Pathology Foundation Models are unrobust to Medical Center Differences. arXiv:2501.18055, 2025. https://arxiv.org/abs/2501.18055
62. Kömen J, Marienwald H, Dippel J, Hense J. Do Histopathological Foundation Models Eliminate Batch Effects? A Comparative Study. AIM-FM Workshop @ NeurIPS 2024. arXiv:2411.05489. https://arxiv.org/abs/2411.05489

---

## Unverified

These items were looked for but could not be confirmed to the standard above. They are not cited as evidence in the text.

- **Ruifrok AC, Johnston DA (2001), "Quantification of histochemical staining by color deconvolution"**, *Anal Quant Cytol Histol*. This is the colour-deconvolution basis of HED augmentation. Crossref returned only a related 2003 paper, and no DOI was found. It is mentioned only indirectly via [54].
- **The HEST-1k track (Datasets & Benchmarks vs main track).** NeurIPS 2024 publication, spotlight status and proceedings DOI were verified [14]. The specific track was not confirmed.
- **PEKA venue (reported in a search snippet as MICCAI 2025) and its split protocol.** Only the arXiv preprint and the PCC tables were verified [15].
- **Peer-review status of MINT [16], SEAL [17], HESCAPE [18], SpaRED [44], the PEFT surveys [3, 4] and the Bouthillier et al. MLSys acceptance [51].** These are cited as arXiv preprints.
- **Dip & Zhang [38].** A workshop poster, verified from the NeurIPS virtual page only; no arXiv version was found. Treat its quantitative claims as preliminary.
- **No study was found that applies plain LoRA + linear head on HEST-Benchmark's own patient-level folds**, or that tests neighbour-mean concatenation of FM embeddings on HEST-Bench. HistoLoop (arXiv:2610.28339) and FLAG (arXiv:2605.18055) surfaced in searches as possibly related, but were not read or verified.
- **The exact meaning of M in HEST's λ = 100/(M·C)** (raw embedding dimension vs 256 PCs). The paper text says "embedding dimension". Confirm in the HEST code before stating the effective alpha.
