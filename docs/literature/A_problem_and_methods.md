# Literature note A: the problem and prior methods

Project: **histo2gene**, which predicts spatial gene expression from H&E histology with pathology foundation models. It is evaluated on HEST-Benchmark [30].
Theme A covers why the problem matters, what biology allows, how methods for predicting gene expression from histology have developed, and what benchmarks say about them.

Every citation below was checked against a primary or bibliographic source (publisher page, arXiv, CVF/PMLR/NeurIPS proceedings, Crossref, or Europe PMC). **[preprint]** marks work that is not peer-reviewed. The numbers quoted are the ones the authors report. Different papers use different splits, gene sets and metrics, so their numbers **cannot be compared directly** unless a sentence says otherwise.

---

## Summary

- **The problem is worth solving.** Spatial transcriptomics (ST) costs roughly USD 1.4k–3k per sample in reagents alone. It is not part of routine care. H&E slides exist for almost every tumour. Inferring expression from H&E ("virtual ST") could add molecular readouts to large archival cohorts at almost no cost [4,9,10].
- **Morphology carries real but partial information about expression.** The best-predicted genes are those that track cell type or tissue composition: tumour, immune, stromal and metabolic programmes such as FASN, GNAS, MYL12B, SCD and immune markers. Low-expressed, sparse and cell-state genes with no visible correlate are predicted poorly [7,8,10,32].
- **Methods have moved from single-spot CNNs to models that use more context**: neighbourhood models, whole-slide transformers and GNNs, multi-scale fusion, exemplar retrieval and contrastive alignment. Generative (diffusion and flow-matching) models and models built on foundation-model features followed (2023–2026). Reported gains are often measured under different protocols.
- **Independent benchmarks undercut much of the reported progress.** Wang et al. (Nat Commun 2025) re-ran 11 methods. No single method won. Average PCC was below 0.25 on ST data, and **models that use single-spot patches outperformed those using neighbouring or whole-slide context** [32].
- **The image encoder matters more than the architecture.** HEST-Benchmark shows that a frozen pathology foundation model with a PCA and ridge probe gives strong baselines. Performance scales with encoder size (R = 0.81 against log parameter count) [30]. STP-Bench (2026, preprint) reports that putting a single foundation-model encoder under all 21 methods "substantially re-orders model rankings", which suggests that architecture and encoder effects were conflated in earlier work [34].
- **Spatial context is contested.** STFlow (ICML 2025) reports about 18% relative PCC gain over frozen-FM baselines on HEST-Bench from local k-NN spatial attention [25]. The Wang benchmark found that context did not help [32]. A simple, controlled test such as our k-NN mean-embedding concatenation is missing from the literature.
- **Fine-tuning foundation models on expression is new and promising but under-tested.** PEKA (2025, preprint) reports that every PEFT method, LoRA included, beats frozen features on HEST-derived data [35]. MINT (2026, preprint) reports mean Pearson r = 0.440 on HEST-Bench, but it is trained on 577 HEST samples [36]. HESCAPE found that contrastive image–gene pretraining can *degrade* direct expression prediction [33].
- **Evaluation itself is fragile.** Mean PCC rewards over-smoothed predictions [24]. Benchmarks disagree on splits (leave-one-out versus patient-stratified) [20,32]. Results depend strongly on the gene set and the tissue [30,32].

---

## 1 Motivation

### 1.1 What spatial transcriptomics measures
Spatial transcriptomics keeps the tissue coordinates of RNA measurements.
- **Spatial Transcriptomics (ST).** The array-based method of Ståhl et al. (Science 2016) captured polyadenylated RNA on spatially barcoded spots of 100 µm diameter with 200 µm centre-to-centre spacing. That is about 1,000 spots per array, each covering multiple cells [1]. Most early histology-to-expression datasets come from this platform, including ST-Net's 23-patient breast cohort and the HER2+ and cSCC sets.
- **10x Visium** is the commercial successor. It uses smaller 55 µm spots, but each spot still covers several cells. The 55 µm figure comes from secondary sources; see Unverified.
- **Imaging-based platforms** such as 10x **Xenium** give subcellular, single-cell resolution for a targeted gene panel. Janesick et al. (Nat Commun 2023) combined Xenium with Visium and scFFPE-seq to map a breast tumour microenvironment, including invasion at DCIS boundaries [2].
- Moses & Pachter's "Museum of spatial transcriptomics" (Nat Methods 2022) traces the field from 1987 and catalogues its technologies and trends [3].

HEST-1k combines many of these sources. It holds 1,229 ST profiles linked to WSIs across 26 organs in arXiv v2, mostly Visium plus Xenium and older ST [30]. STimage-1K4M is a parallel effort with 1,149 slides and 4.29 M spots [31].

### 1.2 Limits of ST: cost, throughput, access
- **Cost.** Smith et al. (Glomerular Diseases 2024) estimated reagent and consumable costs per kidney biopsy. They report about USD 774 for GeoMx DSP, USD 1,394 for Visium on fresh-frozen tissue, USD 1,762 for Visium on FFPE and USD 2,954 for Visium HD. They add that overheads may contribute a further 20–25% [4]. DeepSpaCE's authors also cite chip, reagent and sequencing cost as the main barrier [12].
- **Throughput and access.** ST needs specialised instruments and sequencing. Capture areas are small, and per-sample turnaround is long, so cohorts are tens of slides rather than thousands. Translating ST to the clinic remains an open problem, as reviewed by [4] and by Pentimalli, Karaiskos & Rajewsky (Annu Rev Pathol 2025) [5].
- **Contrast with H&E.** H&E is cheap and routine. It exists for essentially every resected or biopsied tumour, as in TCGA and hospital archives.

### 1.3 Why predicting expression from H&E matters
1. **Cohort-scale virtual molecular profiling.** HE2RNA predicted bulk RNA-seq from TCGA WSIs across 28 cancer types and 8,725 patients. It used the learned transcriptomic representation to improve MSI detection on small datasets [9]. SEQUOIA (UNI-based) predicted transcriptomes across 16 cancer types and used them to stratify breast-cancer recurrence risk [23].
2. **Biomarkers and treatment response.** DeepPT and ENLIGHT impute transcriptomes from H&E and then predict response to targeted or immune therapy. They report an overall odds ratio of 2.28 for identifying responders across five cohorts [22].
3. **Spatial biomarkers at no assay cost.** ST-Net showed that spot-level predictions generalised to TCGA without retraining [10]. HE2RNA's "virtual spatialization" matched CD3 and CD20 staining [9].
4. **Cheaper ST experiments.** Super-resolution and imputation of unmeasured sections (DeepSpaCE, iStar) and in-context completion of partly measured slides (STPath) reduce how much has to be sequenced [12,19,29].
5. **Translational caveat.** Wang et al. found that survival models built on predicted expression come close to bulk RNA-seq C-indices in some settings. One example is HER2+, with 0.55 for DeepPT against 0.58 for RNA-seq. They conclude the methods are **not yet ready for clinical translation** [32].

---

## 2 Biological basis and limits

### 2.1 Why morphology should carry expression information
- **Tissue composition.** H&E shows the proportions and arrangement of tumour cells, lymphocytes, fibroblasts, vessels, necrosis and extracellular matrix. Marker genes of these compartments (immune, ECM and epithelial programmes) vary with what is visible. Fu et al. (Nat Cancer 2020) ran pan-cancer histopathology on more than 17,000 TCGA images from 28 cancer types. They found widespread links between histology and bulk expression that reflect tumour composition, and they localised transcriptomically defined TILs [7].
- **Statistical evidence of coupling.** ImageCCA (Ash et al., Nat Commun 2021) used autoencoder image features and sparse CCA. It found gene sets associated with ECM structure in TCGA and image-morphology QTLs in GTEx thyroid and colon [8].
- **Genotype to phenotype.** Mutations leave morphological traces. Coudray et al. (Nat Med 2018) predicted six mutated genes in lung adenocarcinoma (STK11, EGFR, FAT1, SETBP1, KRAS, TP53) with per-slide AUCs of 0.733–0.856 [6]. Expression sits closer to phenotype than DNA does, so it should be at least as predictable for genes that drive visible programmes.
- **Spatial ground truth.** ST-Net found 102 genes whose spatial variation was predictable from H&E at about 100 µm resolution. These included breast-cancer heterogeneity biomarkers and genes tied to co-localised tumour growth and immune activation [10].

### 2.2 Which genes are predictable, and why
Evidence across studies is consistent.
- **Highly variable, highly expressed and spatially variable genes** are predicted best. Low-expressed and zero-inflated genes are predicted worst [32]. Wang et al. found better performance on HVGs and SVGs than on all genes. Examples of well-predicted genes are FASN, GNAS, MYL12B, SCD and PFN1, the last with r = 0.53 in cSCC for EGNv2 [32].
- **Tissue matters.** In HEST-Benchmark the best encoder's PCC (PCA and ridge on the top 50 HVGs) ranges from 0.64 (SKCM) to 0.23 (READ). READ and ccRCC are hard for all encoders [30].
- **Cell-type and metabolic markers** are recovered, for example CYP3A4 in liver with r = 0.74 for BLEEP [16]. Genes that reflect transient cell state, signalling or post-transcriptional regulation with no morphological correlate are unlikely to be recoverable from H&E at any resolution.
- **At single-cell resolution** (Xenium 5K), adapted foundation models reach their highest r (0.643) on spatially variable genes. The authors explicitly note the limits of morphology-based molecular inference [37].

### 2.3 Fundamental limits and confounders
- **Many-to-one mapping.** Similar-looking tissue can differ in expression. Stem frames the image-to-expression mapping as one-to-many, which motivates generative models [24].
- **Resolution mismatch.** A 55–100 µm spot mixes many cells, so the target is effectively a composition-weighted average. This partly explains why composition-driven genes dominate.
- **Noise and sparsity in the targets.** ST counts are sparse and noisy. MERGE argues for gene-aware smoothing of targets [26]. Mean PCC can be inflated by predictions that collapse toward the mean, which is the "flat variation" problem shown for TRIPLEX and HisToGene [24].
- **Batch, site and stain effects.** Cross-subtype and cross-resolution transfer is generally weak [32]. HESCAPE identifies batch effects as a key obstacle to aligning histology with expression [33].

---

## 3 Survey of methods (chronological)

### 3.1 Narrative

**Bulk-level precursors (2018–2020).** Coudray et al. [6] established that molecular state (mutations) can be read from H&E with deep CNNs. **HE2RNA** (Schmauch et al., Nat Commun 2020) [9] predicts bulk RNA-seq from WSIs using weak supervision. Tile features (ResNet on ImageNet) feed a multitask MLP, and tile scores are aggregated to slide level. It was trained on TCGA (28 cancers, 8,725 patients) and gives interpretable tile maps ("virtual spatialization"). Fu et al. [7] ran a parallel pan-cancer analysis. Later bulk models are **DeepPT** (Hoang et al., Nat Cancer 2024) [22], with cancer-specific models across 16 TCGA cohorts that feed a response predictor, and **SEQUOIA** (Pizurica et al., Nat Commun 2024) [23], a linearized transformer over **UNI** tile features. SEQUOIA is one of the first expression predictors to use a pathology foundation model as its encoder.

**First spot-level model (2020).** **ST-Net** (He et al., Nat Biomed Eng 2020) [10] fine-tunes an ImageNet DenseNet-121 on single spot patches to predict the 250 most highly expressed genes. Data were 30,612 spots from 23 breast-cancer patients, evaluated with leave-one-patient-out CV. It found 102 significantly predictable genes and generalised to TCGA. It is the reference baseline in nearly every later paper.

**Adding spatial context (2021–2023).**
- **HisToGene** (Pang, Su & Li, bioRxiv 2021) [11] **[preprint]** treats all spot patches of a slide as ViT tokens with learnable position embeddings. It predicts at super-resolution by dense overlapping sampling and reported gains over ST-Net on 32 HER2+ sections (785 genes).
- **DeepSpaCE** (Monjo et al., Sci Rep 2022) [12] is a VGG-style CNN for single-spot prediction, super-resolution and section imputation. A semi-supervised variant uses unlabeled images.
- **Hist2ST** (Zeng et al., Brief Bioinform 2022) [13] combines a ConvMixer for spot-local features, a Transformer for slide-global relations and a GNN over neighbouring spots, with self-distillation for small data. It was tested on HER2+ and cSCC.
- **THItoGene** (Jia et al., Brief Bioinform 2024; online Dec 2023) [18] combines dynamic convolution, capsule networks, ViT and a graph attention network to fuse multi-view neighbourhood features with spot position. It was tested on HER2+ and cSCC.

**Retrieval and exemplar-based models (2023).** **EGN** (Yang et al., WACV 2023) [14] retrieves the nearest "exemplar" windows in an unsupervised feature space and uses an Exemplar Bridging block to revise ViT features with exemplar expression. **EGGN** (Pattern Recognit 2024) [15] extends this to a GraphSAGE backbone over a graph of neighbouring windows and exemplars. In the Wang benchmark it appears as EGNv2 and was the best overall on ST data [32]. **BrST-Net** (Rahaman et al., Sci Rep 2023) [17] revisits single-spot backbones (ResNet, Inception, EfficientNet, ViT) with an auxiliary network on the ST-Net data.

**Contrastive image–expression alignment (2023–2024).** **BLEEP** (Xie et al., NeurIPS 2023) [16] learns a CLIP-style joint embedding of spot images (ResNet-50) and expression. At test time it imputes a query patch's expression as the average of the top-K reference profiles whose embeddings are closest. On a single held-out Visium liver slice it roughly doubled ST-Net and HisToGene marker-gene PCC (0.217 against about 0.10). **mclSTExp** (Min et al., Brief Bioinform 2024) [21] adds a Transformer over spots-as-tokens with spatial coordinates before contrastive alignment.

**Multi-scale and whole-slide context (2024–2025).**
- **TRIPLEX** (Chung et al., CVPR 2024) [20] fuses three views: the target spot (fine-tuned encoder), the neighbour region (self-attention) and the global slide (transformer over pre-extracted features with an atypical positional encoding). It used a ResNet-18 pretrained on histology, not a large FM. Under leave-one-patient-out CV it reports mean PCC over all genes of 0.314 on BC1, 0.206 on BC2 and 0.374 on SCC, against 0.194, 0.116 and 0.274 for ST-Net. It also reports external Visium tests.
- **iStar** (Zhang et al., Nat Biotechnol 2024) [19] uses hierarchical image features to super-resolve ST to near single-cell resolution and to predict sections that have only histology.
- **MERGE** (Ganguly et al., CVPR 2025) [26] builds a hierarchical graph whose nodes are clustered by both spatial and morphological similarity, so distant but similar regions can exchange information. It also argues for gene-aware target smoothing.

**Generative models (2025).** **Stem** (Zhu et al., ICLR 2025) [24] is a conditional diffusion model over expression, conditioned on concatenated **UNI and CONCH** embeddings. It argues that regression collapses to averaged, low-variance outputs and proposes a variance-based metric (RVD). On HEST-1k PRAD, TRIPLEX matched Stem on PCC-10 (0.617 against 0.610) but had much worse RVD. **STFlow** (Huang et al., ICML 2025) [25] uses flow matching over the joint expression of a whole slide. Frozen FM spot encoders (UNI, Gigapath, Ciga) feed a denoiser with **local k-NN spatial attention** (k = 8). On HEST-Bench (10 tasks) STFlow reaches average PCC 0.415. The comparisons are 0.395 for TRIPLEX, 0.368 for BLEEP (UNI), 0.344 for UNI and Gigapath with a simple head, and 0.286 for ST-Net.

**Foundation-model era (2024–2026).**
- **Frozen FM encoders as backbones.** UNI [38] and CONCH [39] are now standard encoders, as in SEQUOIA [23], Stem [24], STFlow [25] and HEST [30].
- **Spatial or slide-level foundation models for ST.** **STPath** (Huang et al., bioRxiv 2025) [29] **[preprint]** is a generative spatial transformer over Gigapath spot embeddings. It was trained on HEST-1k and STImage-1K4M (983 slides, 17 organs, 4 platforms). It reports about 34% higher mean PCC than TRIPLEX and supports in-context learning from a few measured spots.
- **Visual–omics foundation model.** **Loki/OmiCLIP** (Chen et al., Nat Methods 2025) [27] is CLIP-style pretraining on 2.2 M Visium patches with gene-sentence text. ST prediction is one of five Loki functions.
- **Single-cell targets.** **GHIST** (Fu et al., Nat Methods 2025) [28] predicts single-cell expression from H&E using subcellular ST (Xenium) for training, with multitask cell-type, neighbourhood and nucleus-morphology heads. Tsang et al. (arXiv 2026, NeurIPS workshop) [37] **[preprint]** adapt pathology FMs to Xenium 5K targets. They report a 2.67× mean gene-wise PCC gain over the standard zero-shot (frozen) baseline.
- **Fine-tuning FMs for expression.** **PEKA** (Pan, Chen & Secrier, arXiv 2025) [35] **[preprint]** uses block-affine adaptation with knowledge distillation and structure alignment. On four HEST-derived datasets with UNI and H-optimus-0, it reports at least a 5% gain over frozen baselines, and it beats other PEFT methods including LoRA. **MINT** (Lee et al., arXiv 2026) [36] **[preprint]** adds an ST token and DINO-style anchoring to the frozen encoder to avoid forgetting. It reports mean r = 0.440 on HEST-Bench.

### 3.2 Comparison table

Abbreviations. *Context*: S = single spot; N = local neighbourhood; W = whole slide or global; M = multi-scale; B = bulk (slide → bulk RNA). *Metric*: PCC = Pearson correlation; LOPO = leave-one-patient-out.

| # | Method (ref) | Year, venue | Context | Architecture | Training data | Metric | Key reported finding | One-line limitation |
|---|---|---|---|---|---|---|---|---|
| 1 | HE2RNA [9] | 2020, Nat Commun | B (tiles → slide) | Tile-level features + multitask model; tile predictions aggregated to slide | TCGA, 28 cancers, 8,725 patients | Per-gene correlation (slide level) | Bulk expression predictable from WSIs; virtual spatialization agrees with CD3/CD20 IHC; transfer improves MSI | Bulk targets; spatial maps unsupervised at spot level |
| 2 | ST-Net [10] | 2020, Nat Biomed Eng | S | DenseNet-121 (ImageNet), fine-tuned | 23 breast-cancer patients, 30,612 spots (ST) | Per-gene PCC, LOPO | 102 genes predictable at about 100 µm; generalises to TCGA | No context; one tissue type; old ST resolution |
| 3 | HisToGene [11] **[preprint]** | 2021, bioRxiv | W | ViT over all spot patches + positional embedding | 32 HER2+ sections, 785 genes | PCC, clustering ARI | Beats ST-Net; super-resolution via dense sampling | Weak in TRIPLEX's re-evaluation [20]; preprint |
| 4 | DeepSpaCE [12] | 2022, Sci Rep | S | CNN; semi-supervised variant | Human breast-cancer ST sections | PCC per gene | Super-resolution and section imputation; semi-supervision helps small data | Small, single-cohort evaluation |
| 5 | Hist2ST [13] | 2022, Brief Bioinform | S+N+W | ConvMixer + Transformer + GNN, self-distillation | HER2+ ST, cSCC ST | PCC; spatial-region clustering | Better than HisToGene/ST-Net under authors' LOOCV | Near-zero PCC in TRIPLEX's patient-wise re-evaluation [20] |
| 6 | EGN [14] | 2023, WACV | S + exemplars | ViT + unsupervised exemplar retrieval + Exemplar Bridging | Standard public ST benchmark datasets | PCC, MSE, MAE | Beats prior SOTA (authors) | Retrieval needs a training-set database at inference |
| 7 | EGGN (EGNv2) [15] | 2024, Pattern Recognit | N + exemplars | GraphSAGE over window + exemplar graph | As EGN | PCC, MSE, MAE | Best overall ST PCC (0.28) in the Wang benchmark [32] | Same as EGN; complexity |
| 8 | BrST-Net [17] | 2023, Sci Rep | S | ResNet/Inception/EfficientNet/ViT + auxiliary net | ST-Net breast data | PCC | Improves on ST-Net, mainly through the backbone | Single dataset; backbone sweep, not a new idea |
| 9 | BLEEP [16] | 2023, NeurIPS | S | CLIP-style image (ResNet-50) and expression embedding; kNN imputation | 4 Visium liver slices (1 held out) | Mean PCC (marker genes, HEG, HVG) | About 2× ST-Net/HisToGene PCC on marker genes (0.217) | One tissue, one test slice; output is an average of references |
| 10 | THItoGene [18] | 2024 (online 2023), Brief Bioinform | S+N+W | Dynamic conv + capsule net + ViT + GAT | HER2+ ST, cSCC ST | PCC | SOTA on HER2+/cSCC (authors) | Heavy hybrid; little independent replication |
| 11 | iStar [19] | 2024, Nat Biotechnol | M (hierarchical) | Hierarchical image feature extraction + super-resolution predictor | Visium + histology, several tissues | Super-resolved expression accuracy | Near single-cell super-resolution; histology-only prediction | Mainly super-resolution within a slide, not cross-patient |
| 12 | TRIPLEX [20] | 2024, CVPR | M (spot, neighbour, global) | 3 encoders (ResNet-18 pathology-pretrained) + fusion | BC1 (HER2+), BC2 (ST-Net), SCC; external Visium | PCC (all genes, top genes), MSE, MAE; LOPO | Mean PCC 0.314/0.206/0.374 against ST-Net 0.194/0.116/0.274 | Over-smoothed outputs (flat variation) [24]; no large FM |
| 13 | mclSTExp [21] | 2024, Brief Bioinform | N (spots as tokens) | Transformer + DenseNet-121, contrastive | 2 breast, 1 cSCC | PCC (HVGs) | Beats prior methods (authors) | Same small legacy datasets |
| 14 | DeepPT [22] | 2024, Nat Cancer | B | Tile-based deep model (cancer-specific) | TCGA, 16 cohorts | PCC; response OR | Imputed expression predicts therapy response (OR 2.28) | Bulk; code not available at benchmark time [32] |
| 15 | SEQUOIA [23] | 2024, Nat Commun | B (+ loco-regional maps) | **UNI** features + linearized transformer | 7,584 tumours, 16 cancers | PCC per gene | FM features drive bulk transcriptome prediction; recurrence stratification | Bulk; spatial maps only loosely validated |
| 16 | Stem [24] | 2025, ICLR | S (conditional generative) | Diffusion conditioned on **UNI+CONCH** | Kidney Visium, HER2+, HEST PRAD, mouse brain | PCC-k, MSE, MAE, RVD | Regression gives flat, low-variance outputs; diffusion keeps heterogeneity | Small holdouts; generative sampling cost |
| 17 | STFlow [25] | 2025, ICML | W (local kNN attention) | Flow matching; frozen UNI/Gigapath spot features | HEST-Bench (10 tasks), STImage-Bench | PCC, top-50 HVG | 0.415 average PCC, against 0.344 for frozen UNI + head and 0.395 for TRIPLEX | Gains partly depend on the encoder; heavier than a probe |
| 18 | MERGE [26] | 2025, CVPR | W (hierarchical graph) | Spatial+morphological clustering GNN; SimCLR ResNet | Public ST datasets (see paper) | PCC, MSE, MAE | Long-range edges between similar regions help | No FM encoder; legacy datasets |
| 19 | Loki / OmiCLIP [27] | 2025, Nat Methods | S | Visual–omics CLIP FM (gene-sentence text) | 2.2 M patches, 1,007 samples, 32 organs | Multiple | Robust across 22-method comparison (authors) | Prediction is one of five tasks; top-gene text representation |
| 20 | GHIST [28] | 2025, Nat Methods | Single cell + neighbourhood | Multitask (cell type, neighbourhood, nucleus, expression) | Subcellular ST (Xenium) + H&E | PCC per gene, cell-type accuracy | Single-cell-resolution expression from H&E | Needs subcellular-ST training data; restricted to panel genes |
| 21 | STPath [29] **[preprint]** | 2025, bioRxiv | W (+ in-context) | Gigapath spot features + generative spatial transformer | HEST-1k + STImage-1K4M (983 slides) | PCC | About 34% above TRIPLEX (0.266 vs 0.198) | Preprint; large compute |
| 22 | PEKA [35] **[preprint]** | 2025, arXiv | S | PEFT of UNI/H-optimus-0 (block-affine + KD) | 4 HEST-derived sets, 206k tiles | PCC | All PEFT (incl. LoRA) beat frozen; PEKA best (≥5%) | Preprint; code withheld until review |
| 23 | MINT [36] **[preprint]** | 2026, arXiv | S | ViT fine-tune with ST token + DINO anchoring | 577 HEST samples | HEST-Bench PCC, EVA | Mean r = 0.440 on HEST-Bench | Trained on HEST, so leakage risk on HEST-Bench must be checked |

Note on the GHIST row: the over-smoothing critique comes from a third-party preprint (GC-MoE, arXiv 2606.02424) seen only in a search snippet. It is not cited here (see Unverified).

---

## 4 Benchmarking and assessment studies

1. **Wang et al., "Benchmarking the translational potential of spatial gene expression prediction from histology", Nat Commun 16:1544 (2025)** [32]. The earlier bioRxiv version by Chan, Wang et al. (2023) covered 6 methods.
   - *Scope.* 11 methods (HisToGene, DeepSpaCE, Hist2ST, EGNv1, EGNv2, DeepPT, ST-Net, TCGN, THItoGene, iStar, GeneCodeR). 5 SRT datasets (HER2+ ST, cSCC ST, Visium-HER2+, Visium-Hercep-Test2+, Visium-Kidney) with TCGA-BRCA as external validation. 28 metrics across prediction, generalisability, translational potential, usability and efficiency.
   - *Findings.* No single best method. **All methods averaged PCC < 0.25 on ST data.** EGNv2 was best overall on ST (PCC 0.28). DeepPT was strongest on Visium (Visium-Kidney HVG PCC 0.45). **Single-spot methods outperformed methods using neighbouring or whole-slide context.** The authors suggest neighbouring spots are not always strongly correlated and that global context adds noise. HVGs and SVGs were easier than all genes. Cross-subtype and cross-resolution transfer was weak. Survival C-indices came close to but rarely exceeded bulk RNA-seq, and only DeepSpaCE was significant under CV. No method had unit tests.
   - *Caveat.* The methods use their original encoders (ImageNet CNNs, small ViTs), so pathology FMs were not tested.
2. **HEST-1k / HEST-Benchmark (Jaume et al., NeurIPS 2024 Datasets & Benchmarks, Spotlight)** [30].
   - *Protocol.* Patch-level regression of the top 50 most variable genes from 112 × 112 µm patches (224 px at 20×). Patient-stratified k-fold CV. PCA (256) followed by ridge, or XGBoost. Metric is PCC.
   - *Tasks.* Nine cancer tasks in arXiv v2 (IDC, PRAD, PAAD, SKCM, COAD, READ, ccRCC, LUAD, LYMPH-IDC). STFlow and later users report a 10-task version (adding HCC and LUNG).
   - *Findings over 11 encoders.* H-Optimus-0 was best (avg PCC 0.415 with PCA+ridge), just ahead of UNI v1.5 (0.409). ImageNet ResNet-50 was worst. Performance scales with log encoder size (R = 0.81, p < 0.01) more than with pretraining data size (R = 0.48, p = 0.13).
   - *Relevance.* This is our evaluation protocol. It establishes frozen FM + linear probe as the reference baseline.
3. **STP-Bench (Chung et al., arXiv 2026)** [34] **[preprint]**, from the TRIPLEX authors with the Mahmood lab. It covers 21 methods, 6 cancer types, Visium and Xenium, and internal and external cohorts. It uses **a single, unified FM encoder wherever the architecture allows**. Doing this "substantially re-orders model rankings". The authors argue that "architectural innovations and image encoding have been conflated in previous evaluations". It also evaluates deconvolution, spatial domains, domain shift and data scaling.
4. **HESCAPE (Gindra et al., arXiv 2025)** [33] **[preprint]**. A benchmark of cross-modal contrastive pretraining (54 donors, 6 gene panels; 4 gene encoders × 5 image encoders). The gene encoder drives alignment. Contrastive pretraining helps mutation classification but **degrades direct expression prediction** compared with baseline image encoders. Batch effects are a key obstacle.
5. **STimage-1K4M (Chen et al., NeurIPS 2024 D&B)** [31]. A companion dataset of 1,149 slides and 4.29 M spots (ST, Visium, VisiumHD), with pathologist annotations for 71 slides. STFlow derives "STImage-Bench" from it.
6. **Re-evaluations inside method papers.**
   - TRIPLEX [20] re-ran baselines with patient-wise CV rather than the leave-one-section-out CV of the HisToGene and Hist2ST papers. Hist2ST and HisToGene fell sharply, for example Hist2ST mean PCC 0.004 on SCC.
   - Stem [24] shows PCC can reward collapsed predictions and introduces RVD.
   - STFlow [25] reports frozen FM + simple head baselines on HEST-Bench, which is the closest published analogue to our ridge probe.

---

## 5 Gaps relevant to this project

**G1. Encoder versus architecture is still poorly separated, which motivates frozen FM + ridge.** Most methods in Section 3 were introduced with weak encoders (ImageNet CNNs, ResNet-18), evaluated with their own splits, and compared against re-run baselines. Wang et al. found average PCC < 0.25 and no clear winner [32]. HEST found encoder scale explains much of the variance [30]. STP-Bench found that fixing the encoder re-orders rankings [34]. A **frozen pathology FM with a ridge probe under the official HEST-Benchmark protocol** is therefore the right baseline. It isolates representation quality, is cheap and reproducible, and is directly comparable to the published HEST numbers.

**G2. Whether spatial context helps is unresolved.** Context-heavy models (Hist2ST, THItoGene, TRIPLEX, MERGE, STFlow, STPath) claim gains. The largest independent benchmark found **single-spot models beat context models** [32]. STFlow's 18% gain over frozen FMs [25] mixes context with a new generative objective and training regime. **No study isolates the effect of context with everything else held fixed.** Our probe concatenates each spot's embedding with the mean embedding of its k nearest spots on the same frozen encoder and ridge head. That is a minimal, controlled ablation. Sweeping k, and comparing against random or shuffled neighbours, would show directly whether neighbourhood morphology adds information or only smooths noisy targets.

**G3. Fine-tuning has rarely been tested systematically on HEST-Benchmark.** PEKA [35] and MINT [36] (both preprints) and Tsang et al. [37] report gains from adapting FMs to expression, but none is peer-reviewed. MINT trains on HEST samples, and PEKA reports LoRA only as a comparison. HESCAPE shows that adding image–gene objectives can hurt direct expression regression [33]. An independent, patient-stratified **LoRA [40] vs frozen** comparison on the official HEST splits would fill a gap. It would also need to check leakage when HEST data were used for adaptation, and how gains vary by tissue and gene.

**G4. Gene-level and tissue-level heterogeneity.** Gains are uneven. SKCM is easy and READ/ccRCC are hard [30], and HVGs and SVGs are easier than sparse genes [32]. Reporting per-gene and per-task deltas, not only the average PCC, tests the biological claim of Section 2: are the improved genes composition markers?

**G5. Evaluation hygiene.** Use patient-stratified splits; LOO-section CV inflates results [20]. Report the variance of predictions as well as PCC, to guard against the over-smoothing Stem described [24]. Prefer the HEST official folds so results compare with the literature.

---

## 6 References

1. Ståhl PL, Salmén F, Vickovic S, et al. Visualization and analysis of gene expression in tissue sections by spatial transcriptomics. *Science* 353(6294):78–82 (2016). https://doi.org/10.1126/science.aaf2403
2. Janesick A, Shelansky R, Gottscho AD, Wagner F, et al. High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis. *Nat Commun* 14:8353 (2023). https://doi.org/10.1038/s41467-023-43458-x
3. Moses L, Pachter L. Museum of spatial transcriptomics. *Nat Methods* 19:534–546 (2022). https://doi.org/10.1038/s41592-022-01409-2
4. Smith KD, Prince DK, MacDonald JW, Bammler TK, Akilesh S. Challenges and opportunities for the clinical translation of spatial transcriptomics technologies. *Glomerular Dis* 4(1):49–63 (2024). https://doi.org/10.1159/000538344
5. Pentimalli TM, Karaiskos N, Rajewsky N. Challenges and opportunities in the clinical translation of high-resolution spatial transcriptomics. *Annu Rev Pathol* 20:405–432 (2025). https://doi.org/10.1146/annurev-pathmechdis-111523-023417
6. Coudray N, Ocampo PS, Sakellaropoulos T, et al. Classification and mutation prediction from non–small cell lung cancer histopathology images using deep learning. *Nat Med* 24(10):1559–1567 (2018). https://doi.org/10.1038/s41591-018-0177-5
7. Fu Y, Jung AW, Viñas Torne R, et al. Pan-cancer computational histopathology reveals mutations, tumor composition and prognosis. *Nat Cancer* 1(8):800–810 (2020). https://doi.org/10.1038/s43018-020-0085-8
8. Ash JT, Darnell G, Munro D, Engelhardt BE. Joint analysis of expression levels and histological images identifies genes associated with tissue morphology. *Nat Commun* 12:1609 (2021). https://doi.org/10.1038/s41467-021-21727-x
9. Schmauch B, Romagnoni A, Pronier E, et al. A deep learning model to predict RNA-Seq expression of tumours from whole slide images. *Nat Commun* 11:3877 (2020). https://doi.org/10.1038/s41467-020-17678-4
10. He B, Bergenstråhle L, Stenbeck L, et al. Integrating spatial gene expression and breast tumour morphology via deep learning. *Nat Biomed Eng* 4(8):827–834 (2020). https://doi.org/10.1038/s41551-020-0578-x
11. Pang M, Su K, Li M. Leveraging information in spatial transcriptomics to predict super-resolution gene expression from histology images in tumors. *bioRxiv* (2021). [preprint] https://doi.org/10.1101/2021.11.28.470212
12. Monjo T, Koido M, Nagasawa S, Suzuki Y, Kamatani Y. Efficient prediction of a spatial transcriptomics profile better characterizes breast cancer tissue sections without costly experimentation. *Sci Rep* 12:4133 (2022). https://doi.org/10.1038/s41598-022-07685-4
13. Zeng Y, Wei Z, Yu W, et al. Spatial transcriptomics prediction from histology jointly through Transformer and graph neural networks. *Brief Bioinform* 23(5):bbac297 (2022). https://doi.org/10.1093/bib/bbac297
14. Yang Y, Hossain MZ, Stone EA, Rahman S. Exemplar guided deep neural network for spatial transcriptomics analysis of gene expression prediction. *WACV* 2023, pp. 5028–5037 (IEEE). https://doi.org/10.1109/WACV56688.2023.00501 ; arXiv:2210.16721
15. Yang Y, Hossain MZ, Stone E, Rahman S. Spatial transcriptomics analysis of gene expression prediction using exemplar guided graph neural network. *Pattern Recognit* 145:109966 (2024). https://doi.org/10.1016/j.patcog.2023.109966
16. Xie R, Pang K, Chung SW, Perciani CT, MacParland SA, Wang B, Bader GD. Spatially resolved gene expression prediction from histology images via bi-modal contrastive learning. *NeurIPS* 36 (2023). arXiv:2306.01859. https://arxiv.org/abs/2306.01859
17. Rahaman MM, Millar EKA, Meijering E. Breast cancer histopathology image-based gene expression prediction using spatial transcriptomics data and deep learning. *Sci Rep* 13:13604 (2023). https://doi.org/10.1038/s41598-023-40219-0
18. Jia Y, Liu J, Chen L, Zhao T, Wang Y. THItoGene: a deep learning method for predicting spatial transcriptomics from histological images. *Brief Bioinform* 25(1):bbad464 (2024; online Dec 2023). https://doi.org/10.1093/bib/bbad464
19. Zhang D, Schroeder A, Yan H, et al. Inferring super-resolution tissue architecture by integrating spatial transcriptomics with histology. *Nat Biotechnol* 42(9):1372–1377 (2024). https://doi.org/10.1038/s41587-023-02019-9
20. Chung Y, Ha JH, Im KC, Lee JS. Accurate spatial gene expression prediction by integrating multi-resolution features. *CVPR* 2024, pp. 11591–11600. arXiv:2403.07592. https://arxiv.org/abs/2403.07592
21. Min W, Shi Z, Zhang J, Wan J, Wang C. Multimodal contrastive learning for spatial gene expression prediction using histology images. *Brief Bioinform* 25(6):bbae551 (2024). https://doi.org/10.1093/bib/bbae551
22. Hoang DT, Dinstag G, Shulman ED, et al. A deep-learning framework to predict cancer treatment response from histopathology images through imputed transcriptomics. *Nat Cancer* 5(9):1305–1317 (2024). https://doi.org/10.1038/s43018-024-00793-2
23. Pizurica M, Zheng Y, Carrillo-Perez F, et al. Digital profiling of gene expression from histology images with linearized attention. *Nat Commun* 15:9886 (2024). https://doi.org/10.1038/s41467-024-54182-5
24. Zhu S, Zhu Y, Tao M, Qiu P. Diffusion generative modeling for spatially resolved gene expression inference from histology images. *ICLR* 2025. arXiv:2501.15598. https://arxiv.org/abs/2501.15598
25. Huang T, Liu T, Babadi M, Jin W, Ying Z. Scalable generation of spatial transcriptomics from histology images via whole-slide flow matching. *ICML* 2025, PMLR 267:25550–25565. arXiv:2506.05361. https://proceedings.mlr.press/v267/huang25t.html
26. Ganguly A, Chatterjee D, Huang W, Zhang J, Yurovsky A, Johnson TS, Chen C. MERGE: Multi-faceted hierarchical graph-based GNN for gene expression prediction from whole slide histopathology images. *CVPR* 2025, pp. 15611–15620. arXiv:2412.02601. https://arxiv.org/abs/2412.02601
27. Chen W, Zhang P, Tran TN, et al. A visual–omics foundation model to bridge histopathology with spatial transcriptomics. *Nat Methods* 22(7):1568–1582 (2025). https://doi.org/10.1038/s41592-025-02707-1
28. Fu X, Cao Y, Bian B, et al. Spatial gene expression at single-cell resolution from histology using deep learning with GHIST. *Nat Methods* 22(9):1900–1910 (2025). https://doi.org/10.1038/s41592-025-02795-z
29. Huang T, Liu T, Babadi M, Ying R, Jin W. STPath: a generative foundation model for integrating spatial transcriptomics and whole slide images. *bioRxiv* (2025). [preprint] https://doi.org/10.1101/2025.04.19.649665
30. Jaume G, Doucet P, Song AH, et al. HEST-1k: a dataset for spatial transcriptomics and histology image analysis. *NeurIPS* 37, Datasets & Benchmarks Track (2024; Spotlight). arXiv:2406.16192. https://arxiv.org/abs/2406.16192 (proceedings DOI 10.52202/079017-1704 per mlanthology)
31. Chen J, Zhou M, Wu W, Zhang J, Li Y, Li D. STimage-1K4M: a histopathology image–gene expression dataset for spatial transcriptomics. *NeurIPS* 37, Datasets & Benchmarks Track (2024). arXiv:2406.06393. https://arxiv.org/abs/2406.06393
32. Wang C, Chan AS, Fu X, Ghazanfar S, Kim J, Patrick E, Yang JYH. Benchmarking the translational potential of spatial gene expression prediction from histology. *Nat Commun* 16:1544 (2025). https://doi.org/10.1038/s41467-025-56618-y (preprint: https://doi.org/10.1101/2023.12.12.571251)
33. Gindra RH, Palla G, Nguyen M, et al. A large-scale benchmark of cross-modal learning for histology and gene expression in spatial transcriptomics. *arXiv* 2508.01490 (2025). [preprint] https://arxiv.org/abs/2508.01490
34. Chung Y, Ha JH, Song AH, et al. STP-BENCH: a unified systematic benchmark for virtual spatial transcriptomics from histopathology images. *arXiv* 2609.05956 (2026). [preprint] https://arxiv.org/abs/2609.05956
35. Pan S, Chen J, Secrier M. Teaching pathology foundation models to accurately predict gene expression with parameter efficient knowledge transfer. *arXiv* 2504.07061 (2025). [preprint] https://arxiv.org/abs/2504.07061
36. Lee M, Kim J, Yun J, Yu S, Jang J. MINT: molecularly informed training with spatial transcriptomics supervision for pathology foundation models. *arXiv* 2603.07895 (2026). [preprint] https://arxiv.org/abs/2603.07895
37. Tsang AP, Liu E, Foo C, et al. Predicting single-cell spatial gene expression from H&E using pathology foundation models. *arXiv* 2611.13649 (2026; NeurIPS 2026 Workshop on AI at Scale for Clinical Impact). [preprint] https://arxiv.org/abs/2611.13649
38. Chen RJ, Ding T, Lu MY, et al. Towards a general-purpose foundation model for computational pathology (UNI). *Nat Med* 30(3):850–862 (2024). https://doi.org/10.1038/s41591-024-02857-3
39. Lu MY, Chen B, Williamson DFK, et al. A visual-language foundation model for computational pathology (CONCH). *Nat Med* 30(3):863–874 (2024). https://doi.org/10.1038/s41591-024-02856-4
40. Hu EJ, Shen Y, Wallis P, Allen-Zhu Z, Li Y, Wang S, Wang L, Chen W. LoRA: low-rank adaptation of large language models. *ICLR* 2022. arXiv:2106.09685. https://arxiv.org/abs/2106.09685

---

## Unverified

These items were searched for but could not be confirmed to the standard above. **Do not cite them** until they are checked.

- **"BriST"**, named in the task brief. No method of this name was found. The closest match is **BrST-Net** (Rahaman et al. 2023) [17], which is cited. If BriST is a different 2025–2026 method, its source is needed.
- **TCGN and GeneCodeR**, two of the 11 methods in Wang et al. [32]. They are named only because the benchmark names them. Their primary papers were not looked up.
- **GC-MoE (arXiv 2606.02424)**, which criticises GHIST for over-smoothing across cell types. It was seen only in a search snippet, and the abstract was not opened.
- **SEAL (arXiv 2602.14177)**, a vision–omics fine-tuning method, and **"Robustifying pathology foundation models via fine-tuning" (arXiv 2607.22861)**. Both were seen only as search snippets.
- **Visium specifics** (55 µm spots, 100 µm centre-to-centre) come from secondary search summaries, not a 10x technical document. Xenium panel sizes are not stated for the same reason.
- **ST-Net patch size (224 × 224 px)** was not confirmed, so it is not stated.
- **HEST task count.** arXiv v2 lists 9 tasks, while STFlow and later work use 10 (adding HCC and LUNG). Check the current HEST GitHub release before writing the methods section.
- **STPath venue.** It is cited as a bioRxiv preprint. Any later journal version was not checked.
