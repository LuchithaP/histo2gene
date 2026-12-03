# B. Pathology foundation models and benchmarks

*Literature note for **histo2gene**: predicting spatial gene expression from H&E with pathology foundation models (FMs), evaluated on HEST-Benchmark.*
*Compiled 2026-12-03. Every numbered reference was checked against Crossref, PubMed, the arXiv API or the publisher/model-card page; model facts give the source in the table. BibTeX: `docs/literature/B_refs.bib` (keys given as `[n] key`).*

---

## Summary

- **Domain-specific self-supervised pretraining beats ImageNet transfer for histology.** This holds across SSL families (contrastive, DINO-style self-distillation, masked image modelling) [10, 12, 13, 14]. On HEST-Benchmark the ImageNet ResNet50 baseline has the lowest score of all 26 leaderboard entries (mean Pearson 0.325), and every pathology FM beats it [34, 35].
- **The field has settled on one recipe: DINOv2 (self-distillation + iBOT masked-token loss + KoLeo) on ViT-L/H/g backbones.** Five of the project's seven FMs use DINOv2 or a recipe derived from it: UNI, UNI2-h, Phikon-v2 and Virchow2 explicitly [15, 16, 17, 21], and H-optimus-0 says its recipe is "based on" iBOT/DINOv2 [18]. H-optimus-1 does not disclose its recipe [19], and Phikon uses iBOT [14]. Differences between models now come mostly from data (size, diversity, stains, magnifications) and model size, not from the SSL objective.
- **Whether scale helps depends on the task.** HEST reports a log-linear relationship between parameter count and mean Pearson (R = 0.81, P < 0.01). The relationship with the number of pretraining tiles is weaker and not significant (R = 0.48, P = 0.13) [34]. Slide-level clinical benchmarks find weak or no scaling: Campanella et al. report Pearson 0.055–0.091 between model size and AUC and no evidence that more pretraining data helps [47]. Neidlinger et al. conclude that data diversity outweighs data volume [46]. Midnight-12k (12k TCGA slides) matches models trained on 100–250× more slides [26].
- **HEST-Benchmark is the standard for this task.** It has 9 cancer tasks (Visium and Xenium), patient-stratified folds, the top-50 highly variable genes, and a fixed frozen-embedding probe (PCA-256 + Ridge, Pearson). The project's protocol copies it exactly, so the project's numbers can be checked directly against a public leaderboard with 26 encoders (dated 03.04.26) [34, 35]. Its main weaknesses are few patients per task (2–4 for 7 of 9 tasks), mixed technologies, a single fixed probe and no robustness axis.
- **On the current leaderboard, the project's 8 encoders rank H-optimus-1 (0.423) > H-optimus-0 (0.415) ≈ UNI2-h (0.414) > Virchow2 (0.403) > UNI (0.387) > Phikon-v2 (0.375) > Phikon (0.366) > ResNet50 (0.325)** [35]. Within this set, score tracks log(params) almost perfectly (our calculation: Pearson r = 0.97, n = 8). Size is confounded with data and recipe, though, and the wider leaderboard has clear counter-examples (H0-mini, 86M params, 0.396 > UNI, 300M; Virchow > Virchow2).
- **All current FMs encode the medical centre / staining / scanner, and some much more than others.** Across 20 FMs, PathoROB robustness indices range from 0.463 to 0.877. Virchow2, Atlas, H-optimus-0 and CONCH are the most robust; Phikon, Phikon-v2 and CTransPath are among the least [51, 52]. In spatial transcriptomics, batch effects are named as a key obstacle to histology–expression alignment [40]. A 2026 robustness fine-tuning study reports gains on HEST as well [53].
- **Frozen FM embeddings with a linear probe recover only a moderate amount of spatially resolved expression.** Mean Pearson is about 0.42 at best across tasks, with some tasks below 0.25 (READ, ccRCC, LYMPH_IDC). Fine-tuning with spatial-transcriptomics supervision raises HEST-Bench to about 0.44 [55]. Single-cell resolution is much harder (linear-probe correlation falls from 0.375 to 0.065) [57].

---

## 1. Self-supervised learning in histopathology

### 1.1 SSL families used by pathology FMs

| Family | Key idea | Canonical paper | Pathology FMs built on it |
|---|---|---|---|
| Contrastive (instance discrimination) | Pull two augmented views of the same image together and push other images apart (InfoNCE) | SimCLR [5] | Ciga et al. SimCLR on 57 histology datasets [11]; CTransPath (SRCL, which mines extra semantically related positives) [13] |
| Self-distillation without labels | A student matches an EMA teacher's output distribution over multi-crop views. No negatives are needed. | DINO [1] | Chen & Krishnan, ViT-DINO on histology [12]; kaiko ViT-S/B [25] |
| Masked image modelling (MIM) | Predict masked patches, either pixels (MAE [4]) or online-tokenizer targets (iBOT [3]) | MAE [4], iBOT [3] | Phikon (iBOT) [14]; Prov-GigaPath slide encoder (MAE-style; per repo acknowledgements) [22] |
| DINOv2 = DINO + iBOT + KoLeo + curated data | Image-level self-distillation plus patch-level masked-token loss and a KoLeo uniformity regulariser, scaled to ViT-g | DINOv2 [2] | UNI, UNI2-h [16, 17]; Phikon-v2 [15]; Virchow, Virchow2 [20, 21]; Prov-GigaPath tile encoder [22]; Hibou [24]; Midnight [26]; Atlas [28]; PLUTO-4 [33]; H-optimus-0 ("based on" iBOT/DINOv2) [18] |
| Vision–language contrastive / captioning | Align image and caption embeddings (CoCa) | — | CONCH [23] |
| Distillation from FMs | A student learns from one or more teacher FMs | — | GPFM (multi-expert: UNI, CONCH, Phikon) [27]; H0-mini (from H-optimus-0) [29] |
| Hybrid JEPA + DINO | Latent-prediction (JEPA) stage plus DINO stage | — | GenBio-PathFM ("JEDI") [30, 31] |

Pathology-specific changes to DINOv2 that recur in the literature:
- **Virchow2:** replaces KoLeo with a kernel-density estimator and uses "extended-context translation" instead of crop-and-resize, which preserves cell scale [21].
- **Midnight:** adds KDE regularisation, online patching, HED colour augmentation, tile filtering and high-resolution post-training [26].
- **Registers:** ViTs with extra register tokens [7] are used by UNI2-h (8 registers), Virchow2 (4) and H-optimus-0 (4) (model cards).

### 1.2 Why domain-specific pretraining beats ImageNet

- **Kang et al. (CVPR 2023)** ran the largest controlled comparison of four SSL methods on pathology data at the time. Large-scale, domain-aligned pretraining "consistently out-performs ImageNet pre-training" under linear, fine-tuning and low-label evaluation. They also proposed pathology-specific augmentations [10].
- **Ciga et al.** pretrained SimCLR on 57 unlabelled histology datasets. Linear classifiers on these features beat ImageNet-pretrained networks by more than 28% F1 on average. Both more images and more diverse (multi-organ, multi-stain) data helped [11]. CTransPath reports that its SRCL features are "more robust and transferable than other SSL methods and ImageNet pretraining" [13].
- **Filiot et al. (Phikon):** in-domain iBOT pretraining outperforms both ImageNet pretraining and MoCo v2 [14].
- **Chen & Krishnan:** DINO-pretrained ViTs learn data-efficient, interpretable histology features, with different attention heads picking out different morphological phenotypes [12].
- **Direct evidence for our task:** on HEST-Benchmark the ImageNet ResNet50 (CLAM-style, truncated after layer3 [9]) is last on every average, at 0.326 in the paper [34] and 0.3252 on the 2026 leaderboard [35]. Even the weakest histology FM (CTransPath, 0.347) beats it.

### 1.3 Scaling: evidence for and against

| Evidence | Finding | Ref |
|---|---|---|
| HEST-Benchmark (11 FMs, 2024) | Performance follows a log scaling law with parameter count (R = 0.81, P < 0.01). Correlation with number of pretraining patches is R = 0.48, P = 0.13 (n.s.) | [34] |
| Phikon-v2 (14 extractors, 8 slide-level tasks) | DINOv2 handles joint model + data scaling better than iBOT. Differences among top models are mostly **not statistically significant**. A 13× smaller in-house model beat larger FMs on MSI prediction | [15] |
| Virchow2 / Virchow2G (632M / 1.9B) | Data diversity and domain-specific methods can beat pure parameter scaling. The best results combine domain-specific methods, data scale and model scale | [21] |
| Campanella et al. (22 clinical tasks, 3 centres) | "Performance does not scale with model size and dataset size as clearly as in other domains". Size–AUC Pearson is 0.055 (detection) and 0.091 (biomarkers). "No evidence that larger pretraining datasets are correlated with better performance" | [47] |
| Neidlinger et al. (19 FMs, 13 cohorts) | "Data diversity outweighs data volume" | [46] |
| kaiko (TCGA only) | Gains from ViT-S to ViT-L were limited on TCGA. A 30% WSI subset was nearly as good as the full set. No clear benefit of DINOv2 over DINO on TCGA | [25] |
| Midnight | Midnight-12k (TCGA, 12k WSIs) "outperforms most existing FMs and, on average, matches Virchow2" | [26] |
| Atlas | Best average on 21 public benchmarks while being "neither the largest model by parameter count nor by training dataset size" | [28] |
| H0-mini | An 86M ViT-B distilled from H-optimus-0 reaches 3rd place on HEST (at the time) and shows better robustness | [29] |
| Nanopath | Some 22M-parameter models beat 1.1B models on a subset of tasks | [49] |

**Implication for the project:** HEST is the benchmark where the size–performance correlation is *strongest* [34]. The project should therefore test whether that correlation survives once data scale and recipe are accounted for (see §3.5), and should not assume it.

---

## 2. Encoders

### 2.1 Encoder table

Abbreviations: **PT** = pretraining. **CLS⊕mean** = class token concatenated with mean patch token. Data counts are as stated by the source. "Gated" = Hugging Face access request with terms (usually institutional e-mail).

**Encoders used in this project**

| Model | Developer | Year · venue | Architecture · params | PT data | SSL | Embedding dim | Licence / access | Sources |
|---|---|---|---|---|---|---|---|---|
| ResNet50-trunc (baseline) | He et al. (arch.); CLAM-style truncation by Lu et al. | 2015 arXiv [8]; CLAM Nat. Biomed. Eng. 2021 [9] | ResNet50 conv1→layer3. **8.54M params** (full ResNet50: 25.6M) | ImageNet-1k (supervised) | Supervised | **1024** (layer3 channels, global average pool) | Open weights (timm / torchvision) | Params and dim computed locally with torchvision/timm. HEST's `resnet50` = timm `features_only, out_indices=[3]` = layer3 (Trident source code) |
| Phikon | Owkin | 2023 · medRxiv [14] | ViT-B/16 · 85.8M | ~40M tiles from TCGA, 16 cancer types | iBOT | 768 (CLS) | Owkin non-commercial; not gated | HF `owkin/phikon`; GitHub `owkin/HistoSSLscaling` |
| Phikon-v2 | Owkin | 2024 · arXiv [15] | ViT-L/16 · ~0.3B | PANCAN-XL: 456M tiles (20×) from ~60k WSIs. >100 public cohorts (TCGA 29,502; GTEx 13,302; CPTAC 6,193 WSIs; …), >30 cancer sites | DINOv2 | 1024 | Owkin non-commercial; not gated | HF `owkin/phikon-v2`; [15] |
| UNI | Mahmood Lab (MGB/Harvard) | 2024 · Nat. Med. [16] | ViT-L/16 · 0.3B | Mass-100K: 100,130,900 images from 100,402 H&E WSIs (MGH, BWH, GTEx), 20 tissue types | DINOv2 | 1024 | CC-BY-NC-ND 4.0; gated | HF `MahmoodLab/UNI`; [16] |
| UNI2-h | Mahmood Lab | Jan 2025 · model card only [17] | ViT-H/14, 8 registers, SwiGLU · ~681M | >200M tiles from >350k WSIs (card also says ">300k"), H&E + IHC, MGB | DINOv2 | 1536 | CC-BY-NC-ND 4.0; gated | HF `MahmoodLab/UNI2-h`; GitHub `mahmoodlab/UNI` |
| H-optimus-0 | Bioptimus | 2024 · software release [18] | ViT-g/14, 4 registers, 40 blocks · 1.1B | >500k H&E WSIs (proprietary), "several hundred million" tiles; ≤3 slides/patient | "based on" iBOT and DINOv2 | 1536 | Apache-2.0; HF access-request (agree to terms) | HF `bioptimus/H-optimus-0`; GitHub `bioptimus/releases` |
| H-optimus-1 | Bioptimus | 2026 · AACR abstract, Cancer Res. 86(8 Suppl) LB174 [19] | ViT · ~1.1B | >1M slides, >800k patients, "billions" of tiles (proprietary) | Self-supervised (method not named on card) | 1536 | CC-BY-NC-ND 4.0; gated; no distilled derivatives | HF `bioptimus/H-optimus-1`; [19] |
| Virchow2 | Paige + Microsoft Research | 2024 · arXiv [21] | ViT-H/14, 4 registers, SwiGLU · 632M | 3.1M WSIs (MSKCC), mixed magnification 5×/10×/20×/40×, diverse stains | DINOv2 modified (KDE regulariser, extended-context translation) | 1280 per token; recommended **2560** (CLS⊕mean) | CC-BY-NC-ND 4.0; gated | HF `paige-ai/Virchow2`; [21] |

**Other notable encoders (for context and discussion)**

| Model | Developer | Year · venue | Architecture · params | PT data | SSL | Emb. dim | Licence / access | Sources |
|---|---|---|---|---|---|---|---|---|
| CTransPath | Sichuan Univ. / Tencent AI Lab | 2022 · Med. Image Anal. [13] | CNN + multi-scale Swin hybrid · *params unverified* | TCGA + PAIP patches (README gives ~2.7M sampled and a later ~15M figure) | SRCL (semantically relevant contrastive) | *unverified* | GPL-3.0, "non-commercial academic"; Google Drive weights | [13]; GitHub `Xiyue-Wang/TransPath` |
| Prov-GigaPath | Microsoft + Providence | 2024 · Nature [22] | Tile: ViT-g · 1.1B (per [15]); slide: LongNet (12 layers, 768-d) | 1.3B tiles (256²) from 171,189 WSIs, >30k patients, 31 tissue types, 28 cancer centres | Tile: DINOv2; slide: MAE (repo acknowledgements) | 1536 (tile) | Apache-2.0; HF terms + token; research only | [22]; GitHub `prov-gigapath/prov-gigapath` |
| CONCH | Mahmood Lab | 2024 · Nat. Med. [23] | ViT-B/16 image encoder · ~90M | 1.17M image–caption pairs (PMC-OA + internal); no TCGA/PAIP/GTEx | Vision–language (CoCa: contrastive + captioning) | *unverified* | CC-BY-NC-ND 4.0; gated | HF `MahmoodLab/CONCH`; [23] |
| Virchow | Paige + Microsoft | 2024 · Nat. Med. [20] | ViT-H/14 · 632M | 1.5M WSIs (MSKCC), 20× | DINOv2 | 2560 (CLS⊕mean) | Apache-2.0 + additional terms; gated | HF `paige-ai/Virchow`; [20] |
| Hibou-B / Hibou-L | HistAI | 2024 · arXiv [24] | ViT (DINOv2 impl. with registers) · Hibou-L ~0.3B | >1M WSIs (proprietary), diverse tissues and stains; 1.2B images (card) | DINOv2 | *not stated* | Apache-2.0; HF access-request | [24]; HF `histai/hibou-L` |
| kaiko ViT-S/B/L | kaiko.ai | 2024 · arXiv [25] | ViT-S/16, S/8, B/16, B/8, L/14 | ~29k TCGA WSIs, 32 cancer types, 5×–40× | DINO (S, B); DINOv2 (L) | 384 (ViT-S/16) | torch.hub | [25]; GitHub `kaiko-ai/towards_large_pathology_fms` |
| Midnight (12k / 92k / 92k-392) | kaiko.ai | 2025 · arXiv [26] | ViT-g/14 (from `dinov2-giant`) · ~1B | 12k TCGA WSIs; 92k = TCGA + NKI-80k (proprietary) | Modified DINOv2 + high-resolution post-training | CLS⊕mean (dim not stated) | Midnight-12k MIT; 92k restricted | [26]; HF `kaiko-ai/midnight` |
| GPFM | HKUST et al. | 2025 · Nat. Biomed. Eng. [27] | *backbone unverified* | 190M images from ~72k public WSIs, 34 tissue types | Unified knowledge distillation (experts: UNI, CONCH, Phikon) + self-distillation | 1024 | GitHub release + HF `majiabo/GPFM` | [27]; GitHub `birkhoffkiki/GPFM` |
| Atlas | Aignostics + Mayo Clinic + Charité | 2025 · arXiv [28] | ViT-H/14 · 632M | 1.2M WSIs, ~490k cases; 520M tiles sampled; >70 tissues, >100 stains, 7 scanners, 0.25–2 µm/px | RudolfV (DINOv2-based) | *not stated* | *Weights availability not stated* | [28] |
| H0-mini | Bioptimus (+ Owkin co-authors) | 2025 · arXiv [29] | ViT-B/14 · 85.7M, distilled from H-optimus-0 | PanCancer40M: ~43M tiles, 6,093 TCGA WSIs | DINOv2-style distillation | 768 (CLS); 1536 CLS⊕mean | CC-BY-NC-ND 4.0; gated | [29]; HF `bioptimus/H0-mini` |
| GenBio-PathFM | GenBio AI | 2026 · bioRxiv [30] | 1.1B | Public data only, curated for morphological diversity (counts not on card) | "JEDI" = JEPA + DINO, two stages | 4608 | GenBio AI Community Licence; no gate mentioned | [30, 31] |
| OpenMidnight 1.1 | Grandhi et al. | 2026 · arXiv [32] | DINOv2-initialised Midnight replication | ~12k TCGA WSIs; ~320 H100 GPU-h | DINOv2 | — | Code, pipeline and weights released (HEST config: "request the weights") | [32]; HEST `bench_config.yaml` |
| PLUTO-4S / 4G | PathAI | 2025 · arXiv [33] | 4S: FlexiViT + 2D-RoPE; 4G: frontier-scale ViT | 551,164 WSIs, 137,144 patients, >50 institutions, >100 stains | DINOv2-derived | — | *Not verified* | [33] |

### 2.2 Per-model notes for the project's encoders

- **ResNet50-trunc.** This is the de-facto CLAM baseline [9]. HEST's `resnet50` encoder is the same truncation: timm `features_only=True, out_indices=[3]` = `layer3`, 1024 channels, then average pooling (Trident source). So the project's baseline is directly comparable to the leaderboard row (0.3252).
- **Phikon.** The only MIM-only (iBOT) and ViT-B model in the set. It is the smallest FM and is trained on TCGA only. It is the natural "small/public-data" anchor for the scaling analysis. PathoROB ranks it among the least robust models, and it gains most from robustification [52].
- **Phikon-v2.** Same lab, same public-data philosophy, but ViT-L and DINOv2 on ~60k public WSIs [15]. Comparing Phikon with Phikon-v2 isolates size, data and recipe while keeping the developer and public-only data constant. It is also among the least robust models [52]. On HEST it gains only about 0.009 over Phikon (0.3747 vs 0.3660) [35].
- **UNI → UNI2-h.** Same lab and same recipe (DINOv2). Data goes from 100k to >300–350k WSIs (adding IHC) and the model from ViT-L to ViT-H+registers. This gives a +0.027 HEST gain (0.3873 → 0.4141) [35]. It is the cleanest "same recipe, more data + bigger model" pair in the project.
- **H-optimus-0 → H-optimus-1.** Same developer. The model stays at ViT-g ~1.1B while data grows from >500k to >1M slides. HEST improves by +0.008 (0.4150 → 0.4229) [35]. This is an approximate "data-only" scaling pair, since architecture is constant per the cards. H-optimus-1 is described only in a model card and a conference abstract [19], so its recipe is less transparent.
- **Virchow2.** It has the largest data scale (3.1M WSIs) and the most explicit pathology-specific SSL changes (mixed magnification, KDE, no crop-resize) [21]. It is the most robust model in both robustness studies (RI 1.2, the only one above 1 [51]; Pareto-optimal in PathoROB [52]). On HEST it is *below* Virchow v1 (0.4034 vs 0.4061) [35], which illustrates that robustness and HEST accuracy are not the same axis. The recommended embedding is the 2560-d CLS⊕mean; PCA-256 makes dimensionality comparable across models.

---

## 3. HEST-1k and HEST-Benchmark

### 3.1 HEST-1k dataset
Jaume et al., NeurIPS 2024 Datasets & Benchmarks (spotlight) [34]:
- **Scale:** 1,229 spatial-transcriptomics profiles, each paired with an H&E WSI and metadata. They come from 153 public and internal cohorts and cover 26 organs, 2 species (human, mouse) and 367 cancer samples from 25 cancer types.
- **Derived data:** 2.1M expression–morphology pairs and >76M segmented nuclei.
- **Technologies:** ST, Visium, Visium HD and Xenium.
- **Software:** HEST-Library (Python) for reading and aligning the data.

### 3.2 HEST-Benchmark design
Sources: paper Table A11 and App. C [34], repository [35], benchmark code (`src/hest/bench/benchmark.py`, `trainer.py`, accessed 2026-12-03).

| Task (leaderboard name) | Organ | Oncotree | Technology | Patients | Samples |
|---|---|---|---|---|---|
| IDC | Breast | IDC | Xenium | 4 | 4 |
| PRAD | Prostate | PRAD | Visium | 2 | 23 |
| PAAD | Pancreas | PAAD | Xenium | 3 | 3 |
| SKCM | Skin | SKCM | Xenium | 2 | 2 |
| COAD | Colon | COAD | Xenium (added 30.08.24, "4 Xenium samples") | 2 | 4 |
| READ | Rectum | READ | Visium | 2 | 4 |
| CCRCC | Kidney | ccRCC | Visium | 24 | 24 |
| LUNG | Lung | LUAD | Xenium | 2 | 2 |
| LYMPH_IDC | Axillary lymph node | IDC | Visium | 4 | 4 |

Notes on the table:
- The paper's text calls COAD Visium, but Table A11 and the repo changelog say Xenium.
- Xenium expression is pooled into pseudo-spots matching the patch.

Protocol:
- **Input:** 112 × 112 µm patches, i.e. 224 × 224 px at 0.5 µm/px (20×), centred on each spot.
- **Targets:** the 50 genes with the highest normalised variance across all samples in the task. Genes with non-zero counts in fewer than 10% of spots are excluded first. Targets are log1p-normalised.
- **Splits:** patient-stratified k-fold with k = number of patients (leave-one-patient-out). ccRCC uses k/2 = 12 folds.
- **Probe:** `StandardScaler → PCA(256) → Ridge`. In the code, Ridge uses `alpha = 100 / (M·C)` with M = 256 (post-PCA dimension) and C = 50, so α ≈ 0.0078, with `solver='lsqr'` and `fit_intercept=False`.
  - PCA is there because "ridge regression can penalize models with larger embedding dimensions" [35].
  - The paper also reports Ridge without PCA and XGBoost (100 trees, depth 3) [34].
- **Metric:** Pearson r between predicted and measured expression per gene, averaged over the 50 genes. Reported as mean ± s.d. across folds per task, and as the mean across the 9 tasks.

> **Project alignment.** The project's StandardScaler → PCA(256) → Ridge with patient/sample-level folds and mean Pearson over 50 HVGs copies this protocol. Two code details are easy to miss and should be matched or deliberately documented: the **fixed α = 100/(M·C)** (no CV over α) and **`fit_intercept=False`**. The intercept choice does not affect Pearson, but it does affect MSE.

### 3.3 Published findings
- **Paper (2024):**
  - H-optimus-0 was best under both PCA+Ridge (0.4146) and XGBoost.
  - ResNet50 (ImageNet) was worst (0.326).
  - The spread among domain-specific models was 7.0% (PCA+Ridge) and 4.8% (XGBoost).
  - Performance scaled log-linearly with parameter count (R = 0.81, P < 0.01). The relationship with the number of pretraining patches was moderate and not significant (R = 0.48, P = 0.13).
  - Task difficulty varied widely: SKCM was highest (0.64 for H-optimus-0) and READ lowest (0.23). READ and ccRCC were consistently low. The authors suggest morphology may reflect expression less in these cancers, or that the cohorts are noisier [34].
- **Leaderboard (03.04.26, 26 entries)** [35]:
  - Top: H-optimus-1 0.4229, GenBio-PathFM 0.4197, H-optimus-0 0.4150, UNI2-h 0.4141, Virchow 0.4061, Virchow2 0.4034.
  - Bottom: CTransPath 0.3468, MUSK 0.3467, ResNet50 0.3252.
  - The top six are within 0.02 of each other. This is similar to the fold-level standard deviations the paper reports, so rank differences among them should be backed by paired tests.

Project encoders on the leaderboard [35]:

| Encoder | Avg | IDC | PRAD | PAAD | SKCM | COAD | READ | CCRCC | LUNG | LYMPH_IDC |
|---|---|---|---|---|---|---|---|---|---|---|
| H-optimus-1 | 0.4229 | 0.6024 | 0.3781 | 0.4964 | 0.6589 | 0.3195 | 0.2421 | 0.2533 | 0.5779 | 0.2774 |
| H-optimus-0 | 0.4150 | 0.5976 | 0.3848 | 0.4911 | 0.6454 | 0.3086 | 0.2216 | 0.2676 | 0.5590 | 0.2591 |
| UNI2-h | 0.4141 | 0.5898 | 0.3569 | 0.5001 | 0.6606 | 0.3015 | 0.2223 | 0.2640 | 0.5587 | 0.2727 |
| Virchow2 | 0.4034 | 0.5971 | 0.3529 | 0.4779 | 0.6402 | 0.2581 | 0.2074 | 0.2719 | 0.5685 | 0.2568 |
| UNI | 0.3873 | 0.5890 | 0.2943 | 0.4807 | 0.6346 | 0.2614 | 0.1836 | 0.2400 | 0.5464 | 0.2559 |
| Phikon-v2 | 0.3747 | 0.5408 | 0.3545 | 0.4455 | 0.5554 | 0.2500 | 0.1749 | 0.2659 | 0.5419 | 0.2437 |
| Phikon | 0.3660 | 0.5327 | 0.3420 | 0.4425 | 0.5355 | 0.2623 | 0.1532 | 0.2423 | 0.5466 | 0.2373 |
| ResNet50 (IN) | 0.3252 | 0.4739 | 0.3044 | 0.3880 | 0.4821 | 0.2500 | 0.0783 | 0.2252 | 0.4949 | 0.2305 |

These rows are the **reference targets** for reproducing the leaderboard: the project's own runs should land within fold noise of these values.

### 3.4 Strengths (why it is a sound choice)
1. **Task match.** It is the only widely adopted benchmark that measures exactly the project's question: patch-level expression regression from frozen FM embeddings. It is used as a standard axis by model developers (UNI2-h, H0-mini, Midnight, GenBio-PathFM, MINT [17, 29, 30, 55]) and by later benchmarks (THUNDER-style and robustness studies [49, 53]).
2. **Controlled probe.** A fixed, low-capacity, deterministic probe (PCA-256 + Ridge with fixed α) isolates representation quality and removes hyper-parameter tuning as a confounder. PCA also removes the bias from different embedding dimensions (768 → 4608).
3. **Patient-level splits.** These prevent within-patient leakage, i.e. neighbouring, highly correlated spots from the same patient appearing in both train and test.
4. **Diversity.** Nine organs, two technologies (Visium spot-level and Xenium pooled to pseudo-spots), and both easy (SKCM, IDC) and hard (READ, ccRCC) tasks.
5. **Reproducibility.** The code, splits, gene lists and patches are on Hugging Face, and there is a public leaderboard of 26 models.

### 3.5 Limitations (to discuss in the thesis)
1. **Few patients.** Seven of nine tasks have 2–4 patients, so each fold is one patient. Fold variance is large, and per-task rankings are fragile. Use paired, per-fold comparisons and report confidence intervals or Wilcoxon/permutation tests, not just averages.
2. **Gene selection probably favours easy targets** (our reasoning, not a published result). The top-50 highly variable genes are likely to be dominated by high-abundance genes tied to tissue composition (e.g. stroma vs epithelium vs immune). A model can score well by recognising tissue type without capturing finer molecular states. STP-Bench explicitly goes beyond HVG averages for this reason [41].
3. **Technology heterogeneity.** Visium (55 µm spots, whole transcriptome, dropout) and Xenium (targeted panels, subcellular) targets are not directly comparable. SpaRED identifies gene-capture dropout in Visium as corrupting the targets, and shows that completing the data (SpaCKLE) improves results for all eight prediction models it evaluates [37, 38].
4. **A single probe.** A linear probe under-states encoders whose information is non-linearly encoded. HEST's XGBoost results only partly address this [34]. Fine-tuning changes the ranking: MINT reaches 0.440 [55], and SEAL also reports gains [54].
5. **No robustness or batch axis.** HEST does not quantify site, stain or scanner effects; the authors say batch effects "can be significant" and are not quantified [34]. Robustness has to be studied separately (§5).
6. **Possible pretraining overlap.** HEST is built from public datasets (10x Genomics, NCBI/GEO, Zenodo, …) [34]. FMs trained on "public data" or on large proprietary archives could have seen some of the same tissue. This is not documented for any model (see Unverified).
7. **Confounded scaling claim.** The R = 0.81 correlation with parameter count is over 11 models in which size co-varies with data scale, data diversity, recipe and developer. The project's within-set correlation (below) has the same confound.

> **Derived calculation (ours, not published):** on the 03.04.26 leaderboard, mean Pearson vs log10(params) for the project's 8 encoders gives Pearson r = 0.97 (P < 10⁻⁴) and Spearman ρ = 0.99. For the 7 FMs only, r = 0.94 (P = 0.001). Params used: 8.5M, 86M, 0.3B, 0.3B, 632M, 681M, 1.1B, 1.1B. Counter-examples elsewhere on the same leaderboard: H0-mini (86M) 0.396 > UNI (0.3B) 0.387 and Prov-GigaPath (1.1B) 0.388; Virchow 0.406 > Virchow2 0.403 (same size, 2× data); Midnight-12k (~1B, 12k slides) 0.395 ≈ H0-mini.

---

## 4. Other benchmarks and datasets

### 4.1 Spatial-transcriptomics prediction benchmarks / datasets

| Resource | Venue | Content | Relevance / differences vs HEST |
|---|---|---|---|
| **STimage-1K4M** | NeurIPS 2024 D&B [36] | 1,149 ST images; 4,293,195 sub-tile–expression pairs, each with 15k–30k genes | Large pretraining/alignment corpus rather than a fixed benchmark; a candidate external test set |
| **SpaRED + SpaCKLE** | MICCAI 2024 [37]; Med. Image Anal. 2025 [38] | 26 curated public Visium datasets; transformer-based completion of dropout (SpaCKLE, >82.5% lower MSE); benchmark of 8 prediction models on raw vs completed data | Shows that target noise and dropout change results; an alternative Visium-only benchmark |
| **Wang et al.** | Nat. Commun. 2025 [39] | 11 ST-prediction methods reproduced on 5 SRT datasets plus external validation on TCGA. Metrics cover accuracy, generalisability, translational potential, usability and compute | Method-level (end-to-end models), not FM-level. Useful for arguing that metrics beyond Pearson matter |
| **HESCAPE** | ICCV Workshops 2025 [40] | Xenium, 6 gene panels, 54 donors (~620k pairs in v2). Benchmarks image + gene encoders under contrastive pretraining | Contrastive alignment *degrades* direct expression prediction compared with baselines. Identifies **batch effects** as the key obstacle |
| **STP-Bench** | arXiv 2026 [41] | 6 cancer types, Visium + Xenium, ≥15 slides and >30k spots per training set; 21 approaches using a unified FM encoder; gene-set recoverability, deconvolution, domain shift | More slides per task than HEST; addresses HEST limitations 1–2 |
| **BioScore** | arXiv 2026 [42] | Label-free score: how well sparse-autoencoder features of an encoder follow 52 marker-defined cell identities in ST | All 8 pathology FMs score above all 3 natural-image models (0.299–0.371 vs 0.214–0.232). It ranks encoders the same way a supervised probe does |

### 4.2 General pathology-FM benchmarks

| Benchmark | Venue | Scope | Key findings relevant here |
|---|---|---|---|
| **eva** (kaiko.ai) | MIDL 2024 [43] (framework introduced in [25]) | Open framework; frozen embeddings + linear head; patch and slide classification, segmentation; multi-run statistics | Used as the "general pathology" axis by H0-mini [29] and MINT [55] |
| **Patho-Bench** (+ Trident) | arXiv 2025 [44] | 95 slide-level tasks / 33 public datasets with canonical splits; linear probe, Cox, retrieval, fine-tuning | Slide-level, so complementary to HEST. Trident is also the encoder zoo HEST now uses |
| **THUNDER** | NeurIPS 2025 D&B (spotlight) [45] | 23 FMs, 16 tile-level datasets; feature-space analysis, robustness and uncertainty | Tile-level counterpart with robustness/uncertainty metrics |
| **Neidlinger et al.** | Nat. Biomed. Eng. 2025 [46] | 19 FMs, 13 external cohorts, 6,818 patients / 9,528 slides; weakly supervised biomarker, morphology and prognosis tasks | CONCH best, Virchow2 close second. An ensemble of CONCH + Virchow2 beats single models in 55% of tasks. Data diversity > volume |
| **Campanella et al.** | Nat. Commun. 2025 [47] | 22 clinical slide-level tasks from 3 centres; CTransPath, Phikon(-v2), UNI, Virchow(2), Prov-GigaPath, H-optimus-0 + truncated ResNet50 | H-optimus-0 and Prov-GigaPath top. Weak scaling with model size; no data-size effect. Contrastive CTransPath consistently inferior |
| **GPFM benchmark** | Nat. Biomed. Eng. 2025 [27] | 72 tasks, 6 task types | No single FM wins all task types |
| **PathBench** | arXiv 2025 [48] | 15,888 WSIs, 8,549 patients, 10 hospitals; private data to prevent pretraining leakage | Addresses the leakage issue raised in §3.5 |
| **Nanopath** | arXiv 2026 (NeurIPS workshop) [49] | Fast small-scale benchmark that tracks THUNDER, HEST and Patho-Bench | Useful cheap proxy; shows small models can match giants on some tasks |

---

## 5. Known limitations and biases of pathology FMs

1. **Site, stain and scanner signatures.**
   - Site-specific digital signatures were shown before FMs. TCGA submitting sites can be identified by deep learning despite colour normalisation and augmentation. The signatures bias accuracy for survival, mutation and stage prediction and "can lead to overoptimistic estimates of model performance" unless train and validation sites are separated [50]. This also matters for gene-expression targets, which vary across sites.
   - De Jong et al. define a *robustness index* (RI) on TCGA-2k (5 cancer types × 5 centres) [51]. All 10 FMs "represent the medical centre to a strong degree", and embeddings are "more strongly organized by medical centers than by biological factors". Only Virchow2 has RI > 1 (1.2). UNI2-h and Virchow score 0.93, UNI 0.88, Phikon 0.84, Phikon-v2 0.74.
2. **PathoROB** (Nat. Commun. 2026) [52]:
   - **Scope:** 20 FMs, 4 datasets, 28 biological classes, 34 centres.
   - **Range:** RI 0.463–0.877 before correction. Most robust: Virchow2, Atlas, H-optimus-0, CONCH(v1.5). Least robust: Phikon, Phikon-v2, CTransPath and other small TCGA-trained models.
   - **Correlations:** among SSL models, pretraining data size correlates with robustness (ρ = 0.692). Robustness correlates with stability of downstream generalisation (ρ = 0.908 in-domain).
   - **Corrections:** Reinhard stain normalisation gives +16% RI and ComBat on embeddings +27%; combined, RI reaches 0.92. ComBat does not always improve downstream generalisation.
   - **Consequence:** non-robust representations can cause "major diagnostic downstream errors".
3. **Robustness and HEST accuracy are related but distinct.**
   - Filiot et al. (2026) fine-tune 10 FMs for acquisition robustness. Average PathoROB RI goes from 0.72 to 0.87, and combined Patho-Bench + HEST + THUNDER performance rises 43%. Phikon-v2's robustness improves up to 72% and Midnight-12k's performance up to 76% [53].
   - H0-mini shows better robustness on PLISM (stain and scanner variation) than larger models [29].
   - For this project, the least robust encoders (Phikon, Phikon-v2) are also the lowest-scoring FMs on HEST. That is consistent with, though it does not prove, robustness mattering for cross-patient expression prediction.
4. **Batch effects in ST targets.** Expression has its own batch effects (sample, platform, panel). HEST notes they can be significant and does not quantify them [34]. HESCAPE finds batch effects interfere with image–expression alignment [40]. With leave-one-patient-out folds, every test fold is a new batch, so target-side batch effects lower Pearson for all encoders.
5. **Resolution ceiling.** Tile-level FMs pretrained on 224-px tiles may miss single-cell features. Linear probes fall from mean per-gene r = 0.375 (pseudo-spot) to 0.065 (single-cell) on Xenium 5K; task-specific adaptation gives a 2.67× gain [57].
6. **A ceiling on frozen probing.** Spatial-transcriptomics-supervised fine-tuning improves HEST beyond any frozen encoder: MINT reaches 0.440 [55], and SEAL [54] and STAMP [56] report gains on patch-level expression tasks. So frozen-probe rankings measure *representations*, not the best achievable prediction.
7. **Access and licensing.** Most top models are CC-BY-NC-ND and gated (UNI, UNI2-h, Virchow2, H-optimus-1, CONCH). This limits redistribution of weights and derived models, which matters for releasing project artefacts. Phikon, Phikon-v2, H-optimus-0 (Apache-2.0) and Midnight-12k (MIT) are more permissive.
8. **Evaluation leakage.** TCGA is in the pretraining data of many FMs (Phikon, Phikon-v2, kaiko, Midnight, GPFM, H0-mini) and in many benchmarks. PathBench builds a private benchmark specifically to avoid this [48].

---

## 6. Justification for the encoder set and benchmark

**Benchmark.** HEST-Benchmark is chosen because:
- It is the only public, widely adopted benchmark whose unit of evaluation (frozen patch embedding → spot-level expression of 50 HVGs) matches the project's research question.
- Its protocol (StandardScaler → PCA-256 → Ridge, Pearson, patient-level folds) is simple, deterministic and comparable across embedding sizes.
- It provides a 26-model public leaderboard to validate the project's pipeline against [34, 35].

Its limitations (few patients per task, HVG-only targets, single linear probe, no robustness axis; §3.5) will be addressed in four ways:
1. Report per-task results with fold-level paired statistics.
2. Treat the scaling analysis as correlational and confounded.
3. Discuss gene-level and task-level difficulty (READ/ccRCC).
4. Optionally add a robustness or batch analysis informed by PathoROB [52].

**Encoders.** The eight encoders span the axes the literature identifies as decisive:

| Axis | Contrast available in the set |
|---|---|
| ImageNet vs domain SSL | ResNet50-trunc (CLAM baseline [9]) vs all FMs |
| SSL objective | iBOT (Phikon) vs DINOv2 (the rest) |
| Model size (fixed developer) | Phikon ViT-B 86M → Phikon-v2 ViT-L 0.3B; UNI ViT-L 0.3B → UNI2-h ViT-H 0.68B |
| Data scale (≈ fixed architecture) | H-optimus-0 (>0.5M WSIs) → H-optimus-1 (>1M WSIs), both ~1.1B |
| Public vs proprietary data | Phikon/Phikon-v2 (public TCGA/GTEx/CPTAC) vs UNI(2), H-optimus, Virchow2 (institutional) |
| Data diversity / magnification / robustness | Virchow2 (3.1M WSIs, multi-magnification, most robust [51, 52]) |
| Leaderboard range | ResNet50 0.325 → H-optimus-1 0.423, i.e. bottom to top of the 2026 leaderboard [35] |

This design lets the project test the HEST scaling claim [34] against the counter-evidence from clinical benchmarks [46, 47] and from data-efficient models [26, 29], using matched pairs rather than a single cross-model correlation.

Models left out on purpose: GenBio-PathFM (#2 on the leaderboard, 2026 preprint only), Virchow v1 (superseded by v2), Prov-GigaPath, CONCH, Hibou, kaiko, Midnight and GPFM. They can be cited from the leaderboard [35] as context.

---

## 7. References

1. Caron M, Touvron H, Misra I, Jégou H, Mairal J, Bojanowski P, Joulin A. Emerging Properties in Self-Supervised Vision Transformers. *ICCV* 2021, 9630–9640. doi:[10.1109/ICCV48922.2021.00951](https://doi.org/10.1109/ICCV48922.2021.00951) · arXiv:[2104.14294](https://arxiv.org/abs/2104.14294) `caron2021dino`
2. Oquab M, Darcet T, Moutakanni T, et al. DINOv2: Learning Robust Visual Features without Supervision. *TMLR* 2024. arXiv:[2304.07193](https://arxiv.org/abs/2304.07193) `oquab2024dinov2`
3. Zhou J, Wei C, Wang H, Shen W, Xie C, Yuille A, Kong T. iBOT: Image BERT Pre-Training with Online Tokenizer. *ICLR* 2022. arXiv:[2111.07832](https://arxiv.org/abs/2111.07832) `zhou2022ibot`
4. He K, Chen X, Xie S, Li Y, Dollár P, Girshick R. Masked Autoencoders Are Scalable Vision Learners. *CVPR* 2022, 15979–15988. doi:[10.1109/CVPR52688.2022.01553](https://doi.org/10.1109/CVPR52688.2022.01553) `he2022mae`
5. Chen T, Kornblith S, Norouzi M, Hinton G. A Simple Framework for Contrastive Learning of Visual Representations. *ICML* 2020. arXiv:[2002.05709](https://arxiv.org/abs/2002.05709) `chen2020simclr`
6. Dosovitskiy A, Beyer L, Kolesnikov A, et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR* 2021. arXiv:[2010.11929](https://arxiv.org/abs/2010.11929) `dosovitskiy2021vit`
7. Darcet T, Oquab M, Mairal J, Bojanowski P. Vision Transformers Need Registers. arXiv:[2309.16588](https://arxiv.org/abs/2309.16588) (2023) `darcet2024registers`
8. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. arXiv:[1512.03385](https://arxiv.org/abs/1512.03385) (2015) `he2015resnet`
9. Lu MY, Williamson DFK, Chen TY, Chen RJ, Barbieri M, Mahmood F. Data-efficient and weakly supervised computational pathology on whole-slide images. *Nat Biomed Eng* 2021;5(6):555–570. doi:[10.1038/s41551-020-00682-w](https://doi.org/10.1038/s41551-020-00682-w) `lu2021clam`
10. Kang M, Song H, Park S, Yoo D, Pereira S. Benchmarking Self-Supervised Learning on Diverse Pathology Datasets. *CVPR* 2023, 3344–3354. doi:[10.1109/CVPR52729.2023.00326](https://doi.org/10.1109/CVPR52729.2023.00326) · arXiv:[2212.04690](https://arxiv.org/abs/2212.04690) `kang2023benchmarking`
11. Ciga O, Xu T, Martel AL. Self supervised contrastive learning for digital histopathology. *Mach Learn Appl* 2022;7:100198. doi:[10.1016/j.mlwa.2021.100198](https://doi.org/10.1016/j.mlwa.2021.100198) · arXiv:[2011.13971](https://arxiv.org/abs/2011.13971) `ciga2022selfsupervised`
12. Chen RJ, Krishnan RG. Self-Supervised Vision Transformers Learn Visual Concepts in Histopathology. LMRL workshop, NeurIPS 2021. arXiv:[2203.00585](https://arxiv.org/abs/2203.00585) `chen2022selfvit`
13. Wang X, Yang S, Zhang J, Wang M, Zhang J, Yang W, Huang J, Han X. Transformer-based unsupervised contrastive learning for histopathological image classification (CTransPath). *Med Image Anal* 2022;81:102559. doi:[10.1016/j.media.2022.102559](https://doi.org/10.1016/j.media.2022.102559) `wang2022ctranspath`
14. Filiot A, Ghermi R, Olivier A, Jacob P, Fidon L, Camara A, Mac Kain A, Saillard C, Schiratti J-B. Scaling Self-Supervised Learning for Histopathology with Masked Image Modeling (Phikon). *medRxiv* 2023. doi:[10.1101/2023.07.21.23292757](https://doi.org/10.1101/2023.07.21.23292757) `filiot2023phikon`
15. Filiot A, Jacob P, Mac Kain A, Saillard C. Phikon-v2, A large and public feature extractor for biomarker prediction. arXiv:[2409.09173](https://arxiv.org/abs/2409.09173) (2024) `filiot2024phikonv2`
16. Chen RJ, Ding T, Lu MY, Williamson DFK, et al., Mahmood F. Towards a general-purpose foundation model for computational pathology (UNI). *Nat Med* 2024;30(3):850–862. doi:[10.1038/s41591-024-02857-3](https://doi.org/10.1038/s41591-024-02857-3) `chen2024uni`
17. Mahmood Lab. UNI2-h model card. Hugging Face, released 14 Jan 2025. <https://huggingface.co/MahmoodLab/UNI2-h> (accessed 2026-12-03) `mahmoodlab2025uni2h`
18. Saillard C, Jenatton R, Llinares-López F, Mariet Z, Cahané D, Durand E, Vert J-P. H-optimus-0 [software]. Bioptimus, 2024. <https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0> `saillard2024hoptimus0`
19. Scalbert M, Saillard C, Peeters T, Gonzalez L, Valter D, Llinares-López F, Mariet ZE, Jenatton R. H-optimus-1: A foundation model for computational histopathology. *Cancer Res* 2026;86(8 Suppl):LB174 (AACR Annual Meeting). doi:[10.1158/1538-7445.AM2026-LB174](https://doi.org/10.1158/1538-7445.AM2026-LB174) `scalbert2026hoptimus1`
20. Vorontsov E, Bozkurt A, Casson A, Shaikovski G, et al., Fuchs TJ. A foundation model for clinical-grade computational pathology and rare cancers detection (Virchow). *Nat Med* 2024;30(10):2924–2935. doi:[10.1038/s41591-024-03141-0](https://doi.org/10.1038/s41591-024-03141-0) `vorontsov2024virchow`
21. Zimmermann E, Vorontsov E, Viret J, Casson A, et al., Severson K. Virchow2: Scaling Self-Supervised Mixed Magnification Models in Pathology. arXiv:[2408.00738](https://arxiv.org/abs/2408.00738) (2024) `zimmermann2024virchow2`
22. Xu H, Usuyama N, Bagga J, Zhang S, et al., Poon H. A whole-slide foundation model for digital pathology from real-world data (Prov-GigaPath). *Nature* 2024;630(8015):181–188. doi:[10.1038/s41586-024-07441-w](https://doi.org/10.1038/s41586-024-07441-w) `xu2024gigapath`
23. Lu MY, Chen B, Williamson DFK, Chen RJ, et al., Mahmood F. A visual-language foundation model for computational pathology (CONCH). *Nat Med* 2024;30(3):863–874. doi:[10.1038/s41591-024-02856-4](https://doi.org/10.1038/s41591-024-02856-4) `lu2024conch`
24. Nechaev D, Pchelnikov A, Ivanova E. Hibou: A Family of Foundational Vision Transformers for Pathology. arXiv:[2406.05074](https://arxiv.org/abs/2406.05074) (2024) `nechaev2024hibou`
25. kaiko.ai, Aben N, de Jong ED, Gatopoulos I, et al. Towards Large-Scale Training of Pathology Foundation Models. arXiv:[2404.15217](https://arxiv.org/abs/2404.15217) (2024) `kaiko2024towards`
26. Karasikov M, van Doorn J, Känzig N, Erdal Cesur M, et al., Otálora S. Training state-of-the-art pathology foundation models with orders of magnitude less data (Midnight). arXiv:[2504.05186](https://arxiv.org/abs/2504.05186) (2025) `karasikov2025midnight`
27. Ma J, Guo Z, Zhou F, Wang Y, et al., Chen H. A generalizable pathology foundation model using a unified knowledge distillation pretraining framework (GPFM). *Nat Biomed Eng* 2025 (online 2 Sep 2025; 2026;10(3):545–564). doi:[10.1038/s41551-025-01488-4](https://doi.org/10.1038/s41551-025-01488-4) · arXiv:[2407.18449](https://arxiv.org/abs/2407.18449) `ma2025gpfm`
28. Alber M, Tietz S, Dippel J, Milbich T, et al., Norgan A. Atlas: A Novel Pathology Foundation Model by Mayo Clinic, Charité, and Aignostics. arXiv:[2501.05409](https://arxiv.org/abs/2501.05409) (2025) `alber2025atlas`
29. Filiot A, Dop N, Tchita O, Riou A, et al., Olivier A. Distilling foundation models for robust and efficient models in digital pathology (H0-mini). arXiv:[2501.16239](https://arxiv.org/abs/2501.16239) (2025) `filiot2025h0mini`
30. Kapse S, Aygün M, Cole E, Lundberg E, Song L, Xing EP. GenBio-PathFM: A State-of-the-Art Foundation Model for Histopathology. *bioRxiv* 2026. doi:[10.64898/2026.03.17.712534](https://doi.org/10.64898/2026.03.17.712534) `kapse2026genbiopathfm`
31. GenBio AI. GenBio-PathFM model card. <https://huggingface.co/genbio-ai/genbio-pathfm> (accessed 2026-12-03) `genbio2026pathfmcard`
32. Grandhi RS, Chihoub A, Kim R, Kaplan DZ, et al., Scotti PS. OpenMidnight: Closing the Performance Gap Between Open and Proprietary Pathology Foundation Models. arXiv:[2611.00064](https://arxiv.org/abs/2611.00064) (2026) `grandhi2026openmidnight`
33. Padigela H, Nofallah S, Chilaparasetti AN, Han R, et al., Javed SA. PLUTO-4: Frontier Pathology Foundation Models. arXiv:[2511.02826](https://arxiv.org/abs/2511.02826) (2025) `padigela2025pluto4`
34. Jaume G, Doucet P, Song AH, Lu MY, Almagro-Pérez C, Wagner SJ, Vaidya AJ, Chen RJ, Williamson DFK, Kim A, Mahmood F. HEST-1k: A Dataset for Spatial Transcriptomics and Histology Image Analysis. *NeurIPS 37* (Datasets & Benchmarks, spotlight) 2024, 53798–53833. doi:[10.52202/079017-1704](https://doi.org/10.52202/079017-1704) · arXiv:[2406.16192](https://arxiv.org/abs/2406.16192) `jaume2024hest`, `jaume2024hestarxiv`
35. Mahmood Lab. HEST repository and HEST-Benchmark leaderboard (results dated 03.04.26). <https://github.com/mahmoodlab/HEST> (accessed 2026-12-03) `hest2026leaderboard`
36. Chen J, Zhou M, Wu W, Zhang J, Li Y, Li D. STimage-1K4M: A histopathology image-gene expression dataset for spatial transcriptomics. *NeurIPS 37* (D&B) 2024, 35796–35823. doi:[10.52202/079017-1129](https://doi.org/10.52202/079017-1129) · arXiv:[2406.06393](https://arxiv.org/abs/2406.06393) `chen2024stimage`
37. Mejia G, Ruiz D, Cárdenas P, Manrique L, Vega D, Arbeláez P. Enhancing Gene Expression Prediction from Histology Images with Spatial Transcriptomics Completion. *MICCAI* 2024, LNCS, 91–101. doi:[10.1007/978-3-031-72083-3_9](https://doi.org/10.1007/978-3-031-72083-3_9) · arXiv:[2407.13027](https://arxiv.org/abs/2407.13027) `mejia2024spared`
38. Ruiz D, Cárdenas P, Manrique L, Vega D, Mejia GM, Arbeláez P. Completing spatial transcriptomics data for gene expression prediction benchmarking (SpaRED/SpaCKLE). *Med Image Anal* 2025;106:103754. doi:[10.1016/j.media.2025.103754](https://doi.org/10.1016/j.media.2025.103754) `ruiz2025spared`
39. Wang C, Chan AS, Fu X, Ghazanfar S, Kim J, Patrick E, Yang JYH. Benchmarking the translational potential of spatial gene expression prediction from histology. *Nat Commun* 2025;16:1544. doi:[10.1038/s41467-025-56618-y](https://doi.org/10.1038/s41467-025-56618-y) `wang2025benchmarking`
40. Gindra RH, Palla G, Nguyen M, Wagner SJ, Tran M, Theis FJ, Saur D, Crawford L, Peng T. A Large-Scale Benchmark of Cross-Modal Learning for Histology and Gene Expression in Spatial Transcriptomics (HESCAPE). *ICCV Workshops* 2025, 1193–1203. doi:[10.1109/ICCVW69036.2025.00128](https://doi.org/10.1109/ICCVW69036.2025.00128) · arXiv:[2508.01490](https://arxiv.org/abs/2508.01490) `gindra2025hescape`
41. Chung Y, Ha JH, Song AH, Almagro-Pérez C, et al., Lee JS. STP-BENCH: A Unified Systematic Benchmark for Virtual Spatial Transcriptomics from Histopathology Images. arXiv:[2609.05956](https://arxiv.org/abs/2609.05956) (2026) `chung2026stpbench`
42. Vilars P, Trinh VQ-H, Vakalopoulou M, Samaras D, et al., Hosseini MS. A gene informed benchmark for BioScoring of pathology foundation models. arXiv:[2611.34930](https://arxiv.org/abs/2611.34930) (2026) `vilars2026bioscore`
43. kaiko.ai, Gatopoulos I, Känzig N, Moser R, Otálora S. eva: Evaluation framework for pathology foundation models. *MIDL* 2024. <https://openreview.net/forum?id=FNBQOPj18N>; code <https://github.com/kaiko-ai/eva> `kaiko2024eva`
44. Zhang A, Jaume G, Vaidya A, Ding T, Mahmood F. Accelerating Data Processing and Benchmarking of AI Models for Pathology (Trident, Patho-Bench). arXiv:[2502.06750](https://arxiv.org/abs/2502.06750) (2025) `zhang2025pathobench`
45. Marza P, Fillioux L, Boutaj S, Mahatha K, Desrosiers C, Piantanida P, Dolz J, Christodoulidis S, Vakalopoulou M. THUNDER: Tile-level Histopathology image UNDERstanding benchmark. *NeurIPS 38* (D&B, spotlight) 2025, 171942–172034. doi:[10.52202/085713-5181](https://doi.org/10.52202/085713-5181) · arXiv:[2507.07860](https://arxiv.org/abs/2507.07860) `marza2025thunder`
46. Neidlinger P, El Nahhas OSM, Muti HS, Lenz T, et al., Kather JN. Benchmarking foundation models as feature extractors for weakly supervised computational pathology. *Nat Biomed Eng* 2025 (online 1 Oct 2025; 2026;10(6):1113–1123). doi:[10.1038/s41551-025-01516-3](https://doi.org/10.1038/s41551-025-01516-3) · arXiv:[2408.15823](https://arxiv.org/abs/2408.15823) `neidlinger2025benchmarking`
47. Campanella G, Chen S, Singh M, Verma R, et al., Vanderbilt C. A clinical benchmark of public self-supervised pathology foundation models. *Nat Commun* 2025;16:3640. doi:[10.1038/s41467-025-58796-1](https://doi.org/10.1038/s41467-025-58796-1) · arXiv:[2407.06508](https://arxiv.org/abs/2407.06508) `campanella2025clinical`
48. Ma J, Xu Y, Zhou F, Wang Y, et al., Chen H. PathBench: A comprehensive comparison benchmark for pathology foundation models towards precision oncology. arXiv:[2505.20202](https://arxiv.org/abs/2505.20202) (2025) `ma2025pathbench`
49. Scotti PS, Muhammad H, Kim R, Ashjaee N, et al., Abraham TM. Nanopath: Fast, Fair, Open Experimentation for Pathology Foundation Models. arXiv:[2611.10014](https://arxiv.org/abs/2611.10014) (2026) `scotti2026nanopath`
50. Howard FM, Dolezal J, Kochanny S, Schulte J, et al., Pearson AT. The impact of site-specific digital histology signatures on deep learning model accuracy and bias. *Nat Commun* 2021;12. doi:[10.1038/s41467-021-24698-1](https://doi.org/10.1038/s41467-021-24698-1) `howard2021site`
51. de Jong ED, Marcus E, Teuwen J. Current Pathology Foundation Models are unrobust to Medical Center Differences. arXiv:[2501.18055](https://arxiv.org/abs/2501.18055) (2025) `dejong2025unrobust`
52. Kömen J, de Jong ED, Hense J, Marienwald H, et al., Müller K-R. Towards robust foundation models for digital pathology (PathoROB). *Nat Commun* 2026;17:5218. doi:[10.1038/s41467-026-73923-2](https://doi.org/10.1038/s41467-026-73923-2) · arXiv:[2507.17845](https://arxiv.org/abs/2507.17845) `komen2026pathorob`
53. Filiot A, Thaeter O, Schmauch B, Guillou L. Robustifying pathology foundation models via fine-tuning. arXiv:[2607.22861](https://arxiv.org/abs/2607.22861) (2026) `filiot2026robustifying`
54. Hemker K, Song AH, Almagro-Pérez C, Jaume G, et al., Mahmood F. Towards Spatial Transcriptomics-driven Pathology Foundation Models (SEAL). arXiv:[2602.14177](https://arxiv.org/abs/2602.14177) (2026) `hemker2026seal`
55. Lee M, Kim J, Yun J, Yu S, Jang J. MINT: Molecularly Informed Training with Spatial Transcriptomics Supervision for Pathology Foundation Models. arXiv:[2603.07895](https://arxiv.org/abs/2603.07895) (2026) `lee2026mint`
56. Zhou F, Xu Y, Zhang Z, Wang Y, et al., Chen H. Spatial Transcriptomics-Guided Alignment Enhances Molecular Profiling in Pathology Foundation Model (STAMP). arXiv:[2606.03644](https://arxiv.org/abs/2606.03644) (2026) `zhou2026stamp`
57. Tsang AP, Liu E, Foo C, Chen B, et al., Gao KT. Predicting Single-Cell Spatial Gene Expression from H&E using Pathology Foundation Models. NeurIPS 2026 workshop. arXiv:[2611.13649](https://arxiv.org/abs/2611.13649) (2026) `tsang2026singlecell`

**Model cards and repositories consulted for model facts** (accessed 2026-12-03):
- Hugging Face: `MahmoodLab/UNI`, `MahmoodLab/UNI2-h`, `MahmoodLab/CONCH`, `owkin/phikon`, `owkin/phikon-v2`, `bioptimus/H-optimus-0`, `bioptimus/H-optimus-1`, `bioptimus/H0-mini`, `paige-ai/Virchow`, `paige-ai/Virchow2`, `histai/hibou-L`, `kaiko-ai/midnight`, `genbio-ai/genbio-pathfm`.
- GitHub: `mahmoodlab/UNI`, `mahmoodlab/CONCH`, `mahmoodlab/HEST` (incl. `bench_config/bench_config.yaml`, `src/hest/bench/benchmark.py`, `src/hest/bench/trainer.py`), `mahmoodlab/TRIDENT` (`trident/patch_encoder_models/load.py`), `mahmoodlab/Patho-Bench`, `prov-gigapath/prov-gigapath`, `Xiyue-Wang/TransPath`, `owkin/HistoSSLscaling`, `bioptimus/releases`, `kaiko-ai/towards_large_pathology_fms`, `kaiko-ai/eva`, `birkhoffkiki/GPFM`.

---

## Unverified

These items could not be confirmed from a primary source and are flagged (*unverified*) in the text or left out:

- **CTransPath:** parameter count (often quoted as ~28M), embedding dimension (often quoted as 768) and exact pretraining patch count. The README gives two different figures (~2.7M sampled, ~15M), and the paper's full text was not accessible.
- **CONCH:** image-embedding dimension (512 after projection is commonly quoted). Not stated on the model card or README.
- **Hibou-L:** embedding dimension; **Hibou-B:** parameter count.
- **kaiko ViT-B/L, Midnight:** exact parameter counts and embedding dimensions; licence of the kaiko torch.hub models.
- **GPFM:** backbone architecture and parameter count (the README gives only the 1024-d output).
- **Atlas, PLUTO-4:** whether weights are publicly released and under what licence; Atlas embedding dimension.
- **H-optimus-0 / H-optimus-1:** the exact SSL recipe. H-optimus-0 says only "based on" Zhou et al. and Oquab et al.; the H-optimus-1 card does not name a method. Number of centres for H-optimus-1.
- **Virchow2:** number of patients (not on the model card or in the arXiv abstract).
- **Which token aggregation** HEST/Trident uses for Virchow(2), H-optimus and UNI2-h when producing leaderboard embeddings (CLS only vs CLS⊕mean). Not checked in the Trident source. This matters when reproducing the leaderboard exactly.
- **Overlap** between HEST-1k samples and FM pretraining corpora (especially public-data models: Phikon-v2, GenBio-PathFM, GPFM, Midnight/OpenMidnight). No source documents it either way.
- **eva MIDL 2024 venue:** taken from the authors' BibTeX in the eva repository and one search listing. The OpenReview page blocks automated access, so the venue was not confirmed on OpenReview itself.
- **PEKA (MICCAI 2025)** ("Teaching pathology foundation models to accurately predict gene expression…"): appeared in search results but its metadata was not verified, so it is not cited.
- **The HEST paper's per-task spot counts:** not reported in the text that was checked.
