# histo2gene — Project Workflow

**Topic:** Predicting spatial gene expression from H&E histology with pathology foundation models (HEST-Benchmark).

The code (`src/histo2gene/`) already implements frozen-embedding extraction, the HEST ridge probe,
a tuned probe, a spatial-context probe and LoRA fine-tuning. What was missing is the *research*
layer: why this problem, why these models, why these methods, and how this work sits in the
literature. The workflow is therefore restructured so that **every design decision is grounded in
the literature before experiments are run**, and the write-up is built up phase by phase.

Status legend: `[ ]` to do · `[~]` in progress · `[x]` done

---

## Phase 0 — Scope and research questions  `[~]`

Draft research questions (inferred from the code; to be refined by Phase 1):

| ID  | Question | Code that answers it |
|-----|----------|----------------------|
| RQ1 | Can the published HEST-Benchmark results for frozen pathology foundation models be reproduced with the official ridge-probe protocol? *Sub-question (added after Phase 1):* do the matched pairs Phikon→Phikon-v2, UNI→UNI2-h and H-optimus-0→H-optimus-1 separate the effect of model size from that of pretraining data? | `embed.py`, `probe.py --method hest`, `report.py` (reproduction table) |
| RQ2 | Is the fixed-alpha HEST probe a fair comparison, or does tuning the regulariser (grouped CV) change the ranking of encoders? | `probe.py --method ridgecv` |
| RQ3 | Does tissue context beyond the 112 µm patch (mean of k spatial neighbours) improve prediction, and for which genes? | `probe.py --context 6/18`, `report.py` (context_gain) |
| RQ4 | Does parameter-efficient fine-tuning (LoRA) of the encoder beat a frozen encoder + linear probe, and is the gain in the representation or in the head? | `finetune.py` (head vs probe-on-finetuned-embeddings) |

- [ ] Confirm / edit the RQs with supervisor after the literature review (Phase 1 may add or drop one).

## Phase 1 — Background research and literature review  `[x]` (draft complete 2026-12-03; review with supervisor)

Outputs: three literature notes (40 + 57 + 62 verified references), `background/related_work.md`,
`background/design_rationale.md`, `background/references.bib` (131 entries). Word versions sit next
to each `.md` (`python scripts/md2docx.py`). Shareable Claude Docs:
[Background and Related Work](https://claude.ai/artifact/FEEG2Qionmmye63VT6vfkR) ·
[Design Rationale](https://claude.ai/artifact/PeLT8rr15qddNqHER4HSD4).

Goal: a defensible Background + Related Work chapter and a design-rationale document.
Every citation verified (DOI / arXiv / venue), nothing cited from memory alone.

| # | Task | Deliverable | Acceptance criteria |
|---|------|-------------|---------------------|
| 1.1 | Motivation: spatial transcriptomics, its cost/limits, why infer expression from H&E | `docs/literature/A_problem_and_methods.md` | Clinical/biological motivation with ≥5 verified sources |
| 1.2 | Related work: histology→expression models (ST-Net → current) | same file | Chronological survey, comparison table (model, year, input context, architecture, dataset, metric) |
| 1.3 | Pathology foundation models + benchmarks (HEST-1k and alternatives) | `docs/literature/B_foundation_models_benchmarks.md` | Table of encoders used here (data, size, SSL method, licence); justification of HEST-Benchmark choice |
| 1.4 | Adaptation (linear probe vs fine-tune vs LoRA), spatial context, evaluation pitfalls | `docs/literature/C_adaptation_context_evaluation.md` | Literature justifying each method in RQ2–RQ4, and known evaluation pitfalls (leakage, spatial autocorrelation, gene selection, metric) |
| 1.5 | Synthesis: Background & Related Work chapter draft | `docs/background/related_work.md` | Narrative, organised by theme, ends in an explicit **research gap** statement |
| 1.6 | Design rationale: each decision → evidence | `docs/background/design_rationale.md` | Table: decision · alternatives · why chosen · citations |
| 1.7 | Bibliography | `docs/background/references.bib` | One BibTeX entry per cited work, all verified |

## Phase 2 — Study design  `[ ]`  ← **next phase**

- [ ] 2.1 Hypotheses per RQ, stated before seeing results (pre-registration style) → `docs/design/study_design.md`
- [ ] 2.2 Metrics and statistics: per-gene Pearson (primary) + Spearman + z-space MSE; per-slide and pooled r; patient-cluster bootstrap within a task, Wilcoxon/Friedman across tasks, BH-FDR across genes, Nadeau–Bengio for any fold t-test
- [x] 2.5 Code changes from `background/design_rationale.md` (items marked **Change**), done 2026-12-03, tested on a synthetic task (`python -m pytest tests -q`, 13 passed):
  - [x] `probe.py` ridgecv: inner CV grouped by patient (`data.patient_groups`, derived from the official folds or `<task>/patients.csv`), α grid 1e-3–1e5, edge hits logged, `--per-gene-alpha`
  - [x] `probe.py` context: `--context-mode knn|shuffled|smooth|slidemean`; per-slide r for every run
  - [x] `probe.py` baselines: `--method libsize libsize_img`; `--target cp10k`
  - [x] `finetune.py`: validation on a held-out patient, LP-FT head init (`--head-init ridge`), `--seeds 1 2 3`, HED stain jitter (`--color-aug hed`)
  - [x] `metrics.py`: Pearson (pooled + per slide), Spearman, z-space MSE, prediction/true variance ratio
  - [x] `stats.py` + `report.py`: patient-cluster bootstrap, Nadeau–Bengio t-test, BH-FDR, Wilcoxon across tasks, Friedman + Nemenyi CD, hest-vs-ridgecv rank agreement
  - [ ] Optional, not done: test-time augmentation for the frozen probe; early-layer LoRA ablation; site-identity probe before/after fine-tuning
- [ ] 2.3 Encoder and task selection under the compute budget (**decided:** local laptop RTX 4050, 6 GB; the `.venv` needs a CUDA build of PyTorch, see *Local GPU setup* below; Colab/Kaggle remain a fallback for long fine-tuning runs)
- [ ] 2.4 Gated model access (UNI, UNI2-h, Virchow2, H-optimus) — accept licences, set `HF_TOKEN`

## Notebooks (Phases 3–5)

Run in order; each one is resumable (finished runs are skipped) and downloads only the dataset files that are missing (`data.ensure_tasks`). Dependencies: `requirements.txt`.

### Local GPU setup (RTX 4050, 6 GB)

1. Install a CUDA build of PyTorch into the project's `.venv` (the current one is CPU-only). Check the exact command for your driver at https://pytorch.org/get-started/locally/ (Stable, Windows, Pip, CUDA); for PyTorch 2.15 it is of the form

   ```
   .venv\Scripts\python -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu132
   ```

2. Run the GPU check cell of notebook 01: it should print `NVIDIA GeForce RTX 4050 Laptop GPU | ~6 GB`. Plug the laptop in and use a performance power mode, otherwise the GPU throttles.

How 6 GB is made to fit (`src/histo2gene/gpu.py`):

- **bf16 weight storage.** Linear/Conv weights are stored in bf16 on CUDA. Every forward pass already runs under bf16 autocast, which rounds those weights to bf16 before multiplying, so the numbers are the same as with fp32 weights; norms, position embeddings and layer-scale stay fp32. This halves weight memory (H-optimus ViT-g: 4.5 GB → 2.2 GB).
- **Out-of-memory backoff.** Embedding and evaluation batches that do not fit are retried in halves; the smaller size is kept.
- **Fine-tuning:** gradient checkpointing in the backbone, and each batch of 64 spots is split into micro-batches whose gradients are accumulated (the same optimisation as batch 64). The micro-batch size is found automatically.

Checkpoints and resuming:

| Step | Unit that is saved | Where | After an interruption |
|---|---|---|---|
| Download | one file | `data/hest-bench/` | rerun: present files are skipped, partial files resume |
| Embeddings (02) | one sample | `embeddings/<TASK>/<encoder>/<sample>.h5` (written as `.tmp`, renamed when complete) | rerun: finished samples are skipped |
| Probes (03) | one variant | `results/probe/.../summary.json` | rerun: finished variants are skipped |
| Fine-tuning (04) | one **epoch** | `results/finetune/.../fold<k>/checkpoint.pt` | rerun: finished folds are skipped, an unfinished fold resumes after its last epoch with the same batches and augmentations |

| Notebook | Phase | Hardware |
|---|---|---|
| `notebooks/01_data_and_smoke_test.ipynb` | 3.0–3.2: GPU check, task check, download, data summary, `debug_vit` smoke test | CPU or GPU |
| `notebooks/02_embeddings.ipynb` | 3.3: model access check, embeddings for all tasks × encoders | GPU |
| `notebooks/03_probes.ipynb` | 3.3, 4.1, 4.2: HEST probe (RQ1), tuned ridge (RQ2), context and controls (RQ3), baselines | CPU |
| `notebooks/04_finetune.ipynb` | 4.3: pilot timing, LoRA main runs, ablations (RQ4) | GPU |
| `notebooks/05_report.ipynb` | 5.1–5.2: tables, statistics, figures | CPU |

## Phase 3 — Data and reproduction (RQ1)  `[ ]`

- [ ] 3.0 Open checks: HEST task count (9 vs 10) in the current release; token pooling in HEST's encoder code for Virchow2 / UNI2-h / H-optimus
- [ ] 3.1 Download HEST-Benchmark tasks (`python -m histo2gene.data`)
- [ ] 3.2 Smoke test end to end with `debug_vit` on one small task
- [ ] 3.3 Embed all tasks × encoders; run `probe --method hest`; reproduction table within ±0.01 of published, deviations explained

## Phase 4 — Experiments (RQ2–RQ4)  `[ ]`

- [ ] 4.1 Tuned probe (`ridgecv`) vs HEST probe; encoder ranking stability
- [ ] 4.2 Spatial context k ∈ {0, 6, 18}; per-gene gains
- [ ] 4.3 LoRA fine-tuning on a selected subset of tasks/encoders (head vs probe)

## Phase 5 — Analysis  `[ ]`

- [ ] 5.1 `python -m histo2gene.report` → tables/figures
- [ ] 5.2 Statistical tests from 2.2; gene-level biological interpretation (which genes benefit, why)

## Phase 6 — Write-up  `[ ]`

- [ ] Introduction · Background · Related Work (from Phase 1) · Methods · Results · Discussion · Limitations · Conclusion

---

### Folder layout

```
docs/
  WORKFLOW.md                 this file
  literature/                 per-theme literature notes (raw, detailed)
  background/                 synthesised chapters + design rationale + references.bib
  design/                     study design (Phase 2)
src/histo2gene/               code
data/ embeddings/ results/    generated
```
