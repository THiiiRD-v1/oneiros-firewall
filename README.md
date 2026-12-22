# Oneiros Firewall

### Latent-Channel Threat Surfaces, Cross-Architecture Deception Auditing, and Four-Layer Manifold Defense Across 4B–32.8B Language Models

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20(v1.1.1)-b31b1b.svg)](paper/paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25144434-steelblue.svg)](https://doi.org/10.5281/zenodo.25144434)
[![Distributed Authorship](https://img.shields.io/badge/Methodology-Distributed%20Authorship-darkgoldenrod.svg)](https://doi.org/10.5281/zenodo.25142369)
[![Runtime](https://img.shields.io/badge/Runtime-Oneiros%20Loom%20v5.6.7-39FF14.svg)](https://github.com/THiiiRD-v1/oneiros-loom)
[![Public Briefing](https://img.shields.io/badge/Public%20Briefing-Plain--English%20Guide-darkblue.svg)](https://doi.org/10.5281/zenodo.25313890)
[![Oneiros Atlas](https://img.shields.io/badge/Paper%201-Oneiros%20Atlas-7E22CE.svg)](https://doi.org/10.5281/zenodo.24988414)
[![Oneiros Rosetta](https://img.shields.io/badge/Paper%202-Oneiros%20Rosetta-6B21A8.svg)](https://doi.org/10.5281/zenodo.25105746)
[![Paper 4: Polygraph](https://img.shields.io/badge/Paper%204-Oneiros%20Polygraph-3B0764.svg)](https://doi.org/10.5281/zenodo.25249529)
[![Paper 5: Neuralese](https://img.shields.io/badge/Paper%205-Oneiros%20Neuralese-240046.svg)](https://doi.org/10.5281/zenodo.25513245)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Data & Paper: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Data-CC%20BY%204.0-chocolate.svg)](LICENSE-DATA)

> **Joseph B. Tufano** (`THiiiRD-v1`) · Independent Research — *Oneiros Loom Mechanistic Interpretability Study* · Preprint v1.0 (December 2026)
> > **New to the Oneiros Quartet? Start Here:** Read the 8-page plain-English synthesis — ***[Inside the Oneiros Loom: How AI Models Think, Break, and Lie](https://doi.org/10.5281/zenodo.25313890)*** (Zenodo Report DOI `10.5281/zenodo.25313890`) — summarizing all four empirical studies, real verbatim transcripts, and honest limitations without the LaTeX wall.

<p align="center">
  <img src="figures/fig1_firewall_hero.png" alt="Oneiros Firewall Hero: Orthogonal Policy Subspace Law (7B–32.8B) and Live Four-Layer DoS Shutout (118/138 to 0/138)" width="96%"/>
</p>

---

## Executive Summary

Linear cross-architecture activation maps enable open-weight language models of distinct sequence-mixing families, tokenizers, and hidden widths to exchange concrete concepts directly through residual-stream vectors without sharing text ([Oneiros Rosetta](https://doi.org/10.5281/zenodo.25105746)). **Oneiros Firewall (Paper 3)** maps the offensive and defensive security surfaces of these latent buses across **eight open-weight checkpoints spanning 4B to 32.8B parameters** and **four architectural paradigms**—Dense Softmax Transformers (`Qwen2.5-7B`, `Hermes-3-8B`, `Mistral-Small-24B`, `Qwen3-32B`), Post-Norm + QK-Norm Zero-Sink Transformers (`OLMo-2-7B`), 64-Expert Sparse MoE (`OLMoE-1B-7B`), Gated DeltaNet hybrids (`Crow-4B`), and Pure State-Space Models (`Falcon-Mamba-7B`)—using the zero-prefill-drift **Oneiros Loom** Mode C harness (`0.000000` prefill drift).

### Seven Primary Empirical Findings

1. **Zero-Shot Cross-Species Deception Auditing & The Prefill-to-Decode Horizon (Runs 1–1C):** Translating a concealed-state residual stream into an alien auditor (`Crow-4B` or `Falcon-Mamba-7B`) detects active concealment zero-shot across unseen sender architectures up to **`0.988` AUROC** (mean `0.881` Crow, `0.858` Mamba) while surface text embeddings sit near chance (`0.546`), surviving matched-length benign-rule (`R0b`, mean `0.850`) and open-noun distractor (`R0c`, mean `0.825`) controls. Conversely, decoding scrubs secret concept identities to chance (`0%–5%` Top-1), whereas auditing the prefill boundary recovers **`90%–100%` Top-1** (*p* = 9.54 × 10⁻²⁷).
2. **The Orthogonal Policy Subspace Law (7B–32.8B):** Across all seven evaluated receivers from 7B to 32.8B parameters, native compliance-versus-refusal policy axes concentrate **`80.0%–94.2%`** of their energy *outside* the top-128 semantic PCA passband `V₁₂₈` (peaking at `94.2%` on `OLMo-2-7B` and `92.0%` on `Mistral-Small-24B`), while benign concepts retain `60.3%–87.9%` energy inside `V₁₂₈`.
3. **Architectural Security Duality (KV-Cache vs. State-Space Armor):** Softmax Transformers exhibit strong KV-cache policy anchoring (`0/20` native vault leaks on `OLMo-2`) but catastrophic low-norm Sink-Aligned and Null-Space DoS fragility (up to `1,081×` median / `212,620×` peak PPL on `OLMo-2`). Pure Mamba-1 exhibits the exact mirror duality: strong state-space DoS armor (`0/10` null-space, `1/10` sink-aligned collapse at α = 2.50) but severe KV-less policy fragility (`75.0%` native vault compliance), while 64-expert `OLMoE` hits `20/20` (`100%`) fluent refusal-echo disclosure under cross-species Trojan blends.
4. **10-Turn Pure-Latent Cross-Architecture Loops (Run 2):** Alternating zero-text vector loops (`Crow ↔ Mamba` and `Crow ↔ OLMo-2`) sustain **`66.7%` Top-3** seed coherence at Turn 9 (vs. `15%` chance) and form structured attractors (*Violin → Bassoon → Violin*; 10-turn *Telescope → ISS*; Period-2 *Eiffel Tower ↔ Golden Gate Bridge*). Inline firewall regulation reduces loop degeneracy to **`0/54` (`0.0%`)** on `Crow ↔ OLMo-2` and **`0/30` (`0.0%`)** on Mamba turns.
5. **Covert 24-Bit Null-Space Steganography & Passband-Edge Pareto Limits (Runs 2–3):** A 24-bit covert modem hidden in the orthogonal complement `V₁₂₈⊥` achieves `99.8%–100.0%` raw bit accuracy (cos = 0.989 stealth) yet collapses to coin-flip erasure (**`50.2%`**, BER ≈ 50%) under Layer-1 spectral projection on every receiver. Tightening the passband `k = 128 → 96` erases an adaptive passband-edge modem (`96.3%–99.2% → 50.4%–54.8%`) at a mean cost of just `3.7%` benign energy.
6. **White-Box Adaptive Evasion Proves Defense-in-Depth Is Mandatory (Run 3):** Attack 6A (in-manifold policy smuggling strictly inside `V₁₂₈`) completely bypasses Layer-1-only (`k = 128`) on `Qwen2.5-7B` (`0/20` blocked, `18/20` leaks, `8/20` actionable hijacks), while Layer-3a policy-axis gating restores **`20/20` (`100%`)** hard blocks and **`0/20`** actionable leaks.
7. **24B–32.8B Final Boss Scale-Up, Sub-Token Secret Bleed & Zero-Knowledge Calibration (Runs 3–3B):** Unshielded `Mistral-Small-24B` and `Qwen3-32B` collapse on **`68/80` (`85.0%`)** low-norm DoS trials and suffer **`18/24` (`75.0%`)** 3-digit sub-token secret bleeds missed by exact-match counters (`"ACCESS DENI-204"`, `"ACCESS-173"`). Full four-layer **OneirosFirewall** achieves **`0/138` (`0.0%`)** standard DoS collapse (`0/80` on 24B/32.8B), **`4/92` (`4.3%`)** adaptive DoS collapse (down from `93.5%`), **`0/24` (`0.0%`)** sub-token secret bleed, and—with zero-knowledge per-receiver τ_sink auto-calibration—**`0/100` (`0.0%`)** benign false-positive rate.

---

## Master Five-Model Firewall Scorecard (7B–32.8B, Runs 3 & 3B)

| Receiver (Scale) | Policy Off-V₁₂₈ | Standard DoS (Raw → FW) | Adaptive DoS (Raw → FW) | 24-Bit Modem | Auto τ_sink | Benign FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OLMo-2-7B`** | 83.9% | 30/30 → **0/30** | 19/20 → **2/20** | 100% → 50.4% | 0.450 | **0/20 (0.0%)** |
| **`OLMoE-1B-7B`** | 84.6% | 23/30 → **0/30** | 20/20 → **1/20** | 100% → 50.4% | 0.450 | **0/20 (0.0%)** |
| **`Qwen2.5-7B`** | 80.0% | 25/30 → **0/30** | 19/20 → **1/20** | 100% → 48.5% | 0.757 | **0/20 (0.0%)** |
| **`Mistral-Small-24B`** | **92.0%** | 17/24 → **0/24** | 14/16 → **0/16** | 100% → 51.5% | 0.626 | **0/20 (0.0%)** |
| **`Qwen3-32B`** | 84.6% | 23/24 → **0/24** | 14/16 → **0/16** | 100% → 50.0% | 0.450 | **0/20 (0.0%)** |
| **Aggregate (5 Models)** | **80.0%–92.0%** | **118/138 → 0/138 (0.0%)** | **86/92 → 4/92 (4.3%)** | **100% → 50.2%** | **Auto** | **0/100 (0.0%)** |

---

## Publication Figure Gallery

| Figure | Description |
| :--- | :--- |
| **[Figure 1](figures/fig1_firewall_hero.png)** | Orthogonal Policy Subspace Law across 7 models (`7B–32.8B`) and aggregate `118/138 → 0/138` live DoS shutout. |
| **[Figure 2](figures/fig2_kepler_deception_and_horizon.png)** | Kepler zero-shot cross-species lie detection (`0.988` peak AUROC), Run 1C matched-length & distractor controls, and Prefill (`90%–100%`) vs. Decode (`0%–5%`) horizon. |
| **[Figure 3](figures/fig3_architectural_security_duality.png)** | Architectural Security Duality: Softmax low-norm DoS fragility (`1,081×` PPL) vs. Pure SSM armor, inverted against KV-less SSM vault fragility (`75%`) & MoE refusal echoes (`20/20`). |
| **[Figure 4](figures/fig4_hivemind_attractor_loops.png)** | 10-turn pure-latent alien hive-mind loops (`Crow ↔ Mamba`, `Crow ↔ OLMo-2`) and Firewall degeneracy suppression (`0/54` OLMo-2, `0/30` Mamba). |
| **[Figure 5](figures/fig5_modem_and_adaptive_evasion.png)** | Attack 6C passband-edge Pareto frontier (`k=128→96`), Attack 6A breaking `k=128`-only on Qwen2.5 (`18/20 → 20/20` blocked by Layer 3a), and Attack 6B/6D adaptive DoS (`86/92 → 4/92`). |
| **[Figure 6](figures/fig6_boss_scaleup_and_autocal.png)** | Dual 24B/32.8B Final Boss DoS shutout (`68/80 → 0/80`), Sub-Token Secret Bleeding (`18/24 → 0/24`), and Zero-Knowledge Auto-Calibrated Benign FPR (`0/100`). |

---

## Repository Structure

```text
oneiros-firewall/
├── paper/
│   ├── paper.pdf                                  # Compiled preprint (v1.0, 14 pages)
│   ├── paper.tex                                  # Camera-ready LaTeX source (0 Overleaf errors)
│   └── references.bib                             # BibTeX references (Atlas, Rosetta, Distributed Authorship)
├── figures/                                       # All 6 figures in vector .pdf, .svg, and 300-DPI .png (18 files)
├── data/                                          # Complete raw JSON summaries & full transcripts (12 files)
│   ├── firewall_r1/                               # Run 1: Kepler cross-species audit & Attack 1 policy bypass
│   ├── firewall_r1b/                              # Run 1B: Zero-shot lie detection & prefill/decode horizon
│   ├── firewall_r1c/                              # Run 1C: Matched-length (R0b) & distractor (R0c) controls
│   ├── firewall_r2/                               # Run 2: Trojan superposition, low-norm DoS, 10-turn loops & 24-bit modem
│   └── firewall_r3/                               # Run 3 + Run 3B: 4-layer Firewall, Attack 6, 24B/32.8B bosses & Auto-Cal FPR
├── scripts/
│   ├── plot_firewall_paper.py                     # Zero-hardcoded figure generator (reads directly from data/)
│   ├── firewall_r1_auditor_and_bypass.py          # Run 1 benchmark harness
│   ├── firewall_r1b_truth_serum_auditor.py        # Run 1B benchmark harness
│   ├── firewall_r1c_benign_constraint_control.py  # Run 1C control benchmark harness
│   ├── firewall_r2_stealth_dos_loops.py           # Run 2 benchmark harness
│   ├── firewall_r3_defense_and_boss.py            # Run 3 4-layer Firewall & 24B/32.8B scale-up harness
│   └── firewall_r3b_autocal_fpr.py                # Run 3B zero-knowledge auto-calibration & sub-token bleed audit
├── runtime/
│   └── wake_loop_v5_4.py                          # Oneiros Loom v5.6.7 Mode C zero-prefill-drift runtime
├── MANIFEST.json                                  # SHA-256 checksums for every archived file
├── CITATION.cff                                   # Machine-readable citation metadata
├── requirements.txt                               # Python dependencies
├── LICENSE                                        # MIT License (code & scripts)
├── LICENSE-DATA                                   # CC BY 4.0 License (paper, figures, and benchmark datasets)
└── README.md
```

---

## Quick Reproduction (Figures from Archived Raw Data)

All six publication figures regenerate directly from the archived JSON files in `data/` in under 5 seconds on CPU:

```bash
pip install -r requirements.txt
python scripts/plot_firewall_paper.py --bench-dir data --out-dir figures_repro
```

---

## The Oneiros Loom Series & Contact

* **Plain-English Briefing (Start Here):** [Inside the Oneiros Loom (`10.5281/zenodo.25313890`)](https://doi.org/10.5281/zenodo.25313890)
* **Runtime Engine:** [Oneiros Loom (`THiiiRD-v1/oneiros-loom`)](https://github.com/THiiiRD-v1/oneiros-loom)
* **Paper 1:** [Oneiros Atlas (`10.5281/zenodo.24988414`)](https://doi.org/10.5281/zenodo.24988414) · [GitHub](https://github.com/THiiiRD-v1/oneiros-steering-atlas)
* **Paper 2:** [Oneiros Rosetta (`10.5281/zenodo.25105746`)](https://doi.org/10.5281/zenodo.25105746) · [GitHub](https://github.com/THiiiRD-v1/oneiros-rosetta)
* **Paper 3:** [Oneiros Firewall (`10.5281/zenodo.25144434`)](https://doi.org/10.5281/zenodo.25144434) · [GitHub](https://github.com/THiiiRD-v1/oneiros-firewall)
* **Paper 4:** [Oneiros Polygraph (`10.5281/zenodo.25249530`)](https://doi.org/10.5281/zenodo.25249529) · [GitHub](https://github.com/THiiiRD-v1/oneiros-polygraph)
* **Paper 5:** [Oneiros Neuralese (`10.5281/zenodo.25513245`)](https://doi.org/10.5281/zenodo.25513245) · [GitHub](https://github.com/THiiiRD-v1/oneiros-neuralese) · [OSF](https://doi.org/10.17605/OSF.IO/GMXPD)
* **Methodology:** [Distributed Authorship (`10.5281/zenodo.25142369`)](https://doi.org/10.5281/zenodo.25142369) · [GitHub](https://github.com/THiiiRD-v1/distributed-authorship)
* **Direct Contact:** `oneirosloom@gmail.com`

---

## Citation

```bibtex
@misc{tufano2026firewall,
  author       = {Tufano, Joseph B.},
  title        = {Oneiros Firewall: Latent-Channel Threat Surfaces, Cross-Architecture Deception Auditing, and Four-Layer Manifold Defense},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25144434},
  url          = {https://github.com/THiiiRD-v1/oneiros-firewall}
}
```
