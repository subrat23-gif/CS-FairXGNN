
# CS-FairXGNN

### A Plug-and-Play Dual-Mask Module for Fair, Bias-Exposing, and Procedurally Explainable Graph Neural Networks

CS-FairXGNN is a model-agnostic framework designed to integrate outcome fairness, structural bias exposure, and procedural explainability into Graph Neural Networks.

The framework wraps standard GNN backbones, including GCN, GraphSAGE, and GIN, using a Dual-Mask Fair Information Bottleneck.

---

## 1. Research Motivation

Conventional Graph Neural Networks can amplify sensitive information through node features and graph structure.

Existing fairness methods primarily focus on reducing prediction disparities, while conventional explainers may select sensitive-homophilic edges that introduce bias.

CS-FairXGNN addresses three objectives:

- Outcome Fairness
- Structural Bias Exposure
- Procedurally Fair Explainability

## 2. Proposed Architecture

The proposed framework introduces two complementary edge masks:

### Causal Task Mask (Mc)

Identifies edges carrying useful predictive information while encouraging fairness.

### Bias-Exposing Mask (Ms)

Identifies structural edges responsible for propagating sensitive information.

The framework consists of:

1. Dual Concrete Edge Mask Generator
2. Neighbor-Only Bias Supervision
3. Bias-Neutralizing Message Passing
4. Causal/Sensitive Representation Split
5. Random Fourier Feature HSIC (RFF-HSIC)
6. Counterfactual Inter-Group Mixup
7. Procedural Explanation Fairness

## 3. Supported GNN Backbones

- Graph Convolutional Networks (GCN)
- GraphSAGE
- Graph Isomorphism Networks (GIN)

## 4. Fairness Objectives

The framework evaluates:

- Demographic Parity (DP)
- Equal Opportunity (EO)
- AUC
- Macro-F1
- Procedural Explanation Gap
- Explanation Fidelity

## 5. Experimental Results

Selected results from the final experimental report:

| Dataset | Backbone | AUC | ΔDP | ΔEO |
|---|---|---:|---:|---:|
| Credit | GCN | 76.18 | 0.23 | 0.77 |
| Pokec-z | GCN | 77.25 | 0.73 | 1.14 |
| Pokec-z | GraphSAGE | 77.65 | 2.11 | 1.31 |
| Pokec-z | GIN | 78.10 | 2.93 | 3.83 |

The project also evaluates procedural explanation fairness against FairSAD combined with PGExplainer.

## 6. Repository Structure

```text
CS-FairXGNN/
├── src/
├── tests/
├── examples/
├── results_v52/
├── optional_frme/
├── audit_leakage.py
├── cs_fairxgnn.py
├── diagnose.py
├── generate_synthetic.py
├── global_fallback.py
├── prepare_benchmarks.py
├── prepare_pokec.py
├── prepare_splits.py
├── robustness.py
├── run_baselines.py
├── run_step4_experiments.py
├── run_sweep.py
├── summarize.py
├── train.py
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── CS-FairXGNN_Report.pdf
```

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/CS-FairXGNN.git
cd CS-FairXGNN
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Experimental Reproducibility

The final experimental outputs are available in `results_v52/`.

The technical report documents the architecture, experimental methodology, baseline comparisons, fairness metrics, and ablation studies.

## 9. Technical Report

Refer to `CS-FairXGNN_Report.pdf` for the complete project methodology and experimental analysis.

---

**Research Area:** Graph Neural Networks, Algorithmic Fairness, Explainable AI

**Project:** CS-FairXGNN
