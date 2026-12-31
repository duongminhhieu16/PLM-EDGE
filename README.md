# PLM-EDGE

This repository contains the implementation of **PLM-EDGE (Pre-trained Language Model-based Event Detection with Graph Expansion)**, proposed in the following paper:

> **Enhancing Situational Awareness for Disaster Event Detection with Graph Neural Networks and Pretrained Language Models**  
> Hieu Minh Duong, Thuan Nhan, Todd Gary, Eugene Levin, Khem Poudel, and Long Nguyen.  
> ACM Transactions on Knowledge Discovery from Data (TKDD), accepted for publication.

## Overview

PLM-EDGE is a framework for disaster event detection that integrates pretrained language models with graph neural networks to identify related events from social media messages.

The framework enriches message representations by expanding the graph with semantically related entities, enabling the detection of events across fragmented messages that share limited lexical information.

The framework consists of seven main steps:

1. Encode messages and entities using pretrained language models.
2. Extract named entities using spaCy.
3. Retrieve semantically related entities using FAISS.
4. Construct an expanded heterogeneous message–entity graph.
5. Project the heterogeneous graph into a homogeneous message graph.
6. Learn message representations using a multi-head Graph Attention Network (GAT) with contrastive learning.
7. Cluster the learned representations using K-means for event detection.

## Repository Structure

```text
PLM-EDGE/
├── PLM_EDGE.ipynb
├── baselines.ipynb
├── BERT.ipynb
├── BERT_GAT.ipynb
├── W2V_GAT.ipynb
├── GCN.ipynb
├── legacy_combined_experiments.ipynb
├── advanced_baselines/
│   ├── HISEvent.ipynb
│   ├── HCRC.ipynb
│   └── UCLSED.ipynb
├── main_dataset/
│   ├── DisTGranD/
│   ├── Humaid/
│   └── Humanaid/
├── scripts/
│   ├── build_bert_token_cache.py
│   └── download_nltk_resources.py
├── checkpoint_model/
├── metrics/
├── tests/
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/duongminhhieu16/PLM-EDGE.git
cd PLM-EDGE
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg
python scripts/download_nltk_resources.py
```

The main implementation requires a CUDA-enabled environment with compatible versions of PyTorch, DGL, and GPU-enabled FAISS.

## Datasets

The experiments use two disaster-related social media datasets:

- **DisTGranD** — An in-house dataset containing 2,901 annotated messages covering 29 event categories.
- **HumAID** — A publicly available dataset of human-annotated disaster-related tweets.

The notebooks expect the DisTGranD dataset at the following paths:

```text
main_dataset/DisTGranD/Gold_Dataset/Labeled_Tweet.csv
main_dataset/DisTGranD/clean_gold_distgrand.csv
```

Both files contain the same annotated records.

## Running PLM-EDGE

### Step 1. Generate BERT Token Embeddings

Generate the vocabulary embedding cache used for semantic graph expansion:

```bash
python scripts/build_bert_token_cache.py --output BERT_token_embeddings.csv
```

This step encodes the complete `bert-base-uncased` vocabulary and only needs to be performed once.

### Step 2. Run the Main Framework

Launch JupyterLab from the repository root:

```bash
jupyter lab
```

Open `PLM_EDGE.ipynb` to perform graph construction, semantic expansion, representation learning, clustering, and evaluation.

### Step 3. Run Baseline Experiments

The baseline and ablation notebooks are available in the repository root and the `advanced_baselines/` directory.

For advanced baselines, launch JupyterLab from their corresponding directory:

```bash
cd advanced_baselines
jupyter lab
```

## Baselines

| Method | Approach |
|---|---|
| TF-IDF | Statistical text representation |
| Word2Vec | Static word embeddings |
| LDA | Probabilistic topic modeling |
| BERT | Contextual text representation |
| BiLSTM | Bidirectional sequence modeling |
| GCN | Graph convolutional learning |
| KPGNN | Knowledge-preserving graph neural networks |
| HCRC | Graph contrastive learning |
| HISEvent | Structural entropy-based event detection |
| UCLSED | Uncertainty-guided graph learning |

## Ablation Studies

| Notebook | Description |
|---|---|
| `BERT.ipynb` | BERT-based message representations |
| `BERT_GAT.ipynb` | BERT representations with graph attention |
| `W2V_GAT.ipynb` | Word2Vec representations with graph attention |
| `PLM_EDGE.ipynb` | Proposed framework with semantic graph expansion |

## Evaluation Metrics

Clustering performance is evaluated using the following metrics:

- Adjusted Mutual Information (AMI)
- Normalized Mutual Information (NMI)
- Adjusted Rand Index (ARI)
- Pairwise F1-score

## Citation

If you use this work in your research, please cite our paper:

```bibtex
@article{duong_plmedge,
  title   = {Enhancing Situational Awareness for Disaster Event Detection with Graph Neural Networks and Pretrained Language Models},
  author  = {Duong, Hieu Minh and Nhan, Thuan and Gary, Todd and Levin, Eugene and Poudel, Khem and Nguyen, Long},
  journal = {ACM Transactions on Knowledge Discovery from Data},
  note    = {Accepted for publication}
}
```

## Contact

For questions regarding this work, please contact Hieu Minh Duong at hieu.duong@louisville.edu.
