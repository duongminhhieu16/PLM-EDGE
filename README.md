# PLM-EDGE

Clean research implementation of **PLM-EDGE: Pre-trained Language Model-based Event Detection with Graph Expansion**.

`PLM_EDGE.ipynb` is the main framework supplied originally as `test_expansion(1).ipynb`. Its executable methodology is preserved exactly:

1. Encode messages and entities with fixed BERT-based encoders.
2. Extract named entities with spaCy.
3. Retrieve related vocabulary items with FAISS.
4. Construct an expanded heterogeneous message–entity graph.
5. Project the heterogeneous graph into a homogeneous message graph.
6. Learn message representations with a multi-head GAT and contrastive loss.
7. Cluster learned embeddings with K-means for event detection.

## Repository structure

```text
PLM-EDGE-verified/
├── PLM_EDGE.ipynb                     # Main framework with graph expansion
├── baselines.ipynb                    # TF-IDF, Word2Vec, LDA, BERT, BiLSTM
├── BERT.ipynb                         # Standalone BERT baseline
├── BERT_GAT.ipynb                     # BERT + GAT ablation
├── W2V_GAT.ipynb                      # Word2Vec + GAT ablation
├── GCN.ipynb                          # Supplied graph baseline
├── legacy_combined_experiments.ipynb  # Original LLM.ipynb; includes KPGNN-related code
├── advanced_baselines/
│   ├── HISEvent.ipynb
│   ├── HCRC.ipynb
│   └── UCLSED.ipynb
├── main_dataset/
│   └── DisTGranD/
│       ├── Gold_Dataset/Labeled_Tweet.csv
│       └── clean_gold_distgrand.csv
├── scripts/
│   ├── build_bert_token_cache.py
│   └── download_nltk_resources.py
├── tests/
│   └── test_repository.py
├── CODE_AUDIT.md
├── METHODOLOGY_AUDIT.md
├── LOGIC_VERIFICATION.json
├── VALIDATION.md
└── requirements.txt
```

## Installation

A CUDA environment is recommended because the supplied main implementation uses GPU FAISS and DGL mini-batch training.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg
python scripts/download_nltk_resources.py
```

Install DGL and FAISS builds compatible with the local CUDA and PyTorch versions.

## Data

The provided In-house dataset is available at both filenames referenced by the notebooks:

```text
main_dataset/DisTGranD/Gold_Dataset/Labeled_Tweet.csv
main_dataset/DisTGranD/clean_gold_distgrand.csv
```

Both files contain the same 2,901 records and eight columns.

## Build the BERT token cache

The main notebook loads `BERT_token_embeddings.csv` from the repository root. Generate it once with:

```bash
python scripts/build_bert_token_cache.py --output BERT_token_embeddings.csv
```

This encodes the complete `bert-base-uncased` vocabulary and can require substantial time and storage.

## Run the main framework

Launch Jupyter from the repository root so the original relative paths remain valid:

```bash
jupyter lab
```

Open `PLM_EDGE.ipynb` and run cells in order.

The three notebooks in `advanced_baselines/` retain their original `../main_dataset/...` paths. Run them with that directory as the working directory:

```bash
cd advanced_baselines
jupyter lab
```

## Baselines

| Baseline | Family | Representation | Model |
|---|---|---|---|
| TF-IDF | Sparse lexical | TF-IDF message vectors | K-means |
| Word2Vec | Static semantic | Mean word embeddings | K-means |
| LDA | Topic modeling | Topic-distribution vectors | K-means |
| BERT | Pre-trained language model | Fixed contextual message embeddings | K-means |
| BiLSTM | Neural sequence | Learned sequence embeddings | BiLSTM followed by K-means |
| GCN | Graph neural network | Message graph and initial message features | Supplied graph model |
| KPGNN | Incremental graph neural network | Word2Vec message features and message graph | KPGNN-related experiment retained in the legacy notebook |
| HCRC | Graph contrastive learning | Node- and graph-level contrastive representations | Reinforced incremental clustering |
| HISEvent | Structural-entropy clustering | Attribute and semantic message graph | Hierarchical structural-entropy minimization |
| UCLSED | Uncertainty-guided graph learning | Multi-view graph embeddings and evidential uncertainty | UCLSED event detector |

## Logic preservation

All ten cleaned notebooks were compared against the ten supplied notebooks at the Python AST level after excluding docstrings, comments, notebook outputs, and notebook-only shell/magic commands. All **1,682 executable statements match exactly**. Details and hashes are recorded in `LOGIC_VERIFICATION.json`.
