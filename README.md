
# ChemBERTa-3 Unconstrained Molecular Generation

Unconstrained molecular generation using the ChemBERTa-3 MoLFormer
masked language model and the GuacaMol v1 training dataset.

## Model

-   **Hugging Face model:** `DeepChem/MoLFormer-c3-1.1B`
-   **Architecture:** `MolformerForMaskedLM`
-   **Model loading:** `AutoModelForMaskedLM` with
    `trust_remote_code=True`
-   **Custom model code revision:** `a14249e`
-   **Tokenizer:** Hugging Face Tokenizers backend, loaded directly from
    `tokenizer.json`
-   **Mask token ID:** `3`
-   **Vocabulary size:** `2362`

## Dataset

GuacaMol v1 training dataset.

The generation script automatically downloads the dataset from:

`https://ndownloader.figshare.com/files/13612760`

The downloaded file is stored at `data/guacamol_train.smi`.

## Generation Method

Molecular generation uses iterative masked-token mutation.

1.  A fixed seed pool of 1,000 molecules is sampled from the GuacaMol
    training dataset.
2.  Each generation chain starts with a molecule selected using the
    following probabilities:
    -   50% probability of selecting from the fixed seed pool.
    -   50% probability of selecting from the complete training dataset.
3.  For each mutation step, a random internal token is masked.
4.  The masked language model predicts token probabilities at the masked
    position.
5.  The top-k candidate tokens are obtained with `k = 10`.
6.  The highest-probability token (top-1) is selected for the mutation.
7.  Each chain performs 10 mutation steps.
8.  Mutations are accepted unconditionally. No chemical validity or
    property-based filtering is applied.

Invalid molecules and duplicate molecules are retained in the generated
output.

## Experiment Configuration

  Parameter                                                         Value
  ------------------------------------ ----------------------------------
  Number of generated molecules                                    10,000
  Seed pool size                                                    1,000
  Mutation steps per chain                                             10
  Top-k                                                                10
  Seed pool selection probability                                    0.50
  Full dataset selection probability                                 0.50
  Random seed                                                          42
  Save interval                                                        10
  Device                                 CUDA if available, otherwise CPU

## Installation

Create and activate a Python environment, then install the dependencies:

``` bash
pip install -r chemberta3_generation/requirements.txt
```

## Download the Model

Run from the repository root:

``` bash
python chemberta3_generation/scripts/download_model.py
```

## Test Model Loading

``` bash
python chemberta3_generation/scripts/test_model_loading.py
```

## Run Generation

``` bash
python chemberta3_generation/scripts/generate_unconstrained.py
```

## Directory Structure

``` text
chemberta3_generation/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── download_model.py
│   ├── generate_unconstrained.py
│   └── test_model_loading.py
├── models/
│   └── chemberta3_molformer_1.1B/
├── data/
│   └── guacamol_train.smi
└── outputs/
    ├── generated_smiles_10k.txt
    └── generated_progress_10k.txt
```

Model weights, downloaded datasets, and generated outputs are excluded
from Git tracking through `.gitignore`.
