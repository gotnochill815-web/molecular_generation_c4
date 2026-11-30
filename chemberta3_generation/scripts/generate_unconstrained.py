# ============================================================
# Unconstrained Molecular Generation with ChemBERTa-3
# Dataset: GuacaMol v1 Training Set
# ============================================================

import os
import random
import numpy as np
import torch

from tokenizers import Tokenizer
from transformers import AutoModelForMaskedLM
from rdkit import Chem, DataStructs
from rdkit import RDLogger

# ============================================================
# Experiment Configuration
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "chemberta3_molformer_1.1B")

DATASET_URL = "https://ndownloader.figshare.com/files/13612760"
DATASET_PATH = os.path.join(PROJECT_DIR, "data", "guacamol_train.smi")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
GENERATED_PATH = os.path.join(
    OUTPUT_DIR, "generated_smiles_10k.txt"
)
PROGRESS_PATH = os.path.join(
    OUTPUT_DIR, "generated_progress_10k.txt"
)

# Generation parameters
NUM_SEEDS = 1000
NUM_GENERATED = 10000
CHAIN_STEPS = 10
TOP_K = 10

# Seed selection probabilities
SEED_POOL_PROBABILITY = 0.50
FULL_DATASET_PROBABILITY = 0.50

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# RDKit logging
RDLogger.DisableLog("rdApp.*")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)

print("Configuration loaded.")
print("Model:", MODEL_PATH)
print("Dataset:", DATASET_PATH)
print("Device:", DEVICE)
print("Generation target:", NUM_GENERATED)
print("Mutation steps:", CHAIN_STEPS)
print("Top-k:", TOP_K)


# ============================================================
# Section 2: Load Tokenizer and Masked Language Model
# ============================================================

print("\nLoading tokenizer...")

tokenizer = Tokenizer.from_file(
    os.path.join(MODEL_PATH, "tokenizer.json")
)

MASK_TOKEN_ID = tokenizer.token_to_id("<mask>")

assert MASK_TOKEN_ID == 3, (
    f"Unexpected MASK token ID: {MASK_TOKEN_ID}"
)

assert tokenizer.get_vocab_size() == 2362, (
    f"Unexpected tokenizer vocabulary size: {tokenizer.get_vocab_size()}"
)

print("Tokenizer loaded successfully.")

print("\nLoading masked language model...")

model = AutoModelForMaskedLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    code_revision="a14249e",
    local_files_only=True
)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# Model information
print("\nModel Information:")
print("Model class:", model.__class__.__name__)
print("Model type:", model.config.model_type)
print("Vocabulary size:", model.config.vocab_size)
print("Tokenizer vocabulary size:", tokenizer.get_vocab_size())
print("Mask token:", tokenizer.id_to_token(MASK_TOKEN_ID))
print("Mask token ID:", MASK_TOKEN_ID)
print("Device:", DEVICE)

print(
    "Total parameters:",
    sum(parameter.numel() for parameter in model.parameters())
)


# ============================================================
# Section 3: Download and Load GuacaMol Dataset
# ============================================================

import requests

print("\nDownloading GuacaMol v1 training dataset...")

if not os.path.exists(DATASET_PATH):
    response = requests.get(DATASET_URL, timeout=300)
    response.raise_for_status()

    with open(DATASET_PATH, "wb") as f:
        f.write(response.content)

    print("Dataset downloaded successfully.")
else:
    print("Dataset already exists. Skipping download.")

print("\nLoading GuacaMol SMILES...")

with open(DATASET_PATH, "r") as f:
    guacamol_smiles = [
        line.strip()
        for line in f
        if line.strip()
    ]

print("Dataset loaded successfully.")
print("Total SMILES:", len(guacamol_smiles))
print("First 5 SMILES:")

for smiles in guacamol_smiles[:5]:
    print(smiles)


# ============================================================
# Section 4: Seed Pool and Seed Selection
# ============================================================

print("\nCreating seed pool...")

seed_pool = random.sample(
    guacamol_smiles,
    NUM_SEEDS
)

print("Seed pool created successfully.")
print("Number of seed molecules:", len(seed_pool))


def select_seed():
    """
    Select a starting molecule for a generation chain.

    50% probability: select from the fixed seed pool.
    50% probability: select from the complete GuacaMol dataset.
    """

    if random.random() < SEED_POOL_PROBABILITY:
        return random.choice(seed_pool)

    return random.choice(guacamol_smiles)


print("\nTesting seed selection:")

for i in range(5):
    seed = select_seed()
    print(f"Seed {i + 1}: {seed}")


# ============================================================
# Section 5: Unconstrained Mutation Proposal

def propose_mutation(smiles, model, tokenizer, device, top_k=10):

    # Encode using the verified tokenizer backend
    encoded = tokenizer.encode(
        smiles,
        add_special_tokens=True
    )

    input_ids = torch.tensor(
        [encoded.ids],
        dtype=torch.long,
        device=device
    )

    seq_len = input_ids.shape[1]

    valid_positions = list(range(1, seq_len - 1))

    if not valid_positions:
        return smiles

    pos = random.choice(valid_positions)

    # Mask one token
    input_ids[0, pos] = MASK_TOKEN_ID

    with torch.no_grad():
        outputs = model(input_ids=input_ids)

    logits = outputs.logits[0, pos]
    probs = torch.softmax(logits, dim=-1)

    topk = torch.topk(probs, k=top_k)

    # Preserve existing top-1 selection strategy
    idx = topk.indices[0].item()

    # Replace masked token with predicted token
    input_ids[0, pos] = idx

    # Decode using the verified tokenizer backend
    new_smiles = tokenizer.decode(
        input_ids[0].tolist(),
        skip_special_tokens=True
    )

    return new_smiles


# ============================================================
# Section 6: Unconstrained Mutation Chain
# ============================================================

def run_gibbs_chain(
    start_smiles,
    model,
    tokenizer,
    device,
    steps=CHAIN_STEPS
):
    """
    Run an iterative masked-token mutation chain.

    Every proposed mutation is accepted unconditionally.
    No chemical validity or molecular property constraints.
    """

    current = start_smiles
    trajectory = [current]

    for _ in range(steps):

        proposal = propose_mutation(
            current,
            model,
            tokenizer,
            device,
            top_k=TOP_K
        )

        # Accept every proposed mutation
        current = proposal

        trajectory.append(current)

    return trajectory


# ============================================================
# Section 7: Unconstrained Molecular Generation
# ============================================================

SAVE_INTERVAL = 10

generated = []
attempts = 0

print("\nStarting unconstrained molecular generation...")
print("Total generation attempts:", NUM_GENERATED)

for attempt in range(NUM_GENERATED):
    attempts += 1
    seed = select_seed()

    trajectory = run_gibbs_chain(
        seed, model, tokenizer, DEVICE, steps=CHAIN_STEPS
    )

    final_smiles = trajectory[-1]
    generated.append(final_smiles)

    if attempts % SAVE_INTERVAL == 0:
        with open(PROGRESS_PATH, "w") as f:
            f.write("\n".join(generated) + "\n")

    print(f"Attempts: {attempts}/{NUM_GENERATED}")

with open(GENERATED_PATH, "w") as f:
    f.write("\n".join(generated) + "\n")

print("\nGeneration finished.")
print("Total generation attempts:", attempts)
print("Total generated outputs:", len(generated))
print("Saved to:", GENERATED_PATH)


# ============================================================


# ============================================================
# Section 8: Validity, Uniqueness, and Novelty Evaluation
# ============================================================

def canonicalize_smiles(smiles):
    """
    Convert a valid SMILES string into canonical SMILES.
    Return None if the SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return Chem.MolToSmiles(mol, canonical=True)


def evaluate_validity(smiles_list):
    """
    Validity = number of valid generated SMILES /
               total number of generated SMILES.
    """
    valid_smiles = []
    canonical_smiles = []

    for smiles in smiles_list:
        canonical = canonicalize_smiles(smiles)

        if canonical is not None:
            valid_smiles.append(smiles)
            canonical_smiles.append(canonical)

    score = (
        len(valid_smiles) / len(smiles_list)
        if smiles_list else 0.0
    )

    return score, valid_smiles, canonical_smiles


def evaluate_novelty(canonical_generated, reference_smiles):
    """
    Novelty = generated canonical molecules absent from
              the canonical reference dataset /
              distinct generated canonical molecules.
    """
    reference_canonical = {
        canonicalize_smiles(s)
        for s in reference_smiles
    }

    reference_canonical.discard(None)

    generated_unique = set(canonical_generated)

    novel_molecules = generated_unique - reference_canonical

    score = (
        len(novel_molecules) / len(generated_unique)
        if generated_unique else 0.0
    )

    return score


# Evaluate all generation attempts, including duplicate strings
validity_score, valid_generated, canonical_generated = (
    evaluate_validity(generated)
)

uniqueness_score = (
    len(set(canonical_generated)) / len(canonical_generated)
    if canonical_generated else 0.0
)

novelty_score = evaluate_novelty(
    canonical_generated,
    guacamol_smiles
)

print("\nCore Evaluation Metrics")
print("-----------------------")
print("Total generated attempts:", len(generated))
print("Valid generated molecules:", len(valid_generated))
print("Distinct canonical molecules:", len(set(canonical_generated)))
print(f"Validity   : {validity_score:.4f}")
print(f"Uniqueness : {uniqueness_score:.4f}")
print(f"Novelty    : {novelty_score:.4f}")


# ============================================================
# Section 9: Internal Diversity
# ============================================================

from rdkit.Chem import AllChem


def calculate_internal_diversity(canonical_smiles, sample_size=1000):
    """
    Internal diversity = 1 - average pairwise Tanimoto similarity.

    Uses Morgan fingerprints (radius=2, equivalent to ECFP4).
    A maximum of 1000 unique valid molecules is sampled
    to control the O(n^2) computation cost.
    """

    unique_smiles = list(set(canonical_smiles))

    if len(unique_smiles) < 2:
        return 0.0

    if len(unique_smiles) > sample_size:
        sampled_smiles = random.sample(unique_smiles, sample_size)
    else:
        sampled_smiles = unique_smiles

    fingerprints = []

    for smiles in sampled_smiles:
        mol = Chem.MolFromSmiles(smiles)

        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                radius=2,
                nBits=2048
            )
            fingerprints.append(fp)

    if len(fingerprints) < 2:
        return 0.0

    similarities = []

    for i in range(len(fingerprints)):
        for j in range(i + 1, len(fingerprints)):
            similarity = DataStructs.TanimotoSimilarity(
                fingerprints[i],
                fingerprints[j]
            )
            similarities.append(similarity)

    return 1.0 - (sum(similarities) / len(similarities))


internal_diversity_score = calculate_internal_diversity(
    canonical_generated,
    sample_size=1000
)

print(f"Internal Diversity: {internal_diversity_score:.4f}")

