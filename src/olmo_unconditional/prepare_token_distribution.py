import csv
import json
from collections import Counter

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

from config import (
    MODEL_PATH,
    REFERENCE_DATASET_PATH,
    SMILES_COLUMN,
    EXPECTED_REFERENCE_ROWS,
    TOKEN_DISTRIBUTION_FILE,
    TOKEN_SUMMARY_FILE,
    TRUST_REMOTE_CODE,
)

BATCH_SIZE = 1024


def main():

    print("=" * 60)
    print("OLMo UNCONDITIONAL GENERATION")
    print("Preparing GuacaMol first-token distribution")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_PATH}"
        )

    if not REFERENCE_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {REFERENCE_DATASET_PATH}"
        )

    # Load local OLMo tokenizer only.
    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        trust_remote_code=TRUST_REMOTE_CODE
    )

    print("Tokenizer loaded.")

    counter = Counter()

    batch = []
    total_rows = 0
    valid_smiles_rows = 0
    tokenized_molecules = 0

    def process_batch(smiles_batch):

        nonlocal tokenized_molecules

        if not smiles_batch:
            return

        encoded = tokenizer(
            smiles_batch,
            add_special_tokens=False,
            padding=False,
            truncation=False
        )

        for ids in encoded["input_ids"]:

            if len(ids):
                counter[ids[0]] += 1
                tokenized_molecules += 1

    # Stream the complete merged CSV.
    print("\nReading GuacaMol dataset...")

    with open(
        REFERENCE_DATASET_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        if SMILES_COLUMN not in reader.fieldnames:
            raise ValueError(
                f"Column '{SMILES_COLUMN}' not found. "
                f"Available columns: {reader.fieldnames}"
            )

        for row in tqdm(
            reader,
            total=EXPECTED_REFERENCE_ROWS,
            desc="Processing molecules",
            unit="mol"
        ):

            total_rows += 1

            smi = (row.get(SMILES_COLUMN) or "").strip()

            if not smi:
                continue

            valid_smiles_rows += 1
            batch.append(smi)

            if len(batch) >= BATCH_SIZE:

                process_batch(batch)
                batch.clear()

        # Process remaining molecules.
        process_batch(batch)

    if not counter:
        raise RuntimeError(
            "No first tokens were collected."
        )

    # Construct token probability distribution.
    token_ids = np.array(
        list(counter.keys()),
        dtype=np.int64
    )

    counts = np.array(
        list(counter.values()),
        dtype=np.int64
    )

    probs = counts / counts.sum()

    # Save distribution.
    np.savez_compressed(
        TOKEN_DISTRIBUTION_FILE,
        token_ids=token_ids,
        counts=counts,
        probs=probs
    )

    # Display most frequent starting tokens.
    top = sorted(
        counter.items(),
        key=lambda x: x[1],
        reverse=True
    )[:30]

    print("\nTop 30 first tokens:")

    top_tokens = []

    for tid, count in top:

        decoded = tokenizer.decode([tid])

        print(
            repr(decoded),
            "Token ID:", tid,
            "Count:", count
        )

        top_tokens.append({
            "token_id": int(tid),
            "token": decoded,
            "count": int(count)
        })

    # Save summary.
    summary = {
        "model_tokenizer": str(MODEL_PATH),
        "reference_dataset": str(REFERENCE_DATASET_PATH),
        "total_rows": total_rows,
        "nonempty_smiles": valid_smiles_rows,
        "tokenized_molecules": tokenized_molecules,
        "unique_first_tokens": len(counter),
        "total_token_counts": int(counts.sum()),
        "top_30_tokens": top_tokens
    }

    with open(TOKEN_SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 60)
    print("TOKEN DISTRIBUTION COMPLETED")
    print("=" * 60)

    print("Total CSV records:", total_rows)
    print("Non-empty SMILES:", valid_smiles_rows)
    print("Tokenized molecules:", tokenized_molecules)
    print("Unique first tokens:", len(counter))
    print("Probability sum:", probs.sum())

    print("\nSaved:")
    print(TOKEN_DISTRIBUTION_FILE)
    print(TOKEN_SUMMARY_FILE)


if __name__ == "__main__":
    main()
