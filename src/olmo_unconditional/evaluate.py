import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
from tqdm import tqdm

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.ML.Descriptors import MoleculeDescriptors

from scipy.stats import gaussian_kde, entropy

from config import (
    REFERENCE_DATASET_PATH,
    SMILES_COLUMN,
    GENERATED_FILE,
    METRICS_FILE,
    OUTPUT_DIR,
)

from model_generator import OlmoMoleculeGenerator

RDLogger.DisableLog("rdApp.*")

N_SAMPLES = 10000
REFERENCE_SEED = 42

DESCRIPTORS = [
    "BertzCT",
    "MolLogP",
    "MolWt",
    "TPSA",
    "NumHAcceptors",
    "NumHDonors",
    "NumRotatableBonds",
    "NumAliphaticRings",
    "NumAromaticRings",
]


# ============================================================
# BASIC CHEMISTRY: MATCHES GUACAMOL
# ============================================================

def is_valid(smiles):
    if not smiles:
        return False

    mol = Chem.MolFromSmiles(smiles)

    return mol is not None and mol.GetNumAtoms() > 0


def canonicalize(smiles, include_stereocenters=True):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return Chem.MolToSmiles(
        mol,
        isomericSmiles=include_stereocenters
    )


def canonicalize_list(smiles_list, include_stereocenters=True):
    seen = set()
    result = []

    for smiles in smiles_list:
        canonical = canonicalize(
            smiles,
            include_stereocenters=include_stereocenters
        )

        if canonical is not None and canonical not in seen:
            seen.add(canonical)
            result.append(canonical)

    return result


def save_smiles(smiles, filename):
    with open(filename, "w", encoding="utf-8") as f:
        for smi in smiles:
            f.write(smi + "\n")


# ============================================================
# DATA LOADING
# ============================================================

def load_reference_smiles():

    smiles = []

    print("\nLoading merged GuacaMol reference dataset...")

    with open(
        REFERENCE_DATASET_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        if SMILES_COLUMN not in reader.fieldnames:
            raise ValueError(
                f"Missing column {SMILES_COLUMN}"
            )

        for row in tqdm(
            reader,
            desc="Reference molecules"
        ):
            smi = (row.get(SMILES_COLUMN) or "").strip()

            if smi:
                smiles.append(smi)

    print("Reference molecules:", len(smiles))

    return smiles


def get_random_subset(dataset, subset_size, seed=42):

    if len(dataset) < subset_size:
        raise ValueError(
            f"Reference dataset too small: "
            f"{len(dataset)} < {subset_size}"
        )

    # Reproduce GuacaMol get_random_subset().
    rng_state = np.random.get_state()

    np.random.seed(seed)

    subset = np.random.choice(
        dataset,
        subset_size,
        replace=False
    )

    np.random.set_state(rng_state)

    return list(subset)


# ============================================================
# GENERATION SAMPLING: GUACAMOL SAMPLING HELPERS
# ============================================================

def sample_valid_molecules(
    model,
    number_molecules,
    max_tries=10
):

    max_samples = max_tries * number_molecules

    number_already_sampled = 0
    valid_molecules = []

    while (
        len(valid_molecules) < number_molecules
        and number_already_sampled < max_samples
    ):

        remaining = number_molecules - len(valid_molecules)

        samples = model.generate(remaining)

        if len(samples) != remaining:
            raise RuntimeError(
                "Generator returned an unexpected number of samples."
            )

        number_already_sampled += remaining

        valid_molecules.extend(
            smi for smi in samples if is_valid(smi)
        )

    return valid_molecules[:number_molecules], number_already_sampled


def sample_unique_molecules(
    model,
    number_molecules,
    max_tries=10
):

    max_samples = max_tries * number_molecules

    number_already_sampled = 0

    unique_list = []
    unique_set = set()

    while (
        len(unique_list) < number_molecules
        and number_already_sampled < max_samples
    ):

        remaining = number_molecules - len(unique_list)

        samples = model.generate(remaining)

        if len(samples) != remaining:
            raise RuntimeError(
                "Generator returned an unexpected number of samples."
            )

        number_already_sampled += remaining

        for smiles in samples:

            # Official sampler retains stereochemistry here.
            canonical = canonicalize(
                smiles,
                include_stereocenters=True
            )

            if canonical is not None and canonical not in unique_set:

                unique_set.add(canonical)
                unique_list.append(canonical)

                if len(unique_list) == number_molecules:
                    break

    return unique_list, number_already_sampled


# ============================================================
# 1. VALIDITY
# ============================================================

def calculate_validity(generated):

    valid = [
        smi for smi in generated
        if is_valid(smi)
    ]

    return {
        "score": len(valid) / N_SAMPLES,
        "number_samples": len(generated),
        "number_valid": len(valid),
    }, valid


# ============================================================
# 2. UNIQUENESS
# ============================================================

def calculate_uniqueness(model):

    valid, attempts = sample_valid_molecules(
        model,
        N_SAMPLES,
        max_tries=10
    )

    # Official uniqueness removes stereochemistry.
    unique = canonicalize_list(
        valid,
        include_stereocenters=False
    )

    save_smiles(
        valid,
        OUTPUT_DIR / "uniqueness_valid_samples.smi"
    )

    return {
        "score": len(unique) / N_SAMPLES,
        "number_samples_requested": N_SAMPLES,
        "number_valid": len(valid),
        "number_unique": len(unique),
        "number_generation_attempts": attempts,
    }


# ============================================================
# 3. NOVELTY
# ============================================================

def calculate_novelty(model, reference_canonical):

    generated_unique, attempts = sample_unique_molecules(
        model,
        N_SAMPLES,
        max_tries=2
    )

    # Official novelty comparison ignores stereochemistry.
    generated_no_stereo = set(
        canonicalize_list(
            generated_unique,
            include_stereocenters=False
        )
    )

    novel = generated_no_stereo.difference(
        reference_canonical
    )

    save_smiles(
        generated_unique,
        OUTPUT_DIR / "novelty_unique_samples.smi"
    )

    return {
        "score": len(novel) / N_SAMPLES,
        "number_samples_requested": N_SAMPLES,
        "number_unique_after_stereo_removal": len(generated_no_stereo),
        "number_novel": len(novel),
        "number_in_reference": len(
            generated_no_stereo.intersection(reference_canonical)
        ),
        "number_generation_attempts": attempts,
    }


# ============================================================
# PHYSICOCHEMICAL DESCRIPTORS
# ============================================================

def calculate_descriptors(smiles_list):

    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(
        DESCRIPTORS
    )

    output = []

    for smi in tqdm(
        smiles_list,
        desc="Calculating descriptors"
    ):

        mol = Chem.MolFromSmiles(smi)

        if mol is None:
            continue

        values = np.asarray(
            calculator.CalcDescriptors(mol),
            dtype=np.float64
        )

        values[~np.isfinite(values)] = 0.0

        output.append(values)

    if not output:
        raise RuntimeError("No valid molecular descriptors calculated.")

    return np.asarray(output)


# ============================================================
# KL DIVERGENCE
# ============================================================

def continuous_kldiv(baseline, sampled):

    baseline = np.asarray(baseline)
    sampled = np.asarray(sampled)

    kde_p = gaussian_kde(baseline)
    kde_q = gaussian_kde(sampled)

    x_eval = np.linspace(
        min(baseline.min(), sampled.min()),
        max(baseline.max(), sampled.max()),
        num=1000
    )

    p = kde_p(x_eval) + 1e-10
    q = kde_q(x_eval) + 1e-10

    return float(entropy(p, q))


def discrete_kldiv(baseline, sampled):

    p, bins = np.histogram(
        baseline,
        bins=10,
        density=True
    )

    q, _ = np.histogram(
        sampled,
        bins=bins,
        density=True
    )

    p = p + 1e-10
    q = q + 1e-10

    return float(entropy(p, q))


# ============================================================
# INTERNAL ECFP4 SIMILARITY
# ============================================================

def calculate_max_internal_similarities(smiles_list):

    mols = [
        Chem.MolFromSmiles(smi)
        for smi in smiles_list
    ]

    mols = [mol for mol in mols if mol is not None]

    fps = [
        AllChem.GetMorganFingerprintAsBitVect(
            mol,
            2,
            4096
        )
        for mol in mols
    ]

    n = len(fps)
    max_similarities = np.zeros(n, dtype=np.float64)

    # Equivalent to the maximum of each row in
    # GuacaMol's symmetric pairwise similarity matrix,
    # with the diagonal set to zero.

    for i in tqdm(
        range(1, n),
        desc="Internal ECFP4 similarity"
    ):

        sims = DataStructs.BulkTanimotoSimilarity(
            fps[i],
            fps[:i]
        )

        if sims:

            sims = np.asarray(
                sims,
                dtype=np.float64
            )

            max_similarities[i] = sims.max()

            max_similarities[:i] = np.maximum(
                max_similarities[:i],
                sims
            )

    return max_similarities


def calculate_kldiv(model, reference_subset):

    print("\nSampling unique molecules for KL...")

    generated, attempts = sample_unique_molecules(
        model,
        N_SAMPLES,
        max_tries=2
    )

    # As in the official implementation.
    generated = list(set(
        canonicalize_list(
            generated,
            include_stereocenters=False
        )
    ))

    save_smiles(
        generated,
        OUTPUT_DIR / "kldiv_unique_samples.smi"
    )

    # Official GuacaMol KL reference preprocessing:
    # canonicalize without stereochemistry and remove duplicates.
    reference_unique = list(set(
        canonicalize_list(
            reference_subset,
            include_stereocenters=False
        )
    ))

    reference_desc = calculate_descriptors(
        reference_unique
    )

    generated_desc = calculate_descriptors(
        generated
    )

    kldivs = {}

    # Continuous descriptors: KDE.
    for i, name in enumerate(DESCRIPTORS[:4]):

        kldivs[name] = continuous_kldiv(
            reference_desc[:, i],
            generated_desc[:, i]
        )

    # Discrete descriptors: 10-bin histograms.
    for i, name in enumerate(DESCRIPTORS[4:], start=4):

        kldivs[name] = discrete_kldiv(
            reference_desc[:, i],
            generated_desc[:, i]
        )

    # Maximum internal ECFP4 similarity distributions.
    reference_sim = calculate_max_internal_similarities(
        reference_unique
    )

    generated_sim = calculate_max_internal_similarities(
        generated
    )

    kldivs["internal_similarity"] = continuous_kldiv(
        reference_sim,
        generated_sim
    )

    transformed = {
        name: float(np.exp(-value))
        for name, value in kldivs.items()
    }

    score = float(np.mean(list(transformed.values())))

    return {
        "score": score,
        "number_samples_requested": N_SAMPLES,
        "number_generated_unique": len(generated),
        "number_generation_attempts": attempts,
        "kl_divergences": kldivs,
        "transformed_scores": transformed,
    }


# ============================================================
# 5. FRECHET CHEMNET DISTANCE
# ============================================================

def calculate_fcd(model, reference_subset):

    import fcd
    import torch

    print("\\nLoading pretrained ChemNet (PyTorch)...")

    # FCD 1.2.2 includes the pretrained ChemNet .pt weights.
    chemnet = fcd.load_ref_model()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("ChemNet device:", device)

    def distribution_stats(smiles):

        canonical = fcd.canonical_smiles(smiles)

        if len(canonical) < 2:
            raise RuntimeError(
                "Fewer than two valid molecules for FCD."
            )

        activations = fcd.get_predictions(
            chemnet,
            canonical,
            batch_size=128,
            n_jobs=1,
            device=device
        )

        mu = np.mean(activations, axis=0)
        cov = np.cov(activations.T)

        return mu, cov

    # Sample exactly as GuacaMol: up to 10 attempts per
    # required valid molecule.
    print("\\nSampling valid molecules for FCD...")

    generated_valid, attempts = sample_valid_molecules(
        model,
        N_SAMPLES,
        max_tries=10
    )

    save_smiles(
        generated_valid,
        OUTPUT_DIR / "fcd_valid_samples.smi"
    )

    if len(generated_valid) < 2:
        raise RuntimeError(
            "Not enough valid molecules to calculate FCD."
        )

    print("Reference molecules:", len(reference_subset))
    print("Generated valid molecules:", len(generated_valid))

    mu_ref, cov_ref = distribution_stats(reference_subset)
    mu_gen, cov_gen = distribution_stats(generated_valid)

    raw_fcd = float(
        fcd.calculate_frechet_distance(
            mu1=mu_ref,
            mu2=mu_gen,
            sigma1=cov_ref,
            sigma2=cov_gen
        )
    )

    score = float(np.exp(-0.2 * raw_fcd))

    return {
        "score": score,
        "raw_fcd": raw_fcd,
        "number_reference_molecules": len(reference_subset),
        "number_generated_valid": len(generated_valid),
        "number_generation_attempts": attempts,
        "fcd_package_version": getattr(fcd, "__version__", "unknown"),
        "chemnet_device": device,
    }




# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("GUACAMOL DISTRIBUTION-LEARNING BENCHMARK")
    print("=" * 65)

    # Load reference data.
    reference = load_reference_smiles()

    # The same seed and source list are used for
    # both KLDivBenchmark and FrechetBenchmark.
    # Therefore, their selected reference subset is identical.
    reference_subset = get_random_subset(
        reference,
        N_SAMPLES,
        seed=REFERENCE_SEED
    )

    save_smiles(
        reference_subset,
        OUTPUT_DIR / "reference_subset_10k.smi"
    )

    # Canonicalize complete reference for novelty.
    print("\nCanonicalizing full reference for novelty...")

    reference_canonical = set()

    for smi in tqdm(
        reference,
        desc="Canonicalizing reference"
    ):

        can = canonicalize(
            smi,
            include_stereocenters=False
        )

        if can is not None:
            reference_canonical.add(can)

    print(
        "Unique canonical reference molecules:",
        len(reference_canonical)
    )

    # Load the 10K unconditional generation output.
    with open(GENERATED_FILE, "r", encoding="utf-8") as f:
        initial_generated = [
            line.strip()
            for line in f
            if line.strip()
        ]

    if len(initial_generated) != N_SAMPLES:
        raise ValueError(
            f"Validity requires exactly {N_SAMPLES} generated "
            f"molecules. Found {len(initial_generated)}."
        )

    results = {
        "benchmark": "GuacaMol distribution-learning (Validity, Uniqueness, Novelty)",
        "benchmark_version": "v1",
        "implementation_reference": "BenevolentAI/guacamol",
        "reference_adaptation": "Complete GuacaMol train + validation",
        "reference_dataset": str(REFERENCE_DATASET_PATH),
        "number_reference_records": len(reference),
        "number_unique_canonical_reference": len(reference_canonical),
        "number_requested_per_benchmark": N_SAMPLES,
        "reference_sample_seed": REFERENCE_SEED,
        "reference_sample_size": N_SAMPLES,
        "scores": {},
    }

    # 1. Validity: exactly 10K initial generated outputs.
    print("\n[1/3] VALIDITY")

    validity, valid_initial = calculate_validity(
        initial_generated
    )

    save_smiles(
        valid_initial,
        OUTPUT_DIR / "valid_10k.smi"
    )

    results["scores"]["Validity"] = validity
    save_results(results)

    print(json.dumps(validity, indent=2))

    # Load OLMo generator once and reuse it.
    print("\nInitializing OLMo generator...")

    model = OlmoMoleculeGenerator()

    # 2. Uniqueness.
    print("\n[2/3] UNIQUENESS")

    uniqueness = calculate_uniqueness(model)

    results["scores"]["Uniqueness"] = uniqueness
    save_results(results)

    print(json.dumps(uniqueness, indent=2))

    # 3. Novelty.
    print("\n[3/3] NOVELTY")

    novelty = calculate_novelty(
        model,
        reference_canonical
    )

    results["scores"]["Novelty"] = novelty
    save_results(results)

    print(json.dumps(novelty, indent=2))

    results["total_evaluation_seconds"] = (
        time.time() - start_time
    )

    save_results(results)

    print("\n" + "=" * 65)
    print("GUACAMOL DISTRIBUTION-LEARNING RESULTS")
    print("=" * 65)

    for name, value in results["scores"].items():

        print("\n", name)

        if "score" in value:
            print("Score:", value["score"])
        else:
            print("Status:", value["status"])

    print("\nFull results:", METRICS_FILE)


if __name__ == "__main__":
    main()
