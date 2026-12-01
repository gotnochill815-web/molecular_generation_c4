import os
import torch

from tqdm import tqdm

from config import (
    N_GENERATIONS,
    GENERATED_FILE,
    OUTPUT_DIR,
)

from model_generator import OlmoMoleculeGenerator


BATCH_SIZE = 100


def main():

    print("=" * 60)
    print("OLMo UNCONDITIONAL GENERATION")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable.")

    print("GPU:", torch.cuda.get_device_name(0))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    final_file = GENERATED_FILE
    partial_file = str(GENERATED_FILE) + ".partial"

    if final_file.exists():
        raise FileExistsError(
            f"{final_file} already exists. "
            "Move it before starting a new experiment."
        )

    # Resume from an interrupted run if a partial
    # generation file exists.
    completed = 0

    if os.path.exists(partial_file):
        with open(partial_file, "r") as f:
            completed = sum(1 for line in f if line.strip())

        if completed > N_GENERATIONS:
            raise RuntimeError("Partial file exceeds generation target.")

        print("Resuming from:", completed)

    print("\nLoading OLMo-7B...")
    generator = OlmoMoleculeGenerator()

    with open(partial_file, "a", encoding="utf-8") as f:

        with tqdm(
            total=N_GENERATIONS,
            initial=completed,
            desc="Generating molecules"
        ) as progress:

            while completed < N_GENERATIONS:

                current_batch = min(
                    BATCH_SIZE,
                    N_GENERATIONS - completed
                )

                smiles_batch = generator.generate(current_batch)

                if len(smiles_batch) != current_batch:
                    raise RuntimeError("Unexpected generation count.")

                for smi in smiles_batch:
                    f.write(smi + "\n")

                f.flush()
                os.fsync(f.fileno())

                completed += len(smiles_batch)
                progress.update(len(smiles_batch))

    os.replace(partial_file, final_file)

    print("\nGeneration completed!")
    print("Total molecules:", completed)
    print("Saved:", final_file)


if __name__ == "__main__":
    main()
