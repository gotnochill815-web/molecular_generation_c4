import numpy as np
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

from config import (
    MODEL_PATH,
    TOKEN_DISTRIBUTION_FILE,
    TEMPERATURE,
    MAX_NEW_TOKENS,
    DO_SAMPLE,
    USE_CACHE,
    TRUST_REMOTE_CODE,
)


class OlmoMoleculeGenerator:

    def __init__(self):

        print("Loading first-token distribution...")

        distribution = np.load(TOKEN_DISTRIBUTION_FILE)

        self.token_ids = distribution["token_ids"]
        self.probs = distribution["probs"]

        if not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("Invalid token probability distribution")

        print("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH),
            trust_remote_code=TRUST_REMOTE_CODE
        )

        print("Loading OLMo model...")

        self.model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=TRUST_REMOTE_CODE
        )

        self.model.eval()

        self.input_device = (
            self.model.get_input_embeddings().weight.device
        )

        print("OLMo loaded successfully.")
        print("Input device:", self.input_device)

    def generate(self, number_samples):

        if number_samples < 0:
            raise ValueError("number_samples cannot be negative")

        generated = []

        for _ in range(number_samples):

            # Sample starting token using GuacaMol frequencies.

            start_id = np.random.choice(
                self.token_ids,
                p=self.probs
            )

            input_ids = torch.tensor(
                [[int(start_id)]],
                dtype=torch.long,
                device=self.input_device
            )

            # Original autoregressive generation.

            with torch.inference_mode():

                outputs = self.model.generate(
                    input_ids=input_ids,
                    do_sample=DO_SAMPLE,
                    temperature=TEMPERATURE,
                    max_new_tokens=MAX_NEW_TOKENS,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=USE_CACHE
                )

            smiles = self.tokenizer.decode(
                outputs[0].detach().cpu(),
                skip_special_tokens=True
            )

            generated.append(smiles)

        return generated


if __name__ == "__main__":

    print(
        "This module provides OlmoMoleculeGenerator "
        "for the GuacaMol evaluator."
    )

    print("Import it from evaluate.py when running on a GPU.")
