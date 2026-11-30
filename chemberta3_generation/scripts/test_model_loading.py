import torch
from pathlib import Path
from tokenizers import Tokenizer
from transformers import AutoModelForMaskedLM

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "chemberta3_molformer_1.1B"

print("Loading tokenizer...")
tokenizer = Tokenizer.from_file(str(MODEL_PATH / "tokenizer.json"))

mask_token_id = tokenizer.token_to_id("<mask>")
assert mask_token_id == 3, f"Unexpected mask token ID: {mask_token_id}"
assert tokenizer.get_vocab_size() == 2362

print("Loading masked language model...")
model = AutoModelForMaskedLM.from_pretrained(
    str(MODEL_PATH),
    trust_remote_code=True,
    code_revision="a14249e",
    local_files_only=True
)

model.eval()

print("\nModel loaded successfully!")
print("Tokenizer vocabulary size:", tokenizer.get_vocab_size())
print("Model vocabulary size:", model.config.vocab_size)
print("Model type:", model.config.model_type)
print("Architecture:", model.__class__.__name__)
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Mask token ID:", mask_token_id)

smiles = "CCO"
encoded = tokenizer.encode(smiles)
decoded = tokenizer.decode(encoded.ids)

print("\nTokenizer test:")
print("Input SMILES:", smiles)
print("Token IDs:", encoded.ids)
print("Decoded:", decoded)
print("Exact round trip:", decoded == smiles)
print("Device:", next(model.parameters()).device)
