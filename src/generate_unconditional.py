import argparse
import json
import re
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import torch
import transformers
from rdkit import Chem
from rdkit.Chem import Crippen, rdMolDescriptors, QED, RDConfig

sys.path.append(str(Path(RDConfig.RDContribDir) / "SA_Score"))
import sascorer

from prompting_unconditional import build_messages, ENABLE_THINKING


def load_model(model_id, model_config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run on a GPU node.")

    model_path = Path(model_id).expanduser()
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path

    if not model_path.is_dir():
        raise FileNotFoundError(model_path)

    model_id = str(model_path.resolve())

    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Local model:", model_id)

    dtype = getattr(torch, model_config.get("dtype", "bfloat16"))

    processor = None
    try:
        processor = transformers.AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
            local_files_only=True,
        )
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Processor has no tokenizer.")
    except Exception as exc:
        print("AutoProcessor fallback:", repr(exc))
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            local_files_only=True,
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_class = transformers.AutoModelForImageTextToText

    model = model_class.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=model_config.get("device_map", "auto"),
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()

    print("Model:", type(model).__name__)
    print("GPU allocated:",
          round(torch.cuda.memory_allocated(0) / 1024**3, 2), "GB")

    return model, tokenizer


def get_input_device(model):
    try:
        device = model.get_input_embeddings().weight.device
        if device.type != "meta":
            return device
    except Exception:
        pass
    return torch.device("cuda:0")


def extract_valid_smiles(raw):
    for line in raw.splitlines():
        line = line.strip()
        line = re.sub(r"^(SMILES|Molecule)\s*:\s*", "", line,
                      flags=re.IGNORECASE)
        line = line.strip("`'\" ")

        if not line:
            continue

        candidates = [line]
        candidates.extend(line.split())

        for candidate in candidates:
            candidate = candidate.strip("`'\";, ")
            mol = Chem.MolFromSmiles(candidate)
            if mol is not None:
                return Chem.MolToSmiles(mol, canonical=True)

    return None


def calculate_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    return {
        "logp": float(Crippen.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "sas": float(sascorer.calculateScore(mol)),
        "qed": float(QED.qed(mol)),
    }


def append_record(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_existing(path):
    records = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    return records


def generate_one(model, tokenizer, seed, generation_config, debug=False):
    messages = build_messages()

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )

    encoded = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )

    input_device = get_input_device(model)
    encoded = {k: v.to(input_device) for k, v in encoded.items()}

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    kwargs = {
        "max_new_tokens": int(generation_config["max_new_tokens"]),
        "do_sample": bool(generation_config["do_sample"]),
        "temperature": float(generation_config["temperature"]),
        "top_p": float(generation_config["top_p"]),
        "repetition_penalty": float(
            generation_config["repetition_penalty"]
        ),
        "pad_token_id": tokenizer.pad_token_id,
    }

    with torch.inference_mode():
        output_ids = model.generate(**encoded, **kwargs)

    input_length = encoded["input_ids"].shape[-1]
    generated_ids = output_ids[0, input_length:]

    raw_output = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    if debug:
        print("Messages:", json.dumps(messages, indent=2))
        print("Prompt token count:", input_length)
        print("Generated token count:", len(generated_ids))
        print("Raw output:", repr(raw_output))

    return messages, raw_output, kwargs, len(generated_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = json.loads(config_path.read_text())

    root = Path.cwd()
    model_config = config["model"]
    generation_config = config["generation"]

    total = args.limit or int(generation_config["num_generations"])
    if total <= 0:
        raise ValueError("Generation count must be positive.")

    output_value = args.output or (
        config["paths"]["pilot_output"]
        if total == 100
        else config["paths"]["generation_output"]
    )
    output_path = Path(output_value)
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing = read_existing(output_path)
    completed = {r["job_id"] for r in existing}

    print("Requested generations:", total)
    print("Existing records:", len(existing))
    print("Output:", output_path)

    if len(completed) >= total:
        print("Requested jobs already completed.")
        return

    model, tokenizer = load_model(
        model_config["model_id"], model_config
    )

    start = time.perf_counter()

    for index in range(total):
        job_id = f"unconditional_{index + 1:05d}"
        if job_id in completed:
            continue

        seed = int(config.get("seed", 42)) + index

        print(f"\n[{index + 1}/{total}] {job_id} | seed={seed}")

        messages, raw, params, token_count = generate_one(
            model,
            tokenizer,
            seed,
            generation_config,
            debug=args.debug and index == 0,
        )

        smiles = extract_valid_smiles(raw)
        properties = calculate_properties(smiles) if smiles else None

        record = {
            "job_id": job_id,
            "experiment": "unconditional",
            "model": model_config["model_id"],
            "seed": seed,
            "messages": messages,
            "prompt": messages[-1]["content"],
            "raw_output": raw,
            "smiles": smiles,
            "valid": smiles is not None,
            "measured_properties": properties,
            "generated_tokens": token_count,
            "request_parameters": params,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        append_record(output_path, record)

        print(
            "Valid:", record["valid"],
            "| SMILES:", smiles or "<invalid>",
            "| Properties:", properties,
        )

    elapsed = time.perf_counter() - start
    records = read_existing(output_path)
    valid_count = sum(bool(r.get("valid")) for r in records)

    print("\nGeneration finished.")
    print("Records in output:", len(records))
    print("Valid molecules:", valid_count)
    print("Validity:", round(100 * valid_count / max(len(records), 1), 2), "%")
    print("Elapsed seconds:", round(elapsed, 2))
    print("Output:", output_path)


if __name__ == "__main__":
    main()
