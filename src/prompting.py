"""Zero-shot prompt construction for Qwen molecular generation."""

import math

ENABLE_THINKING = False
PRESERVE_THINKING = False


PROPERTY_INFO = {
    "logp": {
        "name": "LogP",
        "description": "RDKit Crippen MolLogP",
        "precision": 3,
    },
    "tpsa": {
        "name": "TPSA",
        "description": "RDKit topological polar surface area",
        "precision": 2,
    },
    "sas": {
        "name": "SAS",
        "description": "RDKit Ertl synthetic accessibility score",
        "precision": 3,
    },
    "qed": {
        "name": "QED",
        "description": "RDKit quantitative estimate of drug-likeness",
        "precision": 3,
    },
}


SYS_PROMPT = """You are an expert computational chemist specializing
in molecular design and property-conditioned molecular generation.

Your task is to generate chemically valid and chemically plausible
molecules conditioned on their requested molecular properties.

The molecular properties are defined as follows:

- LogP: Octanol/water partition coefficient, calculated using
  RDKit Crippen MolLogP.
- TPSA: Topological polar surface area, calculated using
  RDKit rdMolDescriptors.CalcTPSA.
- SAS: Synthetic accessibility score, calculated using
  RDKit sascorer.calculateScore.
- QED: Quantitative estimate of drug-likeness, calculated using
  RDKit QED.qed().

Generation requirements:

1. Generate exactly ONE chemically valid molecule.
2. Aim to match every requested molecular property as closely
   as possible.
3. Ensure the generated molecule is chemically plausible.
4. Return exactly one SMILES string.
5. Do not include explanations, labels, Markdown fences,
   or multiple candidates.

The final response must contain the SMILES string only."""


USER_PROMPT = """{conditions}
SMILES:"""


def normalize_properties(properties):
    """Validate and preserve property order."""
    if isinstance(properties, str):
        properties = [properties]

    properties = [str(p).strip().lower() for p in properties]

    if not properties:
        raise ValueError("At least one property is required.")

    if len(properties) != len(set(properties)):
        raise ValueError("Duplicate properties supplied.")

    unsupported = set(properties) - set(PROPERTY_INFO)

    if unsupported:
        raise ValueError(
            f"Unsupported properties: {sorted(unsupported)}"
        )

    return properties


def format_conditions(properties, targets):
    """Format the requested numerical targets."""
    missing = set(properties) - set(targets)

    if missing:
        raise ValueError(
            f"Missing target values: {sorted(missing)}"
        )

    lines = []

    for prop in properties:
        info = PROPERTY_INFO[prop]
        value = float(targets[prop])

        if not math.isfinite(value):
            raise ValueError(f"Invalid target value for {prop}")

        lines.append(
            f"{info['name']}: {value:.{info['precision']}f}"
        )

    return "\n".join(lines)


def build_messages(properties, targets):
    """Build the two-message zero-shot Qwen chat request."""
    properties = normalize_properties(properties)

    user_prompt = USER_PROMPT.format(
        conditions=format_conditions(properties, targets)
    )

    return [
        {
            "role": "system",
            "content": SYS_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]
