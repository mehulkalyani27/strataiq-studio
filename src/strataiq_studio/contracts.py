import json
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema

from strataiq_studio.constants import CONTRACTS_DIR
from strataiq_studio.errors import ContractValidationError


@cache
def load_schema(schema_name: str) -> dict[str, Any]:
    schema_path: Path = CONTRACTS_DIR / f"{schema_name}.schema.json"
    loaded: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
    return loaded


def validate_against_contract(schema_name: str, payload: object) -> None:
    try:
        jsonschema.validate(instance=payload, schema=load_schema(schema_name))
    except jsonschema.ValidationError as error:
        raise ContractValidationError(f"{schema_name}: {error.message}") from error
