"""Validate JSON bodies against the 3GPP Rel-18 OpenAPI definitions (TS 29.520 / 29.571 / 29.510 ...).

The 3GPP YAML files are not redistributed: fetch them with deployment/5gc/fetch_3gpp_apis.sh (git clone of
jdegre/5GC_APIs, pinned commit) into deployment/5gc/src/5GC_APIs (git-ignored). Cross-file $refs are resolved
with a `referencing` registry; validation uses the OpenAPI 3.0 schema dialect (openapi-schema-validator).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

API_DIR = Path(__file__).resolve().parents[1] / "deployment" / "5gc" / "src" / "5GC_APIs"


@lru_cache(maxsize=1)
def _registry(api_dir: str):
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT4
    res = []
    for f in Path(api_dir).glob("TS29*.yaml"):
        res.append((f.name, Resource(contents=yaml.safe_load(f.read_text()), specification=DRAFT4)))
    return Registry().with_resources(res)


def validate(body, file: str, schema: str, api_dir: Path = API_DIR) -> list[str]:
    """Return a list of validation errors (empty = valid) for `body` against components/schemas/<schema> of `file`."""
    from openapi_schema_validator import OAS30Validator
    if not (api_dir / file).exists():
        raise FileNotFoundError(f"{api_dir / file} missing: run deployment/5gc/fetch_3gpp_apis.sh")
    reg = _registry(str(api_dir))
    v = OAS30Validator({"$ref": f"{file}#/components/schemas/{schema}"}, registry=reg)
    return [f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in v.iter_errors(body)]
