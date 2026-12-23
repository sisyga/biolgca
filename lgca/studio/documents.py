"""Documents of the interface, and how they become a :class:`~lgca.model.ModelSpec` (docs/development/studio.md)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np

from ..model import ModelSpec, model_spec_from_dict, model_spec_to_dict


class AssetStore:
    """Arrays that documents refer to, by their hash."""

    def __init__(self):
        self._arrays: dict[str, np.ndarray] = {}

    def put(self, array) -> dict:
        array = np.asarray(array)
        key = hashlib.sha256(f"{array.dtype}{array.shape}".encode() + np.ascontiguousarray(array).tobytes()).hexdigest()[:24]
        self._arrays[key] = array
        return {"$array": key, "shape": list(array.shape), "dtype": str(array.dtype)}

    def get(self, reference) -> np.ndarray:
        try:
            return self._arrays[reference["$array"]]
        except KeyError:
            raise ValueError("the document refers to an array that this server does not have; open its file again") from None


def document_from_spec(spec: ModelSpec, assets: AssetStore) -> dict:
    def walk(value):
        if isinstance(value, Mapping):
            if "__ndarray__" in value:
                return assets.put(np.asarray(value["__ndarray__"], dtype=value["dtype"]).reshape(value["shape"]))
            return {key: walk(item) for key, item in value.items()}
        return [walk(item) for item in value] if isinstance(value, list) else value

    model = walk(model_spec_to_dict(spec)["model"])
    model.pop("analysis", None)
    for index, operator in enumerate(model["dynamics"]["operators"]):
        operator["_id"] = f"r{index}"
    return {"format": "biolgca-studio", "version": 1, "model": model, "studio": {}}


def spec_from_document(document: Mapping, assets: AssetStore) -> tuple[ModelSpec, list[str]]:
    """The model of a document, and the ids of its rules in the order they run (muted ones left out)."""
    def walk(value):
        if isinstance(value, Mapping):
            if "$array" in value:
                return assets.get(value)
            if "$pattern" in value:
                raise NotImplementedError("patterns")
            return {key: walk(item) for key, item in value.items() if not str(key).startswith("_")}
        return [walk(item) for item in value] if isinstance(value, list) else value

    model = dict(document["model"])
    operators = [operator for operator in model["dynamics"]["operators"] if not operator.get("_muted")]
    ids = [operator.get("_id") for operator in operators]
    model["dynamics"] = {**model["dynamics"], "operators": operators}
    model.pop("analysis", None)
    return model_spec_from_dict({"schema_version": 1, "model": walk(model)}), ids
