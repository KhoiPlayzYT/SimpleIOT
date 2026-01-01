"""
simplemap.py — Single-file, beginner-friendly text -> structured output mapper.

Features:
- Add examples:  "turn on the fan" -> ["fan", 1]
- Train:         ai.train()
- Predict:       ai.predict("it's hot") -> ["fan", 1]
- Save/Load:
    ai.save("saves/brain", None)  -> saves BOTH saves/brain.json and saves/brain.pkl
    ai.save("saves/brain", "json") -> saves ONLY json
    ai.save("saves/brain", "pkl")  -> saves ONLY pkl

    ai.load("saves/brain", None)  -> loads json+pkl if present, otherwise whatever exists
    ai.load("saves/brain", "json") -> loads ONLY json (editable, but not trained)
    ai.load("saves/brain", "pkl")  -> loads ONLY pkl (inference-only, cannot add examples)

Path rule (as requested):
- Relative paths are resolved relative to the CALLER SCRIPT file location (not cwd).

Dependencies:
- Requires scikit-learn for training/predicting with the ML backend.
  pip install scikit-learn
"""

from __future__ import annotations

import inspect
import json
import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union


# ----------------------------
# Errors (friendly, readable)
# ----------------------------

class SimpleMapperError(Exception):
    """Base error for SimpleMapper."""


class NotTrainedError(SimpleMapperError):
    """Raised when predict() is called before training."""


class ReadOnlyModelError(SimpleMapperError):
    """Raised when attempting to modify training data after loading pkl-only."""


class InvalidFormatError(SimpleMapperError):
    """Raised when save/load format is invalid."""


# ----------------------------
# Internal helpers
# ----------------------------

def _canonical_json(obj: Any) -> str:
    """Stable JSON string for label encoding."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _ensure_dir(path: str) -> None:
    folder = os.path.dirname(path)
    if folder and not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)


def _caller_base_dir() -> str:
    """
    Resolve relative paths against the caller script location (NOT cwd).

    We walk the stack and pick the first frame that is NOT this module file.
    """
    try:
        this_file = os.path.abspath(__file__)
    except Exception:
        this_file = None

    stack = inspect.stack()
    for frame_info in stack[2:]:  # skip internal frames + immediate wrapper
        filename = frame_info.filename
        if not filename:
            continue
        absf = os.path.abspath(filename)
        if this_file and absf == this_file:
            continue
        # If it's <stdin> or interactive, fallback to cwd
        if absf.startswith("<") and absf.endswith(">"):
            break
        return os.path.dirname(absf)

    return os.getcwd()


def _resolve_path_for_caller(path: str) -> str:
    """Resolve path relative to caller script directory."""
    if os.path.isabs(path):
        return path
    base = _caller_base_dir()
    return os.path.normpath(os.path.join(base, path))


def _split_base_and_ext(path: str) -> Tuple[str, Optional[str]]:
    """
    If user passes ".../brain.json" we treat ext as 'json' and base as ".../brain".
    If no extension, ext=None and base=path.
    """
    root, ext = os.path.splitext(path)
    ext = ext.lower().lstrip(".")
    if ext in ("json", "pkl"):
        return root, ext
    return path, None


def _require_sklearn() -> None:
    try:
        import sklearn  # noqa: F401
    except Exception as e:
        raise SimpleMapperError(
            "scikit-learn is required for train()/predict(). Install it with:\n"
            "  pip install scikit-learn"
        ) from e


# ----------------------------
# Internal model bundle
# ----------------------------

@dataclass
class _ModelBundle:
    vectorizer: Any
    classifier: Any
    label_to_output: Dict[int, Any]
    output_to_label: Dict[str, int]  # canonical json -> label int
    version: int = 1


# ----------------------------
# Public API
# ----------------------------

OutputType = Any  # must be JSON-serializable to be saved/used as a label


class SimpleMapper:
    """
    Beginner-friendly mapper from text to structured outputs.

    Typical use:
        ai = SimpleMapper()
        ai.add_example("turn on the fan", ["fan", 1])
        ai.add_example("stop the fan", ["fan", 0])
        ai.train()
        print(ai.predict("it's hot"))  # -> ["fan", 1]
        ai.save("saves/brain")        # -> saves both json + pkl

    Notes:
    - If you load pkl-only, it becomes inference-only:
        ai.load("saves/brain", "pkl")
        ai.predict("...") works
        ai.add_example(...) raises ReadOnlyModelError
    - If you load both json+pkl, you can predict immediately AND still edit examples.
      But if you add/remove examples, you must retrain before predicting again.
    """

    def __init__(self) -> None:
        self._examples: List[Dict[str, Any]] = []  # {text:str, output:Any}
        self._outputs_seen: Dict[str, Any] = {}    # canonical -> output
        self._bundle: Optional[_ModelBundle] = None

        self._dirty: bool = False  # dataset changed since last train
        self._read_only: bool = False  # true if loaded pkl-only

    # -------- Peek / inspection --------

    def list_examples(self) -> List[Dict[str, Any]]:
        """Return a copy of current examples."""
        return list(self._examples)

    def list_outputs(self) -> List[Any]:
        """Return unique outputs seen so far (deduped)."""
        return list(self._outputs_seen.values())

    def is_trained(self) -> bool:
        """True if a trained model exists and dataset isn't dirty."""
        return self._bundle is not None and not self._dirty

    def is_read_only(self) -> bool:
        """True if model was loaded pkl-only (cannot edit dataset)."""
        return self._read_only

    # -------- Data editing --------

    def add_example(self, text: str, output: OutputType) -> None:
        """
        Add a training example.

        If you previously loaded pkl-only, this is not allowed (no dataset present).
        """
        if self._read_only:
            raise ReadOnlyModelError(
                "This instance was loaded from a .pkl only (inference-only). "
                "Load a .json (or both) to add/edit training examples."
            )

        if not isinstance(text, str) or not text.strip():
            raise SimpleMapperError("add_example(text, output): 'text' must be a non-empty string.")

        # ensure output is JSON-serializable (for storage & stable labels)
        try:
            canon = _canonical_json(output)
        except Exception as e:
            raise SimpleMapperError(
                "Output must be JSON-serializable (e.g., list/dict/str/int/bool/null)."
            ) from e

        self._examples.append({"text": text.strip(), "output": output})
        if canon not in self._outputs_seen:
            self._outputs_seen[canon] = output

        # Any dataset change makes existing trained model stale
        self._dirty = True

    def clear_examples(self) -> None:
        """Remove all examples and outputs (not allowed in pkl-only mode)."""
        if self._read_only:
            raise ReadOnlyModelError("Cannot clear examples in pkl-only (inference-only) mode.")
        self._examples.clear()
        self._outputs_seen.clear()
        self._bundle = None
        self._dirty = False

    # -------- Training / prediction --------

    def train(self) -> None:
        """
        Train a lightweight text classifier on current examples.

        Requires scikit-learn.
        """
        if self._read_only:
            raise ReadOnlyModelError(
                "Cannot train in pkl-only (inference-only) mode. Load a .json to train."
            )
        if len(self._examples) < 2:
            raise SimpleMapperError(
                "Need at least 2 examples to train. Add more with add_example()."
            )

        _require_sklearn()
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        texts = [ex["text"] for ex in self._examples]
        outputs = [ex["output"] for ex in self._examples]

        # label encoding outputs via canonical json string
        output_to_label: Dict[str, int] = {}
        label_to_output: Dict[int, Any] = {}
        y: List[int] = []

        for out in outputs:
            canon = _canonical_json(out)
            if canon not in output_to_label:
                lbl = len(output_to_label)
                output_to_label[canon] = lbl
                label_to_output[lbl] = out
            y.append(output_to_label[canon])

        # Build model
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=5000,
        )
        X = vectorizer.fit_transform(texts)

        # Simple, robust baseline classifier
        clf = LogisticRegression(
            max_iter=2000,
            n_jobs=None,
        )
        clf.fit(X, y)

        self._bundle = _ModelBundle(
            vectorizer=vectorizer,
            classifier=clf,
            label_to_output=label_to_output,
            output_to_label=output_to_label,
        )
        self._dirty = False

    def predict(self, text: str) -> Any:
        """
        Predict an output for the given text.

        - If dataset has been modified since last train, prediction is blocked until retrain.
        """
        if not isinstance(text, str) or not text.strip():
            raise SimpleMapperError("predict(text): 'text' must be a non-empty string.")

        if self._dirty:
            raise NotTrainedError(
                "New examples were added/changed. Please call train() before predict()."
            )

        if self._bundle is None:
            raise NotTrainedError("No trained model found. Call train() (or load a .pkl) first.")

        _require_sklearn()
        X = self._bundle.vectorizer.transform([text.strip()])
        pred_label = int(self._bundle.classifier.predict(X)[0])
        return self._bundle.label_to_output[pred_label]

    def predict_with_confidence(self, text: str) -> Tuple[Any, Optional[float]]:
        """
        Predict plus (optional) confidence.

        For LogisticRegression, we can return max probability.
        For models without predict_proba, confidence will be None.
        """
        if self._dirty:
            raise NotTrainedError("Dataset changed. train() before predicting.")

        if self._bundle is None:
            raise NotTrainedError("No trained model found. Call train() or load a .pkl first.")

        _require_sklearn()
        X = self._bundle.vectorizer.transform([text.strip()])
        label = int(self._bundle.classifier.predict(X)[0])
        out = self._bundle.label_to_output[label]

        conf = None
        if hasattr(self._bundle.classifier, "predict_proba"):
            probs = self._bundle.classifier.predict_proba(X)[0]
            conf = float(max(probs))

        return out, conf

    # -------- Save / Load --------

    def save(self, path: str, format: Optional[str] = None) -> None:
        """
        Save:
        - format=None: saves BOTH .json and .pkl
        - format="json": saves ONLY .json
        - format="pkl": saves ONLY .pkl

        Path is resolved relative to the CALLER SCRIPT directory (not cwd),
        unless it is absolute.
        """
        if not isinstance(path, str) or not path.strip():
            raise SimpleMapperError("save(path, format): 'path' must be a non-empty string.")

        resolved = _resolve_path_for_caller(path.strip())
        base, implied_ext = _split_base_and_ext(resolved)

        fmt = (format or implied_ext or None)
        if fmt is not None:
            fmt = fmt.lower().strip()

        if fmt not in (None, "json", "pkl"):
            raise InvalidFormatError("format must be None, 'json', or 'pkl'.")

        # None => save both
        if fmt is None:
            self._save_json(base + ".json")
            self._save_pkl(base + ".pkl")
            return

        if fmt == "json":
            self._save_json(base + ".json")
            return

        if fmt == "pkl":
            self._save_pkl(base + ".pkl")
            return

    def load(self, path: str, format: Optional[str] = None) -> None:
        """
        Load:
        - format=None: attempts to load both .json and .pkl if present.
          If only one exists, loads that one.
        - format="json": loads ONLY .json
        - format="pkl": loads ONLY .pkl

        Path is resolved relative to the CALLER SCRIPT directory (not cwd),
        unless it is absolute.
        """
        if not isinstance(path, str) or not path.strip():
            raise SimpleMapperError("load(path, format): 'path' must be a non-empty string.")

        resolved = _resolve_path_for_caller(path.strip())
        base, implied_ext = _split_base_and_ext(resolved)

        fmt = (format or implied_ext or None)
        if fmt is not None:
            fmt = fmt.lower().strip()

        if fmt not in (None, "json", "pkl"):
            raise InvalidFormatError("format must be None, 'json', or 'pkl'.")

        json_path = base + ".json"
        pkl_path = base + ".pkl"

        loaded_any = False

        if fmt is None:
            has_json = os.path.exists(json_path)
            has_pkl = os.path.exists(pkl_path)

            if not has_json and not has_pkl:
                raise SimpleMapperError(
                    f"No save files found:\n  {json_path}\n  {pkl_path}"
                )

            if has_json:
                self._load_json(json_path)
                loaded_any = True

            if has_pkl:
                self._load_pkl(pkl_path)
                loaded_any = True

            # Determine read-only mode:
            # - If json was loaded, we are editable.
            # - If only pkl exists/loaded, we are inference-only.
            self._read_only = not os.path.exists(json_path) or (not has_json and has_pkl)

            # If both loaded and dataset exists, and we didn't modify anything, model is not dirty.
            # If json loaded after pkl, we keep model but still allow editing; edits will mark dirty.
            return

        if fmt == "json":
            if not os.path.exists(json_path):
                raise SimpleMapperError(f"JSON save not found: {json_path}")
            self._load_json(json_path)
            self._read_only = False
            # model may or may not exist; stays as-is unless overwritten by user
            return

        if fmt == "pkl":
            if not os.path.exists(pkl_path):
                raise SimpleMapperError(f"PKL save not found: {pkl_path}")
            self._load_pkl(pkl_path)
            self._read_only = True
            return

        if not loaded_any:
            raise SimpleMapperError("Nothing was loaded (unexpected).")

    # -------- Internal save/load implementations --------

    def _save_json(self, json_path: str) -> None:
        if self._read_only:
            raise ReadOnlyModelError(
                "Cannot save JSON in pkl-only (inference-only) mode: no dataset to save."
            )

        data = {
            "version": 1,
            "examples": self._examples,
            "outputs": self.list_outputs(),
            "dirty": self._dirty,
        }
        _ensure_dir(json_path)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_pkl(self, pkl_path: str) -> None:
        if self._dirty or self._bundle is None:
            raise NotTrainedError(
                "Cannot save .pkl because model is not trained or is stale. "
                "Call train() first."
            )

        payload = {
            "version": self._bundle.version,
            "vectorizer": self._bundle.vectorizer,
            "classifier": self._bundle.classifier,
            "label_to_output": self._bundle.label_to_output,
            "output_to_label": self._bundle.output_to_label,
        }
        _ensure_dir(pkl_path)
        with open(pkl_path, "wb") as f:
            pickle.dump(payload, f)

    def _load_json(self, json_path: str) -> None:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        examples = data.get("examples", [])
        if not isinstance(examples, list):
            raise SimpleMapperError("Invalid JSON save: 'examples' must be a list.")

        self._examples = []
        self._outputs_seen = {}

        for ex in examples:
            if not isinstance(ex, dict) or "text" not in ex or "output" not in ex:
                continue
            text = ex["text"]
            out = ex["output"]
            if isinstance(text, str) and text.strip():
                self._examples.append({"text": text.strip(), "output": out})
                self._outputs_seen[_canonical_json(out)] = out

        # If JSON says dirty, respect it (but we also mark dirty if model absent)
        self._dirty = bool(data.get("dirty", False))

        # If there is no model loaded, being "dirty" basically means "not trained".
        # We'll keep the flag as-is; predict() will enforce correctness.
        # Editable mode by definition if json is present.
        self._read_only = False

    def _load_pkl(self, pkl_path: str) -> None:
        _require_sklearn()
        with open(pkl_path, "rb") as f:
            payload = pickle.load(f)

        try:
            self._bundle = _ModelBundle(
                vectorizer=payload["vectorizer"],
                classifier=payload["classifier"],
                label_to_output=payload["label_to_output"],
                output_to_label=payload["output_to_label"],
                version=int(payload.get("version", 1)),
            )
        except Exception as e:
            raise SimpleMapperError("Invalid PKL save file (missing expected fields).") from e

        # Loading a trained model implies "not dirty" IF dataset isn't changed afterward.
        # If dataset exists and was marked dirty by JSON, keep it dirty.
        if self._examples:
            # Keep dirty flag as-is; edits/training logic relies on it.
            pass
        else:
            self._dirty = False


# Convenience export name (especially if you dump into __init__.py)
__all__ = ["SimpleMapper", "SimpleMapperError", "NotTrainedError", "ReadOnlyModelError"]
