"""Stage 3b: the block classifier. Decides whether body text describes the subclass
(class_description) or states rules (feature).

The model is `words_only` from models.py (TF-IDF + logistic regression): it won the
comparison in evaluate.py. train_and_save() fits it on all labelled data and saves it to
data/models/; BlockClassifier loads it for the pipeline.

Why it's needed when the layout already shows headings: a heading only says "a new
section starts here", not what kind. The classifier tells an intro or a lore sidebar
("Roleplaying a Fool") from a feature, and catches documents whose features have no
level line and no "At 3rd level" phrase.
"""

import datetime
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from dnd2json import config
from dnd2json.classifier.models import make_words_only
from dnd2json.errors import ModelNotTrainedError
from dnd2json.pipeline.clean import normalize_text

LABELS = ["class_description", "feature"]  # what the model predicts; "other" is rule-based
DESCRIPTION_LABEL = "class_description"


def load_training_data() -> pd.DataFrame:
    """All labelled blocks the model learns from, as a `text`, `label` DataFrame.

    Reads config.GOLD_REAL_FILES (real documents) and config.GOLD_SRD_FILE; a missing file
    is skipped with a warning. Blocks labelled `other` (see docs/LABELS.md) are left out:
    the model only separates descriptions from features; page furniture is handled by
    rules in pipeline/roles.py. Texts go through the pipeline's normalize_text(), so the
    model sees training text in the same shape as the text it will classify.

    Raises:
        FileNotFoundError: none of the training files exists.
    """
    files = [config.GOLD_DIR / name for name in config.GOLD_REAL_FILES]
    files.append(config.GOLD_DIR / config.GOLD_SRD_FILE)
    frames = []
    for path in files:
        if not path.exists():
            warnings.warn(f"training file missing, skipped: {path}", stacklevel=2)
            continue
        df = pd.read_csv(path, encoding="utf-8").dropna(subset=["text", "label"])
        frames.append(df[["text", "label"]])
    if not frames:
        raise FileNotFoundError(f"no training data found in {config.GOLD_DIR}")
    data = pd.concat(frames, ignore_index=True)
    data = data[data["label"].isin(LABELS)].copy()
    data["text"] = data["text"].map(normalize_text)
    return data.reset_index(drop=True)


def train_and_save(save_to=config.MODEL_PATH) -> dict:
    """Fit words_only on load_training_data() and save it with joblib to `save_to`.

    The file holds {"model": the fitted pipeline, "meta": metadata}.

    Returns:
        The metadata: trained_at, sklearn_version, rows, label_counts.
    """
    data = load_training_data()
    model = make_words_only()
    model.fit(data[["text"]], data["label"])
    meta = {
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "rows": len(data),
        "label_counts": data["label"].value_counts().to_dict(),
    }
    save_to.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, save_to)
    return meta


class BlockClassifier:
    """The trained model, loaded once from `path` and reused for every document.

    Warns if the model was saved by another scikit-learn version.

    Raises:
        ModelNotTrainedError: the file is missing or can't be loaded.
    """

    def __init__(self, path=config.MODEL_PATH):
        if not path.exists():
            raise ModelNotTrainedError(
                f"no trained classifier at {path}. Run `dnd2json train` first.")
        try:
            saved = joblib.load(path)
            self.model, self.meta = saved["model"], saved["meta"]
        except Exception as e:  # corrupt file, pickled with an incompatible version...
            raise ModelNotTrainedError(
                f"couldn't load {path} ({e}). Retrain with `dnd2json train`.") from e
        if self.meta.get("sklearn_version") != sklearn.__version__:
            warnings.warn(
                f"classifier was trained with scikit-learn {self.meta.get('sklearn_version')}"
                f", running {sklearn.__version__}. Retrain if predictions look off.",
                stacklevel=2)
        classes = list(self.model.classes_)
        self._description_column = classes.index(DESCRIPTION_LABEL)

    def predict_description_probability(self, texts) -> np.ndarray:
        """P(class_description) for each text, as an array in input order (empty input ->
        empty array). 1 minus it is P(feature). Texts should be normalize_text()ed."""
        texts = list(texts)
        if not texts:
            return np.array([])
        probabilities = self.model.predict_proba(pd.DataFrame({"text": texts}))
        return probabilities[:, self._description_column]
