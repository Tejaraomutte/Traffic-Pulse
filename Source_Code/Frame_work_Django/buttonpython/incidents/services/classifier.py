import os
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

from django.conf import settings


class ClassifierUnavailable(Exception):
    pass


def model_directory():
    configured_path = os.environ.get('TRAFFIC_MODEL_DIR')
    if configured_path:
        return Path(configured_path)
    return settings.BASE_DIR / 'artifacts' / 'traffic-bert'


def classifier_artifacts_available():
    path = model_directory()
    has_weights = any(
        (path / filename).is_file()
        for filename in (
            'model.safetensors',
            'pytorch_model.bin',
            'model.safetensors.index.json',
            'pytorch_model.bin.index.json',
        )
    )
    return (path / 'config.json').is_file() and has_weights


def classifier_model_available():
    return (
        classifier_artifacts_available()
        and find_spec('torch') is not None
        and find_spec('transformers') is not None
    )


@lru_cache(maxsize=1)
def _load_classifier():
    if not classifier_artifacts_available():
        raise ClassifierUnavailable(
            'The BERT model is not trained yet. Run the documented training command first.'
        )

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ClassifierUnavailable(
            'Install the optional ML dependencies from requirements-ml.txt to run inference.'
        ) from exc

    path = model_directory()
    try:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            path,
            local_files_only=True,
        )
    except OSError as exc:
        raise ClassifierUnavailable(
            f'Could not load the trained model from {path}: {exc}'
        ) from exc

    model.eval()
    return torch, tokenizer, model


def classify_text(text):
    torch, tokenizer, model = _load_classifier()
    tokens = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=128,
    )
    with torch.inference_mode():
        probabilities = torch.softmax(model(**tokens).logits, dim=-1)[0]

    traffic_index = model.config.label2id.get('TRAFFIC', 1)
    if traffic_index >= len(probabilities):
        raise ClassifierUnavailable(
            'The model does not contain the expected TRAFFIC output class.'
        )

    predicted_index = int(probabilities.argmax().item())
    traffic_probability = float(probabilities[traffic_index].item())
    return {
        'traffic_related': predicted_index == traffic_index,
        'traffic_probability': traffic_probability,
    }
