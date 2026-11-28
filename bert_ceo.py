"""Load the frozen CE_O encoder and embed truncated or windowed answers."""

BERT_MODEL = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BERT_MAX_LENGTH = 256


def load_bert(checkpoint):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=BERT_REVISION)
    model = AutoModel.from_pretrained(checkpoint, revision=BERT_REVISION, use_safetensors=True)
    model.eval()
    return tokenizer, model


def token_lengths(tokenizer, texts):
    if not texts:
        return []
    ids = tokenizer(texts, truncation=False, verbose=False)["input_ids"]
    return [len(tokens) for tokens in ids]


def encode_bert(texts, tokenizer, model, max_length, stride=None, *, questions=None):
    import numpy as np
    import torch

    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            batch = texts[start:start + 8]
            options = {} if stride is None else {
                "return_overflowing_tokens": True, "stride": stride,
            }
            if questions is None:
                inputs = tokenizer(batch, padding=True, truncation=True,
                                   max_length=max_length, return_tensors="pt", **options)
            else:
                inputs = tokenizer(questions[start:start + 8], batch, padding=True,
                                   truncation="only_second", max_length=max_length, return_tensors="pt")
            owners = inputs.pop("overflow_to_sample_mapping", None)
            windows = []
            # Bound memory even if one answer expands into many windows.
            for window_start in range(0, len(inputs.input_ids), 8):
                part = {key: value[window_start:window_start + 8] for key, value in inputs.items()}
                hidden = model(**part).last_hidden_state
                mask = part["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
                windows.append(torch.nn.functional.normalize(pooled))
            vectors = torch.cat(windows)
            if owners is not None:
                # Average windows within each answer before fitting a single row-level classifier.
                summed = vectors.new_zeros((len(batch), vectors.shape[1]))
                summed.index_add_(0, owners, vectors)
                averages = summed / torch.bincount(owners, minlength=len(batch)).unsqueeze(1)
                vectors = torch.nn.functional.normalize(averages)
            embeddings.append(vectors.numpy())
    return np.concatenate(embeddings)
