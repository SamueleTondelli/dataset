"""Pinned HQ-Plus feature contract, reusable by both document classifier heads."""

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer


MODEL = "epfml/FineWeb2-HQ-Plus-Classifier"
MODEL_REVISION = "bf13b1ac9448e874d0eb545891a58524d3f9afd1"
ENCODER = "FacebookAI/xlm-roberta-base"
ENCODER_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"


def embedding_metadata():
    return dict(id=ENCODER, revision=ENCODER_REVISION, prefix="", max_length=512,
        pooling="attention-masked mean including BOS/EOS; first 512 tokens preserving EOS; no L2 normalization",
        dtype="bfloat16", dimension=768, text_processing="Unmodified source text")


def tokenize_batch(tokenizer, texts):
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Source sample contains null or empty text")
    encoded = tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
    lengths = np.array([len(ids) for ids in encoded], dtype=np.int64)
    rows = [ids if len(ids) <= 512 else ids[:511] + [tokenizer.eos_token_id] for ids in encoded]
    return rows, lengths


def mean_pool(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1)
    return (hidden.float() * mask).sum(1) / mask.sum(1)


class BinaryClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.ReLU(),
            torch.nn.Dropout(.2), torch.nn.Linear(256, 1))

    def forward(self, embeddings):
        return self.classifier(embeddings).squeeze(-1)


class XLMREncoder:
    def __init__(self, device, cache_dir, local_files_only=False):
        self.device = device
        options = dict(revision=ENCODER_REVISION, cache_dir=str(cache_dir), local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, **options)
        self.model = AutoModel.from_pretrained(ENCODER, dtype=torch.bfloat16,
            attn_implementation="sdpa", **options).to(device).eval()

    @torch.inference_mode()
    def embed(self, texts):
        rows, lengths = tokenize_batch(self.tokenizer, texts)
        inputs = self.tokenizer.pad({"input_ids": rows}, padding=True, return_tensors="pt").to(self.device)
        hidden = self.model(**inputs).last_hidden_state
        return mean_pool(hidden, inputs["attention_mask"]), lengths


def load_hq_head(device, cache_dir, local_files_only=False):
    path = hf_hub_download(MODEL, "model.pt", revision=MODEL_REVISION,
                           cache_dir=str(cache_dir), local_files_only=local_files_only)
    head = BinaryClassifier()
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head.to(device).eval().requires_grad_(False), path
