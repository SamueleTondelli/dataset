"""Batched DataTrove quality filters using the frozen SEO experiment scorers.

Models load lazily in each executor worker. Text and source metadata are retained;
computed scores are added to metadata, including for excluded documents.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re

from datatrove.data import Document
from datatrove.pipeline.filters.base_filter import BaseFilter


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EncoderConfig:
    """Use a pinned HF revision, or a local directory containing encoder weights."""

    model: str = "google/embeddinggemma-2"
    revision: str = "f9972ac22e696a105c482202646979e33e4b5a1e"
    prefix: str = "task: clustering | query: "
    max_length: int = 8192


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _file_info(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": checksum}


class _Encoder:
    def __init__(self, config, device, cache_dir, local_files_only):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        _positive("max_length", config.max_length)
        options = dict(revision=config.revision, cache_dir=str(cache_dir),
                       local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, **options)
        self.tokenizer.model_max_length = config.max_length
        model_config = AutoConfig.from_pretrained(config.model, **options)
        # EmbeddingGemma's text encoder does not need vision/audio weights.
        for name in ("vision_config", "audio_config"):
            if hasattr(model_config, name):
                setattr(model_config, name, None)
        self.model = AutoModel.from_pretrained(
            config.model, config=model_config, dtype=torch.float32,
            attn_implementation="sdpa", **options,
        ).to(device).eval()
        self.config, self.device = config, device

    def chunks(self, text, size):
        """Full content-token chunks, preserving prompt/special token boundaries."""
        encoded = self.tokenizer(
            self.config.prefix + text, return_offsets_mapping=True,
            return_special_tokens_mask=True, truncation=False,
        )
        locations = [i for i, ((_, end), special) in enumerate(zip(
            encoded["offset_mapping"], encoded["special_tokens_mask"]
        )) if end > len(self.config.prefix) and not special]
        if not locations:
            return []
        start, end = locations[0], locations[-1] + 1
        if locations != list(range(start, end)):
            raise ValueError("Expected contiguous content tokens")
        ids = encoded["input_ids"]
        return [ids[:start] + ids[offset:offset + size] + ids[end:]
                for offset in range(start, end - size + 1, size)]

    def embed_chunks(self, chunks):
        import torch
        from torch.nn import functional as F

        length = max(map(len, chunks))
        if length > self.config.max_length:
            raise ValueError("Chunk and prefix exceed encoder context")
        ids = torch.full((len(chunks), length), self.tokenizer.pad_token_id or 0,
                         dtype=torch.long, device=self.device)
        attention = torch.zeros_like(ids)
        for i, chunk in enumerate(chunks):
            ids[i, :len(chunk)] = torch.tensor(chunk, device=self.device)
            attention[i, :len(chunk)] = 1
        with torch.inference_mode():
            hidden = self.model(
                input_ids=ids, attention_mask=attention,
                position_ids=torch.arange(length, device=self.device).unsqueeze(0),
            ).last_hidden_state.float()
            mask = attention.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            return F.normalize(pooled, p=2, dim=-1).cpu().numpy()


class _ScoreFilter(BaseFilter):
    score_key: str
    minimum = False
    allow_missing = False

    def __init__(self, threshold, *, device="cpu", batch_size=8,
                 inference_batch_size=32, exclusion_writer=None):
        if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold):
            raise ValueError("threshold must be finite")
        _positive("batch_size", batch_size)
        _positive("inference_batch_size", inference_batch_size)
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        super().__init__(exclusion_writer=exclusion_writer, batch_size=batch_size)
        self.threshold = float(threshold)
        self.device = device
        self.inference_batch_size = inference_batch_size
        self._scorer = None

    def filter(self, doc: Document):
        return self.filter_batch([doc])[0]

    def filter_batch(self, batch):
        if not batch:
            return []
        scores = self._score_batch(batch)
        if len(scores) != len(batch):
            raise ValueError("Scorer returned the wrong number of scores")
        results = []
        for doc, score in zip(batch, scores):
            valid = score is not None and math.isfinite(float(score))
            doc.metadata[self.score_key] = float(score) if valid else None
            if score is None and self.allow_missing:
                doc.metadata["chunk_score_status"] = "fewer_than_two_chunks"
                self.stat_update("chunk_score_abstained")
                results.append(True)
            elif not valid:
                if self.allow_missing:
                    doc.metadata["chunk_score_status"] = "invalid"
                results.append((False, f"invalid_{self.score_key}"))
            else:
                if self.allow_missing:
                    doc.metadata["chunk_score_status"] = "scored"
                keep = score >= self.threshold if self.minimum else score <= self.threshold
                results.append(True if keep else (False, self.score_key))
        return results

    def configuration(self):
        """JSON-serializable settings for a run manifest; subclasses add weights."""
        return dict(stage=type(self).__name__, score=self.score_key,
                    comparison=">=" if self.minimum else "<=", threshold=self.threshold,
                    device=self.device, batch_size=self.batch_size,
                    inference_batch_size=self.inference_batch_size)


class ClassifierScoreFilter(_ScoreFilter):
    """Keep P(good_text) >= min_score from an experiment FFN checkpoint.

    Encoder ID, revision and prefix come from the checkpoint. Gemma checkpoints
    use the pinned E5 reference tokenizer and 384-token document chunks, exactly
    as in training. Inference includes tails and token-weights normalized chunks.
    Set min_score=None to retain the good_text argmax, without a probability cut.
    """

    name = "Classifier score"
    score_key = "classifier_score"
    minimum = True

    def __init__(self, checkpoint, *, min_score, chunk_tokens=384,
                 reference_tokenizer="intfloat/multilingual-e5-small",
                 reference_revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
                 cache_dir=ROOT / "artifacts/.cache/huggingface/hub",
                 local_files_only=False, **kwargs):
        super().__init__(0. if min_score is None else min_score, **kwargs)
        if min_score is not None and not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        self.argmax_good = min_score is None
        _positive("chunk_tokens", chunk_tokens)
        self.checkpoint = Path(checkpoint)
        self.chunk_tokens = chunk_tokens
        self.reference_tokenizer, self.reference_revision = reference_tokenizer, reference_revision
        self.cache_dir, self.local_files_only = cache_dir, local_files_only

    def _load(self):
        from experiments.seo.train_classifier import load_model
        from transformers import AutoTokenizer

        model, saved = load_model(self.checkpoint, self.device)
        meta = saved["embedding_model"]
        if meta["id"] == "FacebookAI/xlm-roberta-base":
            raise ValueError("Use HQPlusScoreFilter with classifier_checkpoint for the XLM-R prefix feature contract")
        config = EncoderConfig(meta["id"], meta["revision"], meta["prefix"],
                               8192 if "gemma" in meta["id"].lower() else 512)
        encoder = _Encoder(config, self.device, self.cache_dir, self.local_files_only)
        if "reference-token-weighted" in meta["pooling"]:
            tokenizer = AutoTokenizer.from_pretrained(
                self.reference_tokenizer, revision=self.reference_revision,
                cache_dir=str(self.cache_dir), local_files_only=self.local_files_only,
            )
        else:
            tokenizer = encoder.tokenizer
        self._scorer = model, encoder, tokenizer

    def _score_batch(self, batch):
        import torch
        from experiments.seo.embed_cluster import embed_documents

        if self._scorer is None:
            self._load()
        model, encoder, tokenizer = self._scorer
        # Match the training input cleanup without modifying stored source text.
        texts = [re.sub(r"<(?:EOS|BOS)>", "\n", doc.text).strip() for doc in batch]
        vectors, _, _ = embed_documents(
            texts, encoder.model, encoder.tokenizer, device=self.device,
            batch_size=self.inference_batch_size, chunk_tokens=self.chunk_tokens,
            prefix=encoder.config.prefix, chunk_tokenizer=tokenizer,
        )
        with torch.inference_mode():
            logits = model(torch.as_tensor(vectors, device=self.device))
            for doc, predicted in zip(batch, logits.argmax(-1).cpu().tolist()):
                doc.metadata["classifier_prediction"] = ("word_salad", "legible_bad", "good_text")[predicted]
            return logits.softmax(-1)[:, 2].cpu().tolist()

    def filter_batch(self, batch):
        results = super().filter_batch(batch)
        if self.argmax_good:
            return [(False, self.score_key) if result is True and
                    doc.metadata["classifier_prediction"] != "good_text" else result
                    for doc, result in zip(batch, results)]
        return results

    def configuration(self):
        result = super().configuration() | dict(
            checkpoint=_file_info(self.checkpoint), chunk_tokens=self.chunk_tokens,
            reference_tokenizer=self.reference_tokenizer, reference_revision=self.reference_revision,
            local_files_only=self.local_files_only,
        )
        if self.argmax_good:
            result.update(comparison="argmax == good_text", threshold=None)
        return result


class HQPlusScoreFilter(_ScoreFilter):
    """Keep sigmoid(HQ-Plus logit) >= min_score on the first 512 tokens.

    Optionally apply a compatible three-class head to the SAME XLM-R vectors.
    This avoids a second encoder pass, even when one head rejects a document.
    Raw text is preserved; embeddings are never put into document metadata.
    """

    name = "HQ-Plus score"
    score_key = "hq_plus_score"
    minimum = True

    def __init__(self, *, min_score, classifier_checkpoint=None, classifier_min_score=None,
                 cache_dir=ROOT / "artifacts/.cache/huggingface/hub", local_files_only=False, **kwargs):
        kwargs.setdefault("inference_batch_size", 8)
        super().__init__(min_score, **kwargs)
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        if classifier_min_score is not None and (isinstance(classifier_min_score, bool) or
                not isinstance(classifier_min_score, Real) or not math.isfinite(classifier_min_score) or
                not 0 <= classifier_min_score <= 1):
            raise ValueError("classifier_min_score must be between 0 and 1")
        if classifier_min_score is not None and classifier_checkpoint is None:
            raise ValueError("classifier_min_score requires a classifier checkpoint")
        self.classifier_checkpoint = Path(classifier_checkpoint) if classifier_checkpoint else None
        self.classifier_min_score = classifier_min_score
        self.cache_dir, self.local_files_only = Path(cache_dir), local_files_only

    def _load(self):
        from pipelines.hq_plus import XLMREncoder, embedding_metadata, load_hq_head
        from experiments.seo.train_classifier import load_model

        classifier = None
        if self.classifier_checkpoint is not None:
            classifier, saved = load_model(self.classifier_checkpoint, self.device, embedding_metadata())
            for key in ("max_length", "dtype", "text_processing"):
                if saved["embedding_model"].get(key) != embedding_metadata()[key]:
                    raise ValueError(f"Shared classifier embedding mismatch: {key}")
            if saved["input_dim"] != 768:
                raise ValueError("Shared classifier must use 768D XLM-R features")
        encoder = XLMREncoder(self.device, self.cache_dir, self.local_files_only)
        head, _ = load_hq_head(self.device, self.cache_dir, self.local_files_only)
        self._scorer = encoder, head, classifier

    def _score_batch(self, batch):
        import torch

        if self._scorer is None:
            self._load()
        encoder, head, classifier = self._scorer
        scores = []
        with torch.inference_mode():
            for start in range(0, len(batch), self.inference_batch_size):
                group = batch[start:start + self.inference_batch_size]
                vectors, lengths = encoder.embed([doc.text for doc in group])
                logits = head(vectors).float()
                scores.extend(logits.sigmoid().cpu().tolist())
                for doc, logit, length in zip(group, logits.cpu().tolist(), lengths):
                    doc.metadata.update(hq_plus_logit=float(logit) if math.isfinite(logit) else None,
                        hq_input_tokens=int(length), hq_scored_tokens=min(int(length),512), hq_truncated=bool(length>512))
                if classifier is not None:
                    probabilities = classifier(vectors).softmax(-1).cpu()
                    for doc, probabilities_row in zip(group, probabilities):
                        valid = bool(torch.isfinite(probabilities_row).all())
                        doc.metadata["classifier_score"] = float(probabilities_row[2]) if valid else None
                        doc.metadata["classifier_prediction"] = ("word_salad", "legible_bad", "good_text")[int(probabilities_row.argmax())] if valid else None
        return scores

    def filter_batch(self, batch):
        results = super().filter_batch(batch)
        if self.classifier_checkpoint is None:
            return results
        for index, (doc, result) in enumerate(zip(batch, results)):
            if result is not True:
                continue
            score = doc.metadata.get("classifier_score")
            if score is None or not math.isfinite(score):
                results[index] = (False, "invalid_classifier_score")
            elif (doc.metadata["classifier_prediction"] != "good_text" if self.classifier_min_score is None
                  else score < self.classifier_min_score):
                results[index] = (False, "classifier_score")
        return results

    def configuration(self):
        from pipelines.hq_plus import MODEL, MODEL_REVISION, embedding_metadata

        return super().configuration() | dict(encoder=embedding_metadata(),
            hq_model=dict(id=MODEL, revision=MODEL_REVISION, license="Apache-2.0"),
            classifier_checkpoint=_file_info(self.classifier_checkpoint) if self.classifier_checkpoint else None,
            classifier_rule="argmax == good_text" if self.classifier_min_score is None else "P(good_text) >= threshold",
            classifier_threshold=self.classifier_min_score, local_files_only=self.local_files_only,
            encoder_passes="One pass per inference batch shared by both heads")


class GPTScoreFilter(_ScoreFilter):
    """Keep H_good - H_salad <= max_score (bits/token, including EOS).

    model_dir contains classifier.json, sentencepiece.model and the selected
    pair's .pt weights produced by train_gpt.py. No external chat API is used.
    """

    name = "GPT score"
    score_key = "gpt_score"

    def __init__(self, model_dir, *, max_score, **kwargs):
        super().__init__(max_score, **kwargs)
        self.model_dir = Path(model_dir)

    def _load(self):
        import sentencepiece as spm
        from experiments.seo.train_gpt import GPTLM
        from experiments.seo.train_gru import load_pair

        selected, models = load_pair(self.model_dir, self.device, GPTLM)
        tokenizer = spm.SentencePieceProcessor(model_file=str(self.model_dir / "sentencepiece.model"))
        self._scorer = selected, models, tokenizer

    def _score_batch(self, batch):
        from experiments.seo.train_gru import losses, normalize

        if self._scorer is None:
            self._load()
        selected, models, tokenizer = self._scorer
        ids = [tokenizer.encode(normalize(doc.text)) for doc in batch]
        good, bad = [losses(model, ids, selected["context"],
                            batch_size=self.inference_batch_size, device=self.device)
                     for model in models]
        return (good - bad).tolist()

    def configuration(self):
        from experiments.seo.train_gru import PAIRS

        selected = json.loads((self.model_dir / "classifier.json").read_text())["selected"]
        names = ["classifier.json", "sentencepiece.model"] + [f"{c}.pt" for c in PAIRS[selected["pair"]]]
        return super().configuration() | dict(inputs=[_file_info(self.model_dir / n) for n in names])


class ChunkScoreFilter(_ScoreFilter):
    """Keep mean adjacent cosine distance <= max_score; short texts abstain.

    Collapse whitespace in the scoring input, as in the experiment. Use full
    nonoverlapping chunks, discarding the tail. Pool all attention-valid states
    (including prompt/special tokens), in float32.
    """

    name = "Chunk coherence score"
    score_key = "chunk_distance"
    allow_missing = True

    def __init__(self, *, max_score, encoder=EncoderConfig(), chunk_tokens=128,
                 cache_dir=ROOT / "artifacts/.cache/huggingface/hub",
                 local_files_only=False, **kwargs):
        super().__init__(max_score, **kwargs)
        if not 0 <= max_score <= 2:
            raise ValueError("max_score must be between 0 and 2 for cosine distance")
        _positive("chunk_tokens", chunk_tokens)
        _positive("max_length", encoder.max_length)
        self.encoder, self.chunk_tokens = encoder, chunk_tokens
        self.cache_dir, self.local_files_only = cache_dir, local_files_only

    def _score_batch(self, batch):
        import numpy as np

        if self._scorer is None:
            self._scorer = _Encoder(self.encoder, self.device, self.cache_dir, self.local_files_only)
        scores = []
        for doc in batch:
            chunks = self._scorer.chunks(" ".join(doc.text.split()), self.chunk_tokens)
            doc.metadata["chunk_count"] = len(chunks)
            if len(chunks) < 2:
                scores.append(None)
                continue
            # Accumulate adjacent distances without retaining all chunk vectors.
            total, pairs, previous = 0., 0, None
            for start in range(0, len(chunks), self.inference_batch_size):
                vectors = self._scorer.embed_chunks(chunks[start:start + self.inference_batch_size])
                # Match adjacent_stats: re-normalize the saved float32 vectors
                # in float64 before calculating small cosine distances.
                vectors = np.asarray(vectors, dtype=np.float64)
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                if not np.isfinite(vectors).all() or (norms == 0).any():
                    raise ValueError("Expected finite nonzero chunk embeddings")
                vectors = vectors / norms
                if previous is not None:
                    vectors = np.concatenate([previous[None], vectors])
                distances = 1 - np.clip((vectors[:-1] * vectors[1:]).sum(1), -1, 1)
                total += float(distances.sum(dtype=np.float64))
                pairs += len(distances)
                previous = vectors[-1]
            scores.append(total / pairs)
        return scores

    def configuration(self):
        return super().configuration() | dict(
            encoder=asdict(self.encoder), chunk_tokens=self.chunk_tokens,
            missing_chunk_policy="abstain", pooling="mean attention-valid states; L2 normalize",
            text_processing="collapse whitespace for scoring; preserve stored text",
            local_files_only=self.local_files_only,
        )
