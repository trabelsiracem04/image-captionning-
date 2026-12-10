import torch

from src.evaluation.metrics import bleu_summary
from src.inference.greedy import greedy_search
from src.training.attention_metrics import summarize


@torch.no_grad()
def validate_captions(
    model,
    dataloader,
    vocab,
    device,
    references_by_id,
    max_length=30,
    max_samples=None,
):
    """Greedy-decode a set and compute BLEU against the stored references.

    Also measures attention health on the generated words (entropy, max/min
    ratio, tanh saturation, beta gate) and attaches it to the metrics under the
    string key ``"attention_health"``. Without this, an attention collapse is
    invisible: captions stay good while the context vector is ignored.

    Args:
        model: CaptionModel (encoder + decoder), moved to `device` in eval mode.
        dataloader: iterable of {"images","image_ids"}-style batches.
        vocab: Vocabulary used to decode ids.
        device: torch device.
        references_by_id: {image_id: [[tokens], ...]} human captions.
        max_length: longest generated caption.
        max_samples: optional cap on images scored.

    Returns:
        (metrics dict bleu_1..bleu_4 + "attention_health", samples list).
    """
    model.eval()
    model = model.to(device)

    special = {vocab.SOS, vocab.EOS, vocab.PAD, vocab.UNK}

    def clean(tokens):
        return [vocab.token_at(t) for t in tokens if t not in special]

    attention_module = getattr(getattr(model, "decoder", None), "attention", None)
    if attention_module is not None:
        attention_module.collect_stats = True

    hyps = []
    refs = []
    samples = []
    attention_rows = []
    saturations = []
    score_stds = []
    betas = []

    try:
        for batch in dataloader:
            if max_samples is not None and len(hyps) >= max_samples:
                break

            images = batch["images"].to(device)
            image_ids = batch["image_ids"]

            features = model.encode(images)
            results = greedy_search(
                model.decoder,
                features,
                sos_id=vocab.SOS,
                eos_id=vocab.EOS,
                max_length=max_length,
            )

            for iid, r in zip(image_ids, results):
                hyp = clean(r.tokens)
                hyps.append(hyp)
                refs.append(references_by_id.get(iid, []))
                samples.append({"image_id": iid, "caption": " ".join(hyp)})
                if r.attention:
                    attention_rows.append(torch.stack(r.attention))

            if attention_module is not None and attention_module.last_stats["saturated"] is not None:
                saturations.append(float(attention_module.last_stats["saturated"].item()))
                score_stds.append(float(attention_module.last_stats["score_std"].item()))
            beta = getattr(getattr(model, "decoder", None), "last_beta", None)
            if beta is not None:
                betas.append(float(beta.item()))
    finally:
        if attention_module is not None:
            attention_module.collect_stats = False

    metrics = bleu_summary(hyps, refs)

    stacked = torch.cat(attention_rows, dim=0) if attention_rows else torch.empty(0, 49)
    health = summarize(stacked)
    health["saturated"] = (sum(saturations) / len(saturations)) if saturations else 0.0
    health["score_std"] = (sum(score_stds) / len(score_stds)) if score_stds else 0.0
    health["beta"] = (sum(betas) / len(betas)) if betas else 0.0
    metrics["attention_health"] = health

    return metrics, samples
