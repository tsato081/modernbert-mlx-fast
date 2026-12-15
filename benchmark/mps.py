"""Hugging Face ModernBERT with PyTorch MPS and FP32 AdamW state."""

import torch
from transformers import ModernBertModel

from .common import run


def setup(cache, head):
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    model = ModernBertModel.from_pretrained(
        cache, local_files_only=True, attn_implementation="sdpa"
    ).to("mps")
    classifier = torch.nn.Parameter(torch.tensor(head, device="mps"))
    opt = torch.optim.AdamW([*model.parameters(), classifier], lr=1e-5, weight_decay=0.01)

    def logits(ids, mask):
        inputs = dict(
            input_ids=torch.tensor(ids, device="mps"),
            attention_mask=torch.tensor(mask, device="mps"),
        )
        weights = {k: p.bfloat16() for k, p in model.named_parameters()}
        outputs = torch.func.functional_call(model, weights, (), inputs)
        return (outputs.last_hidden_state[:, 0] @ classifier.bfloat16().T).float()

    def train_epoch(batches):
        model.train()
        for ids, mask, labels in batches:
            opt.zero_grad(set_to_none=True)
            y = torch.tensor(labels, device="mps", dtype=torch.long)
            loss = torch.nn.functional.cross_entropy(logits(ids, mask), y)
            loss.backward()
            opt.step()
        torch.mps.synchronize()
        return loss.item()

    @torch.no_grad()
    def predict(ids, mask):
        model.eval()
        return logits(ids, mask).cpu().numpy()

    torch.mps.synchronize()
    return train_epoch, predict, None


if __name__ == "__main__":
    run("mps", setup)
