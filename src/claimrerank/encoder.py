"""PaECTER embeddings (mpi-inno-comp/paecter) with mean pooling over non-padding tokens and L2 normalisation.
The model parameters are used unchanged. Queries are truncated at 512 tokens, passages at 256 tokens."""
import numpy as np
import torch

MODEL = "mpi-inno-comp/paecter"
_model = {}


def _load(device):
    if device not in _model:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        m = AutoModel.from_pretrained(MODEL)
        m = (m.half() if device == "cuda" else m).to(device).eval()
        _model[device] = (tok, m)
    return _model[device]


@torch.no_grad()
def encode(texts, max_length, batch_size, device=None, order=None):
    """Embed texts; returns float32 array (n, 1024). `order` optionally gives the processing order
    (e.g. sorted by length for passages); results are returned in input order."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = _load(device)
    idx = np.arange(len(texts)) if order is None else np.asarray(order)
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for i in range(0, len(idx), batch_size):
        ix = idx[i:i + batch_size]
        b = tok([texts[j] for j in ix], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        h = model(**b).last_hidden_state.float()
        mask = b["attention_mask"].unsqueeze(-1)
        out[ix] = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1), dim=-1).cpu().numpy()
    return out


def encode_queries(texts, device=None):
    return encode(texts, max_length=512, batch_size=8, device=device)


def encode_passages(texts, device=None):
    return encode(texts, max_length=256, batch_size=64, device=device, order=np.argsort([len(t) for t in texts]))
