"""Generate the BERT vocabulary-embedding cache used by PLM-EDGE."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import BertModel, BertTokenizer


def build_token_embeddings(model_name: str, device: torch.device) -> dict[str, object]:
    """Encode every tokenizer vocabulary item with a fixed BERT model.

    Args:
        model_name: Hugging Face identifier of the BERT tokenizer and model.
        device: Compute device used for BERT inference.

    Returns:
        Dictionary mapping vocabulary tokens to NumPy embedding vectors.
    """
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name).to(device)
    model.eval()

    token_embeddings: dict[str, object] = {}
    with torch.no_grad():
        for token, token_id in tqdm(tokenizer.get_vocab().items(), desc="Encoding BERT vocabulary"):
            input_ids = torch.tensor([[token_id]], device=device)
            attention_mask = torch.ones_like(input_ids)
            outputs = model(input_ids, attention_mask=attention_mask)
            token_embeddings[token] = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

    return token_embeddings


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="bert-base-uncased", help="BERT model identifier.")
    parser.add_argument("--output", default="BERT_token_embeddings.csv", help="Output CSV path.")
    parser.add_argument("--device", default="cuda", help="Torch device used for inference.")
    return parser.parse_args()


def main() -> None:
    """Generate and save the token-embedding cache.

    Returns:
        None.
    """
    args = parse_args()
    device = torch.device(args.device)
    token_embeddings = build_token_embeddings(args.model, device)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Preserve the dataframe orientation and CSV index used by the supplied notebook.
    pd.DataFrame(token_embeddings).to_csv(output_path)
    print(f"Saved {len(token_embeddings):,} token embeddings to {output_path}")


if __name__ == "__main__":
    main()
