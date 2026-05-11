"""Train and evaluate triplet-based ToM representation alignment."""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")

TEXT_COLUMNS = ("text", "story", "cleaned_story")


@dataclass(frozen=True)
class Story:
    id: int
    text: str
    label: int
    story_type: str


@dataclass(frozen=True)
class Triplet:
    anchor_id: int | None
    pos_id: int | None
    neg_id: int | None
    anchor_text: str
    pos_text: str
    neg_text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", default="updated_stories_with_charactors.csv")
    parser.add_argument("--triplets", default="triplet_responses.csv")
    parser.add_argument("--output-dir", default="outputs/triplet_alignment")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--no-plots", action="store_true", help="Skip PDF plot generation and only write metrics/model artifacts.")
    return parser.parse_args()


def import_runtime():
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from sklearn.decomposition import PCA
    from transformers import DistilBertModel, DistilBertTokenizer

    return np, pd, torch, nn, PCA, DistilBertModel, DistilBertTokenizer


def import_plotting():
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    return plt


def set_seed(torch, np, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def first_present(row, names: Iterable[str]) -> str:
    for name in names:
        if name in row and row[name] == row[name] and str(row[name]).strip():
            return str(row[name]).strip()
    raise ValueError(f"None of these text columns were present and populated: {names}")


def load_stories(pd, path: Path) -> list[Story]:
    df = pd.read_csv(path)
    missing = {"id", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    stories: list[Story] = []
    seen_ids: set[int] = set()
    for _, row in df.iterrows():
        story_id = int(row["id"])
        if story_id in seen_ids:
            raise ValueError(f"Duplicate story id found in {path}: {story_id}")
        seen_ids.add(story_id)
        stories.append(
            Story(
                id=story_id,
                text=first_present(row, TEXT_COLUMNS),
                label=int(row["label"]),
                story_type=str(row.get("story_type", row["label"])),
            )
        )
    return stories


def load_triplets(pd, path: Path) -> list[Triplet]:
    df = pd.read_csv(path)
    missing = {"anchor_text", "pos_text", "neg_text"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    triplets: list[Triplet] = []
    for _, row in df.iterrows():
        triplets.append(
            Triplet(
                anchor_id=int(row["anchor_id"]) if "anchor_id" in row and row["anchor_id"] == row["anchor_id"] else None,
                pos_id=int(row["pos_id"]) if "pos_id" in row and row["pos_id"] == row["pos_id"] else None,
                neg_id=int(row["neg_id"]) if "neg_id" in row and row["neg_id"] == row["neg_id"] else None,
                anchor_text=str(row["anchor_text"]).strip(),
                pos_text=str(row["pos_text"]).strip(),
                neg_text=str(row["neg_text"]).strip(),
            )
        )
    if not triplets:
        raise ValueError(f"No triplets found in {path}")
    return triplets


def load_encoder(DistilBertModel, DistilBertTokenizer, model_name: str, allow_downloads: bool, device):
    local_files_only = not allow_downloads
    model_path = resolve_cached_model_path(model_name) if local_files_only else model_name
    tokenizer = DistilBertTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
    encoder = DistilBertModel.from_pretrained(model_path, local_files_only=local_files_only)
    encoder.eval()
    encoder.to(device)
    for param in encoder.parameters():
        param.requires_grad = False
    return tokenizer, encoder


def resolve_cached_model_path(model_name: str) -> str:
    cache_name = "models--" + model_name.replace("/", "--")
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / cache_name
    ref_path = cache_dir / "refs" / "main"
    if ref_path.exists():
        snapshot = (cache_dir / "snapshots" / ref_path.read_text(encoding="utf-8").strip())
        if snapshot.exists():
            return str(snapshot)
    return model_name


def make_projection(nn, input_dim: int, output_dim: int):
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim))


def move_batch(batch: dict, device) -> dict:
    return {key: value.to(device) for key, value in batch.items()}


def tokenize(tokenizer, texts: list[str], max_length: int):
    return tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")


def encode_texts(torch, texts: list[str], tokenizer, encoder, device, max_length: int, batch_size: int):
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = tokenize(tokenizer, texts[start : start + batch_size], max_length)
            output = encoder(**move_batch(encoded, device))
            chunks.append(output.last_hidden_state[:, 0, :].cpu())
    return torch.cat(chunks, dim=0)


def project_embeddings(torch, base_embeddings, projection, device):
    projection.eval()
    with torch.no_grad():
        return projection(base_embeddings.to(device)).cpu()


def pairwise_distances(torch, embeddings):
    return torch.cdist(embeddings, embeddings, p=2)


def triplet_metrics(torch, np, triplets: list[Triplet], embeddings_by_text: dict[str, object], margin: float) -> dict[str, float]:
    preference_hits = 0
    margin_hits = 0
    usable = 0
    losses = []
    for triplet in triplets:
        try:
            anchor = embeddings_by_text[triplet.anchor_text]
            positive = embeddings_by_text[triplet.pos_text]
            negative = embeddings_by_text[triplet.neg_text]
        except KeyError:
            continue
        d_pos = torch.dist(anchor, positive, p=2).item()
        d_neg = torch.dist(anchor, negative, p=2).item()
        preference_hits += d_pos < d_neg
        margin_hits += d_pos + margin <= d_neg
        losses.append(max(0.0, margin + d_pos - d_neg))
        usable += 1
    if usable == 0:
        raise ValueError("No triplets could be matched to known story texts")
    return {
        "usable_triplets": float(usable),
        "triplet_preference_accuracy": preference_hits / usable,
        "triplet_margin_accuracy": margin_hits / usable,
        "mean_triplet_hinge_loss": float(np.mean(losses)),
    }


def class_distance_metrics(torch, np, stories: list[Story], embeddings) -> dict[str, float]:
    distances = pairwise_distances(torch, embeddings).numpy()
    labels = np.array([story.label for story in stories])
    same = []
    different = []
    for i in range(len(stories)):
        for j in range(i + 1, len(stories)):
            if labels[i] == labels[j]:
                same.append(distances[i, j])
            else:
                different.append(distances[i, j])
    same_mean = float(np.mean(same)) if same else float("nan")
    different_mean = float(np.mean(different)) if different else float("nan")
    return {
        "same_label_mean_distance": same_mean,
        "different_label_mean_distance": different_mean,
        "class_separation_ratio": different_mean / same_mean if same_mean > 0 else float("inf"),
    }


def plot_distance_matrix(plt, torch, stories: list[Story], embeddings, output_path: Path, title: str) -> None:
    distances = pairwise_distances(torch, embeddings).numpy()
    labels = [story.label for story in stories]
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(distances, cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("Story index")
    ax.set_ylabel("Story index")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    for idx in range(1, len(labels)):
        if labels[idx] != labels[idx - 1]:
            boundary = idx - 0.5
            ax.axhline(boundary, color="white", linewidth=0.7, alpha=0.7)
            ax.axvline(boundary, color="white", linewidth=0.7, alpha=0.7)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_pca(plt, np, PCA, stories: list[Story], embeddings, output_path: Path, title: str) -> None:
    coords = PCA(n_components=2, random_state=0).fit_transform(embeddings.numpy())
    labels = np.array([story.label for story in stories])
    unique_labels = sorted(set(labels))
    cmap = plt.get_cmap("tab10", max(1, len(unique_labels)))
    fig, ax = plt.subplots(figsize=(8, 6))
    for color_index, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(coords[mask, 0], coords[mask, 1], label=f"label {label}", color=cmap(color_index))
    for idx, story in enumerate(stories):
        ax.text(coords[idx, 0], coords[idx, 1], str(story.id), fontsize=7)
    ax.set_title(title)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def train_projection(torch, nn, triplets: list[Triplet], tokenizer, encoder, projection, device, args: argparse.Namespace) -> list[float]:
    criterion = nn.TripletMarginLoss(margin=args.margin, p=2)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.learning_rate)
    losses: list[float] = []

    for epoch in range(args.epochs):
        projection.train()
        random.shuffle(triplets)
        running_loss = 0.0
        sample_count = 0
        for start in range(0, len(triplets), args.batch_size):
            batch = triplets[start : start + args.batch_size]
            anchors = tokenize(tokenizer, [item.anchor_text for item in batch], args.max_length)
            positives = tokenize(tokenizer, [item.pos_text for item in batch], args.max_length)
            negatives = tokenize(tokenizer, [item.neg_text for item in batch], args.max_length)

            with torch.no_grad():
                anchor_base = encoder(**move_batch(anchors, device)).last_hidden_state[:, 0, :]
                pos_base = encoder(**move_batch(positives, device)).last_hidden_state[:, 0, :]
                neg_base = encoder(**move_batch(negatives, device)).last_hidden_state[:, 0, :]

            loss = criterion(projection(anchor_base), projection(pos_base), projection(neg_base))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(batch)
            sample_count += len(batch)

        epoch_loss = running_loss / max(1, sample_count)
        losses.append(epoch_loss)
        print(f"epoch={epoch + 1:03d} loss={epoch_loss:.6f}")
    return losses


def save_loss_plot(plt, losses: list[float], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(losses) + 1), losses, marker="o")
    ax.set_title("Triplet Loss over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    np, pd, torch, nn, PCA, DistilBertModel, DistilBertTokenizer = import_runtime()
    set_seed(torch, np, args.seed)

    stories_path = Path(args.stories)
    triplets_path = Path(args.triplets)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stories = load_stories(pd, stories_path)
    triplets = load_triplets(pd, triplets_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"loaded_stories={len(stories)} loaded_triplets={len(triplets)} device={device}")

    tokenizer, encoder = load_encoder(DistilBertModel, DistilBertTokenizer, args.model_name, args.allow_downloads, device)
    projection = make_projection(nn, 768, args.projection_dim).to(device)

    story_texts = [story.text for story in stories]
    triplet_texts = sorted({text for triplet in triplets for text in (triplet.anchor_text, triplet.pos_text, triplet.neg_text)})
    all_texts = list(dict.fromkeys(story_texts + triplet_texts))
    base_embeddings = encode_texts(torch, all_texts, tokenizer, encoder, device, args.max_length, args.batch_size)
    text_to_index = {text: idx for idx, text in enumerate(all_texts)}

    before_all = project_embeddings(torch, base_embeddings, projection, device)
    before_story = torch.stack([before_all[text_to_index[text]] for text in story_texts])
    before_by_text = {text: before_all[idx] for text, idx in text_to_index.items()}

    losses = train_projection(torch, nn, triplets, tokenizer, encoder, projection, device, args)

    after_all = project_embeddings(torch, base_embeddings, projection, device)
    after_story = torch.stack([after_all[text_to_index[text]] for text in story_texts])
    after_by_text = {text: after_all[idx] for text, idx in text_to_index.items()}

    metrics = {
        "stories": str(stories_path),
        "triplets": str(triplets_path),
        "epochs": args.epochs,
        "margin": args.margin,
        "before": {
            **triplet_metrics(torch, np, triplets, before_by_text, args.margin),
            **class_distance_metrics(torch, np, stories, before_story),
        },
        "after": {
            **triplet_metrics(torch, np, triplets, after_by_text, args.margin),
            **class_distance_metrics(torch, np, stories, after_story),
        },
        "losses": losses,
    }

    if not args.no_plots:
        plt = import_plotting()
        plot_distance_matrix(plt, torch, stories, before_story, output_dir / "distance_matrix_before.pdf", "Distance Matrix - Before Training")
        plot_distance_matrix(plt, torch, stories, after_story, output_dir / "distance_matrix_after.pdf", "Distance Matrix - After Training")
        plot_pca(plt, np, PCA, stories, before_story, output_dir / "2d_embeddings_before.pdf", "2D Embeddings - Before Training")
        plot_pca(plt, np, PCA, stories, after_story, output_dir / "2d_embeddings_after.pdf", "2D Embeddings - After Training")
        save_loss_plot(plt, losses, output_dir / "triplet_loss_over_epochs.pdf")
    torch.save(projection.state_dict(), output_dir / "projection_head.pt")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(json.dumps(metrics["before"], indent=2))
    print(json.dumps(metrics["after"], indent=2))
    print(f"wrote_outputs={output_dir}")


if __name__ == "__main__":
    main()
