<p align="center">
  <img src="docs/assets/icon.svg" width="132" alt="The Video Indexer film-search icon">
</p>

<h1 align="center">The Video Indexer</h1>

<p align="center"><strong>An early-stage research workspace for making video, image, and audio collections searchable through metadata extraction and multimodal embeddings.</strong></p>

<p align="center">
  <img alt="Research sandbox" src="https://img.shields.io/badge/status-research_sandbox-182019">
  <a href="image-analysis/pyproject.toml"><img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-576452?logo=python&logoColor=white"></a>
  <img alt="Reproducible experiments" src="https://img.shields.io/badge/focus-reproducible_experiments-182019">
</p>

<p align="center">
  <a href="#what-is-the-video-indexer">What is it?</a> ·
  <a href="#research-goal">Research goal</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#repository-map">Repository map</a> ·
  <a href="#run-the-current-image-metadata-experiment">Run an experiment</a> ·
  <a href="#planned-milestones">Milestones</a>
</p>

<p align="center">
  <img src="docs/assets/readme-cover.svg" width="92%" alt="The Video Indexer paperback cover: research toward searchable multimodal media">
</p>

## What is The Video Indexer?

The Video Indexer is an early-stage research workspace for making video, image, and audio collections searchable through metadata extraction and multimodal embeddings.

Current runnable work focuses on image metadata and Qwen3-VL research. The video-analysis and audio-analysis packages remain explicit scaffolds so experiments are not presented as a finished indexing product.

> **Status:** Research sandbox. The image-metadata utilities and Qwen3-VL research notes are usable experiments; the `video-analysis` and `audio-analysis` packages are currently scaffolds, not finished indexers.

The research direction can expand through new media modalities and retrieval experiments; every addition should retain an explicit status so exploratory work is not mistaken for a finished indexing product.

## Research goal

The project is exploring a media-indexing pipeline that can eventually answer questions such as:

- Which clips are semantically similar to a text query?
- At what timestamp does a described event occur?
- How should EXIF, timestamps, frame embeddings, and audio features be combined?
- What is the smallest useful representation for multimodal retrieval and RAG?

## Architecture

<p align="center">
  <img src="docs/assets/readme-pipeline.svg" width="92%" alt="The Video Indexer architecture with solid current experiments and dashed planned indexing stages">
</p>

Solid paths show runnable or actively documented experiments. Dashed paths show planned indexing stages that still need reproducible implementations.

## Repository map

| Path | Purpose | Current state |
| --- | --- | --- |
| `qwen-vl-indexer/` | Qwen3-VL embedding research, video-analysis notebooks, and multimodal RAG experiments | Active research material |
| `image-analysis/` | EXIF and container-metadata experiments for JPEG, TIFF, PNG, HEIC, HEIF, and AVIF | Runnable |
| `exif/` | Standalone Streamlit-oriented EXIF exploration | Prototype |
| `video-analysis/` | Python package reserved for video sampling and indexing | Scaffold |
| `audio-analysis/` | Python package reserved for audio feature extraction | Scaffold |
| `backup-files/` | Earlier orientation and straightening experiments | Legacy reference |

## Run the current image-metadata experiment

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jayanth-mkv/the-video-indexer.git
cd the-video-indexer/image-analysis
uv sync
uv run exifread_demo.py path/to/photo.jpg
```

For formats that need Pillow-based decoding, update the sample paths in `test.py`, then run:

```bash
uv run test.py
```

## Qwen3-VL research

- [Technical deep dive: how Qwen3-VL-Embedding vectorizes video and metadata](qwen-vl-indexer/docs/qwen-vl-indexer.md)
- [Multimodal RAG notebook](qwen-vl-indexer/scripts/multimodal_rag.ipynb)
- [Video analyst notebook](qwen-vl-indexer/scripts/video_analyst.ipynb)

The technical note summarizes frame sampling, temporal encoding, multimodal fusion, embedding dimensions, and retrieval use cases. Treat performance figures as citations to the referenced model sources, not as benchmarks produced by this repository.

## Planned milestones

1. Replace the video and audio scaffolds with small, reproducible CLI pipelines.
2. Define one normalized media-record schema for timestamps, EXIF, transcripts, and embeddings.
3. Add text-to-video and image-to-video retrieval over a documented sample dataset.
4. Publish latency, memory, and retrieval-quality benchmarks with pinned model versions.
5. Add a short demo showing a query, ranked results, and timestamp-level evidence.

## Research principles

- Keep source attribution next to model and benchmark claims.
- Separate implemented behavior from planned architecture.
- Prefer reproducible scripts and pinned environments over notebook-only results.
- Avoid committing private media, extracted faces, location metadata, or generated embeddings without explicit permission.

## Contributing

Issues and focused experiments are welcome. Please include the media type, model or library version, hardware assumptions, and a reproducible input example.
