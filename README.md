# MoodFlow

> Dual-Engine Fuzzy Profiling for 4D Mood and Music Texture Representation in Mood-Aware Music Recommendation with Iso-Principle-Guided Transitions

<p align="center">
  <img src="assets/moodflow-logo.png" alt="tether" width="100%"/>
</p>


## About

### Project Description

As humans, our emotions are rarely singular or neatly separated. There are moments when a listener feels a mixture of moods at once—reflective yet calm, upbeat yet intense, or quietly bittersweet—rather than belonging cleanly to one rigid label.

Traditional music recommenders struggle with this reality in two ways: Collaborative Filtering depends on historical listening logs and cannot respond to transient emotional context without user history, while hard-classification models force songs into single discrete mood categories and hide how decisions are made.

MoodFlow approaches mood-aware music recommendation as an interpretable, data-driven Context-Aware Recommender System (CARS) built on a decoupled Dual-Engine Fuzzy Inference System (FIS). Instead of assigning one rigid label per track, MoodFlow represents every song across two continuous, human-readable dimensions:

- A 4D continuous mood blend (`happy`, `energetic`, `calm`, `sad`) grounded in Russell's Circumplex Model of Affect, capturing mixed and overlapping emotional nuances.
- An orthogonal Texture Music Index spanning organic/acoustic production to synthetic/electronic production, allowing listeners to shape sound character independently of emotion.

Using these fuzzy profiles, MoodFlow supports both immediate mood matching and gradual emotional transitions guided by the clinical Iso-Principle, while keeping every inference step inspectable.

### Project Architecture

![MoodFlow Architecture](assets/moodflow-architecture.svg)

```mermaid
flowchart TB
    subgraph OFF["Offline profiling"]
        direction LR
        DATA["Audio corpus<br/>~278k tracks"]
        PRE["Feature calibration<br/>scaling and arousal"]
        subgraph FIS["Dual-engine fuzzy inference"]
            direction TB
            MOOD["<b>Mood engine</b><br/>4D mood blend<br/>happy · energetic · calm · sad"]
            TEX["<b>Texture engine</b><br/>organic–synthetic index"]
        end
        KB[("Track profiles<br/>mood, texture, and rules")]
        DATA --> PRE --> FIS --> KB
    end

    subgraph ON["Online recommendation"]
        direction LR
        CTX["Listener context<br/>current mood, optional<br/>target and texture"]
        subgraph REC["Context-aware retrieval"]
            direction TB
            STATIC["<b>Static matching</b><br/>mood cosine and optional texture"]
            ISO["<b>Iso-Principle transition</b><br/>stepwise path with smoothing"]
        end
        PLAY["Playlist<br/>ranked or stepwise"]
        INSPECT["Glass-box inspector<br/>memberships and rules"]
        CTX --> REC --> PLAY --> INSPECT
    end

    OFF -->|"retrieves from"| ON
    OFF -. "rule trace" .-> ON

    classDef plain fill:#ffffff,stroke:#6b7280,color:#1f2933
    classDef mode fill:#f1f6fd,stroke:#a8b0bb,color:#1f2933
    class DATA,PRE,KB,CTX,PLAY,INSPECT plain
    class MOOD,TEX,STATIC,ISO mode
```

At a conceptual level, the architecture is organized into four stages:

1. Arousal Engineering and Calibration
   - Constructs a calibrated arousal axis from Spotify audio descriptors so tracks align meaningfully with Russell's circumplex geometry before entering fuzzy inference.

2. Decoupled Dual-Engine Fuzzy Profiling
   - Separates 4D Mood Profiling from the 1D Texture Music Index to avoid combinatorial rule explosion while keeping affective state and acoustic timbre independently controllable.
   - Uses data-driven strong Ruspini Membership Functions (MFs) and an audited IF–THEN rule base under Zero-Order Takagi–Sugeno inference (benchmarked against Mamdani Centroid) to preserve interpretability at catalog scale (~278k tracks).

3. Context-Aware Vector Retrieval
   - Static Mode retrieves tracks by directional cosine alignment in 4D mood space, optionally balanced with acoustic texture proximity.
   - Iso-Principle Mode synthesizes a stepwise playlist from a listener's current mood blend toward a target mood blend with smoothness regularization to avoid abrupt emotional shifts.

4. Offline-to-Online Boundary
   - Heavy profiling and ablation evaluations run offline and persist compact artifacts in `artifacts/`. Online retrieval and glass-box rule tracing live in a framework-independent domain layer (`app/core/`), decoupled from the Streamlit interface (`app/ui/`).

Formal equations, rule specifications, and ablation benchmarks are documented in [docs/02-project-abstraction.md](docs/02-project-abstraction.md), [docs/04-project-understanding.md](docs/04-project-understanding.md), and `artifacts/evaluation/`.

### Project Structure


```text
moodflow/
├── .streamlit/config.toml        # Streamlit theme and client configuration
├── app/
│   ├── main.py                   # Application entry point (4-tab workspace)
│   ├── cache.py                  # Streamlit caching boundary over app/core
│   ├── core/                     # Pure-Python domain layer (framework-independent)
│   │   ├── config.py             # Artifact paths, constants, palettes, and mode scenarios
│   │   ├── data_loader.py        # Fuzzy catalog, FIS config, and evaluation loaders
│   │   ├── fis_engine.py         # Dual-engine Sugeno/Mamdani inference and rule tracer
│   │   ├── formatters.py         # Semantic 4D mood and texture band descriptors
│   │   ├── recommender.py        # Static Mode and Iso-Principle transition engines
│   │   └── spotify.py            # Spotify URI parser and zero-auth embed URL builder
│   └── ui/                       # Streamlit presentation layer
│       ├── benchmarks_view.py    # Ablation 1–4 offline evaluation dashboard
│       ├── charts.py             # Minimalist Plotly figures (circumplex, trajectory, MFs)
│       ├── compat.py             # Cross-version Streamlit (1.37–1.54+) widget helpers
│       ├── glossary_view.py      # Searchable glossary, audio features, and LaTeX formulas
│       ├── inspector_view.py     # Per-track and What-If fuzzy glass-box inspector
│       ├── playlist_view.py      # Recommendation view, Spotify embeds, and export toolbar
│       ├── sidebar.py            # Guided step-by-step mode, mood, and texture controls
│       └── styles.py             # Typography tokens, CSS styling, and HTML micro-helpers
├── artifacts/                    # Persisted offline profiling and evaluation outputs
│   ├── evaluation/               # Ablation 1–4 JSON summaries, CSV tables, and figures
│   ├── fis/                      # Pre-computed catalog_fuzzy_profiles.csv and fis_config.json
│   └── scalers/                  # Leakage-free MinMax scalers and arousal calibration metadata
├── data/                         # Dataset storage
│   ├── raw/                      # Original immutable Moodify features and URI CSVs
│   └── processed/                # Stratified 80/20 train/test splits with calibrated arousal
├── docs/                         # Concept notes, literature review, formal design, paper, and slides
├── notebooks/                    # Offline pipeline (01 EDA, 02 Preprocessing, 03 Backbone and Eval)
└── requirements.txt              # Python package dependencies
```

## Prerequisites

### Understanding

Basic familiarity with Russell's Circumplex Model of Affect, Fuzzy Inference Systems (Ruspini partitions, Mamdani vs. Takagi–Sugeno inference), vector-space cosine similarity, and the clinical Iso-Principle is sufficient to follow the framework.

Documentation in `docs/` is structured sequentially:
- [docs/00-concept-understanding.md](docs/00-concept-understanding.md) — core concepts and motivation.
- [docs/01-literature-review.md](docs/01-literature-review.md) — literature positioning and research gaps.
- [docs/02-project-abstraction.md](docs/02-project-abstraction.md) — formal architecture, equations, and ablation protocol.
- [docs/03-references.md](docs/03-references.md) — curated references.
- [docs/04-project-understanding.md](docs/04-project-understanding.md) — end-to-end conceptual walkthrough and derivations (in Indonesian).

### Environment

- Python `3.10+` (verified on Python `3.12`)
- Dependencies in `requirements.txt`

```bash
conda create -n moodflow python=3.12 -y
conda activate moodflow
pip install -r requirements.txt
```

To reproduce the pipeline from raw data, download the Moodify dataset (see Acknowledgement) and place `278k_song_labelled.csv` and `278k_labelled_uri.csv` in `data/raw/`.

## Usage

1. Run the offline pipeline sequentially inside `notebooks/`:
   - `01_eda.ipynb` — exploratory analysis and arousal proxy selection.
   - `02_preprocessing.ipynb` — stratified splitting, scaling, and arousal calibration.
   - `03_backbone_development.ipynb` — dual-engine FIS profiling, offline ablations, and artifact export.

2. Launch the interactive recommendation and glass-box inspection interface (or import `app.core` directly in Python):

```bash
streamlit run app/main.py
```

## Acknowledgement

- Moodify Dataset (Abdullah Orzan): crowd-labeled ~278k Spotify audio feature dataset used for profiling and offline validation.
  - Kaggle: https://www.kaggle.com/datasets/abdullahorzan/moodify-dataset
  - GitHub: https://github.com/orzanai/Moodify
- Initial Fuzzy Recommender Inspiration: Azkarayan, Q. (2024). *Modeling Music Preferences with Fuzzy Logic for Personalized Recommendation Systems*, IF1220 Discrete Mathematics Paper, School of Electrical Engineering and Informatics, Institut Teknologi Bandung (ITB). Available at: https://informatika.stei.itb.ac.id/~rinaldi.munir/Matdis/2024-2025/Makalah/Makalah-IF1220-Matdis-2024%20(87).pdf
- Foundational literature on affective circumplex modeling, fuzzy inference, and the clinical Iso-Principle is cited in [docs/01-literature-review.md](docs/01-literature-review.md) and [docs/03-references.md](docs/03-references.md).

## Author

Achmad Baihaqie Wibowo\
Informatics Undergraduate, School of Computing, Telkom University\
[github.com/wibotron](https://github.com/wibotron)
