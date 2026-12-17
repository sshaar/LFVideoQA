"""Every filesystem location the project uses, in one place.

Nothing else in ``lfvqa`` may compute a data path from ``__file__``. A stage asks
this module, so moving a directory is a one-line edit here instead of a grep
across five pipelines — which is exactly the failure this module was created to
end.

Layout
------
Code lives in ``src/lfvqa/``; **all** pipeline output lives in one ``data/`` tree,
``$LFVQA_DATA_ROOT`` (default ``<repo>/data``)::

    data/
      scripts/<film>/<model>/screenplay_resolved.json   # dataset stage 1
      beliefs/<film>/<model>/meta_beliefs.json          # dataset stage 2
      characters/<film>_characters.json                 # dataset stage 3
      subtitles/<film>/<film>.en.srt                    # dataset stage 4
      qa/{packs,drafts,answers,rubrics,traces}/         # dataset stage 5
      video/<film>.mp4                                  # baselines input
      segments/<film>/segments.<strategy>.jsonl         # baselines stage 1
      captions/<film>/captions.<strategy>.<mode>.<model>.jsonl   # baselines stage 3
      runs/<run_id>/                                    # experiment artifacts
      media/<film>/<strategy>/seg_*.mp4                 # per-segment clips (regenerable)
      annotated/<film>/<strategy>/clips/                # clips with names burned in
      faces/<film>/<strategy>/                          # face-spine working tree
      filmreel/<film>/<fps>fps.<height>p.mp4            # whole-film proxies
      index/<film>/{cues,scenes,speakers}.json          # subtitle<->script indices
      _archive/                                         # retired artifacts, kept readable

The LLM response cache lives in ``.cache/`` (``LFVQA_CACHE_DIR``); model weights
in ``$HF_HOME``; face-model weights in ``$INSIGHTFACE_HOME``.

``<film>`` is the corpus slug (``sinners-2025``) and
``<model>`` the folder-safe model id (``qwen3.5-27b``, ``gpt-5.4-nano``).

Overrides
---------
Every root reads an environment variable first, so a Slurm job can redirect a
whole tree without touching code::

    LFVQA_DATA_ROOT   the data/ tree            (default <repo>/data)
    LFVQA_LOGS_DIR    Slurm + stage logs        (default <repo>/logs)
    LFVQA_SCRATCH     node-local big/regenerable (default /scratch/$USER)
    LFVQA_CACHE_DIR   LLM response cache        (see CACHE_DIR below)
    LFVQA_INDEX_DIR   per-film Tier-0 indices   (default <data>/index)

Individual leaf dirs can also be overridden (``LFVQA_BELIEFS_DIR`` etc.) for A/B
runs that want one stage pointed elsewhere.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Legacy environment names
#
# The agent subsystem used to be a separate project called ``dvu`` and every one
# of its knobs was spelled ``DVU_*``. They now share the ``LFVQA_*`` prefix with
# the rest of the repo, but a live shell, an .env or a queued Slurm job may still
# export the old names — so map them across before anything reads them. Done here
# because ``lfvqa.paths`` is the lowest-level module: everything imports it, and it
# imports nothing of ours.
# ---------------------------------------------------------------------------

_LEGACY_ENV_SUFFIXES = (
    "MAIN_BASE_URL", "MAIN_API_KEY", "MAIN_MODEL", "MAIN_EFFORT",
    "JUDGE_BASE_URL", "JUDGE_MODEL", "TEACHER_BASE_URL",
    "INDEX_DIR", "SCRATCH", "CACHE_DIR", "REGISTRY", "ASSET_MODEL",
    "NO_CACHE", "LOG_LEVEL", "USAGE_STAGE",
)


def _adopt_legacy_env() -> None:
    """Copy any ``DVU_X`` into ``LFVQA_X`` that is not already set."""
    for suffix in _LEGACY_ENV_SUFFIXES:
        legacy, current = f"DVU_{suffix}", f"LFVQA_{suffix}"
        if legacy in os.environ and current not in os.environ:
            os.environ[current] = os.environ[legacy]


_adopt_legacy_env()

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------

#: ``src/lfvqa/paths.py`` -> ``src/lfvqa`` -> ``src`` -> repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(var: str, default: Path) -> Path:
    """A path root that an env var may override. Empty string means "unset"."""
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser() if raw else default


#: Big, regenerable artifacts (model weights, vLLM caches). Defaults to
#: ``/scratch/$USER`` when that exists, otherwise to the repo.
SCRATCH = _env_path("LFVQA_SCRATCH", Path(f"/scratch/{os.environ.get('USER', 'user')}"))

#: Every artifact the pipeline writes. Defaults to ``data/`` at the repo root;
#: point ``LFVQA_DATA_ROOT`` elsewhere (e.g. a scratch volume) for a full run.
_DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DATA_ROOT = _env_path("LFVQA_DATA_ROOT", _DEFAULT_DATA_ROOT)

CONFIGS_DIR = REPO_ROOT / "configs"
SLURM_DIR = REPO_ROOT / "slurm"
PROMPTS_ROOT = REPO_ROOT / "src" / "lfvqa"          # stages hold prompts/ beside their code
LOGS_DIR = _env_path("LFVQA_LOGS_DIR", REPO_ROOT / "logs")

# ---------------------------------------------------------------------------
# Part 1 — dataset creation
# ---------------------------------------------------------------------------

SCRIPTS_DIR = _env_path("LFVQA_SCRIPTS_DIR", DATA_ROOT / "scripts")
BELIEFS_DIR = _env_path("LFVQA_BELIEFS_DIR", DATA_ROOT / "beliefs")
CHARACTERS_DIR = _env_path("LFVQA_CHARACTERS_DIR", DATA_ROOT / "characters")
SUBTITLES_DIR = _env_path("LFVQA_SUBTITLES_DIR", DATA_ROOT / "subtitles")
QA_DIR = _env_path("LFVQA_QA_DIR", DATA_ROOT / "qa")

#: Raw screenplay PDFs and the film catalog. They live in the sibling *Data* repo,
#: not here — this repo holds code and derived artifacts only.
WORKSPACE_ROOT = REPO_ROOT.parent
DATA_REPO = _env_path("LFVQA_DATA_REPO", WORKSPACE_ROOT / "LFVideoQA-Data")
#: Holds ``scripts_catalog_enriched.json`` (the film list) beside the PDFs.
CATALOG_DIR = _env_path("LFVQA_CATALOG_DIR", DATA_REPO / "data")
PDF_DIR = _env_path("LFVQA_PDF_DIR", CATALOG_DIR / "downloaded_scripts")

# QA sub-stages, in pipeline order (S1 packs -> S2 drafts -> S3 answers -> claims).
# These names mean the *v2* corpus: 771 curated questions over 11 films, each with
# a verified claim set its own gold answer passes at 1.00 by construction. The
# rubric-era corpus that used to own these names was archived on 2026-08-20 (see
# QA_ARCHIVE below and data/qa/_archive/README.md for why).
PACKS_DIR = QA_DIR / "packs"
DRAFTS_DIR = QA_DIR / "drafts"
ANSWERS_DIR = QA_DIR / "answers"
#: The claim sets — the corpus's grading key, and the file every score is computed
#: against. ``qa.claims`` writes it; ``textqa.score`` and ``qa.lexical`` read it.
CLAIMS_DIR = QA_DIR / "claims"
BATCH_DIR = QA_DIR / "batch"
GATE_REPORT = QA_DIR / "extraction_gate_report.json"
#: The per-pass prompt bundle behind ``passes.html``.
QA_PROMPT_TRACES = QA_DIR / "prompt_traces.json"

# --- retired: the v1 rubric-era corpus -------------------------------------- #
# Kept readable so a published number stays auditable, and nothing else. Reading
# these is always a deliberate act — no live stage defaults to them, and no page
# on the site reports a number from them. The rubric was retired because the v1
# gold answer scored 0.474 against its own rubric; the claim set replaced it.
QA_ARCHIVE = QA_DIR / "_archive"
V1_DIR = QA_ARCHIVE / "v1"
V1_DRAFTS_DIR = V1_DIR / "drafts"
V1_ANSWERS_DIR = V1_DIR / "answers"
V1_RUBRICS_DIR = V1_DIR / "rubrics"
V1_TRACES_DIR = V1_DIR / "traces"

# ---------------------------------------------------------------------------
# Part 2 — baseline experiments (shot captioning + text QA)
# ---------------------------------------------------------------------------

#: Source video. Nothing ships one; drop films here as ``<film>.mp4``.
VIDEO_DIR = _env_path("LFVQA_VIDEO_DIR", DATA_ROOT / "video")
SEGMENTS_DIR = _env_path("LFVQA_SEGMENTS_DIR", DATA_ROOT / "segments")
CAPTIONS_DIR = _env_path("LFVQA_CAPTIONS_DIR", DATA_ROOT / "captions")
#: Per-film visual clip embeddings for the regular ``find_clips`` tier
#: (``lfvqa embed.clips`` writes them; the tool host reads them).
EMBEDDINGS_DIR = _env_path("LFVQA_EMBEDDINGS_DIR", DATA_ROOT / "embeddings")
#: Who is on screen in each segment — stage B2b, read by the captioner.
IDENTITY_DIR = _env_path("LFVQA_IDENTITY_DIR", DATA_ROOT / "identity")
#: Per-segment clips and stills: many thousands of files per film, fully
#: regenerable from the source video. Under ``data/`` like every other artifact
#: since 2026-09-15; it used to be a loose ``$LFVQA_SCRATCH/lfvqa_media``.
MEDIA_DIR = _env_path("LFVQA_MEDIA_DIR", DATA_ROOT / "media")

#: Per-segment clips with each face boxed and *named in the picture* — the
#: annotated-video method's only artifact. Same size and regenerability as
#: MEDIA_DIR and kept beside it, deliberately NOT in it: a caption written from
#: a clip with names burned into it is a different artifact from one written
#: from the same segment clean, and one directory holding both under one name
#: is how an arm silently reads the wrong pixels.
ANNOTATED_DIR = _env_path("LFVQA_ANNOTATED_DIR", DATA_ROOT / "annotated")

#: The face spine's working tree: per-film face detections, tracks and cluster
#: centroids. Hundreds of MB of float32 per film and regenerable from the video
#: in one command, so it lives beside the media rather than in ``data/``. Only
#: the final per-segment name table is small enough to be an artifact, and that
#: goes to ``IDENTITY_DIR``.
FACES_DIR = _env_path("LFVQA_FACES_DIR", DATA_ROOT / "faces")

#: Whole-film low-fps proxies read by the film-QA arms and the regular-tier clip
#: cutter. Regenerable from the video with ``lfvqa filmqa.reel``.
FILMREEL_DIR = _env_path("LFVQA_FILMREEL_DIR", DATA_ROOT / "filmreel")

#: Reference headshots — the cast photographs every name in this project is
#: ultimately bound to.
#:
#: **The most fragile directory in the tree.** Everything else under ``DATA_ROOT``
#: is regenerable from something durable: clips come from the video, embeddings
#: from the clips, captions from the cache. These do not. They come from TMDB,
#: they need an API key, and the gallery for a given actor changes over time — so
#: a corpus rebuilt after they were lost would silently be matching against a
#: DIFFERENT reference set than the numbers on the results page were produced
#: with.
#:
#: This used to be kept in ``data/`` *specifically* to stay off node-local
#: scratch. That protection ended on 2026-08-31 when the whole tree moved there
#: for space, and untracking ``data/`` removed the git copy at the same time, so
#: nothing now stands between a node move and a silently different reference set.
#: It is 34MB over 26 films — small enough that a copy anywhere durable is free,
#: and worth making before the next identity run.
ROSTERS_DIR = _env_path("LFVQA_ROSTERS_DIR", DATA_ROOT / "rosters")

#: insightface's model tree (``buffalo_l``: det_10g + w600k_r50, ~330MB). Set as
#: an environment variable for the same reason ``HF_HOME`` is: insightface reads
#: ``INSIGHTFACE_HOME`` at download time and otherwise writes to ``~/.insightface``.
INSIGHTFACE_HOME = _env_path("INSIGHTFACE_HOME", REPO_ROOT / ".insightface")
os.environ.setdefault("INSIGHTFACE_HOME", str(INSIGHTFACE_HOME))

# ---------------------------------------------------------------------------
# Part 3 — agent experiments (SFT / GRPO)
# ---------------------------------------------------------------------------

RUNS_DIR = _env_path("LFVQA_RUNS_DIR", DATA_ROOT / "runs")

#: Per-film subtitle<->script indices, built by ``lfvqa.dataset.align.build_index``.
#: ``data/index`` since 2026-09-15 (was ``$SCRATCH/dvu_index``, with a second,
#: newer copy in ``$HOME`` — the one that was kept).
INDEX_DIR = _env_path("LFVQA_INDEX_DIR", DATA_ROOT / "index")

#: Belief-cache tar snapshots (``backups/belief-cache-<date>.tar``). Same volume as
#: the cache, so it covers a wiped cache dir but not a node move.
BACKUPS_DIR = _env_path("LFVQA_BACKUPS_DIR", DATA_ROOT / "backups")

#: Where model weights land. Never ``$HOME``.
#:
#: ``$HOME`` here is NFS under a per-user quota, so a full one fails with EDQUOT
#: while ``df`` still reports terabytes free — and it fails for *every* process at
#: once, including the shell you would use to clean it up. One VLM sweep pulls
#: several hundred GB.
#:
#: This is EXPORTED, not merely computed. huggingface_hub reads ``HF_HOME`` from
#: the environment at import time and defaults to ``~/.cache/huggingface``, so a
#: stage whose launcher forgot to export it downloads to the quota'd home
#: directory no matter what this module knows. That is not hypothetical: it left
#: 67GB of Qwen3.6-35B-A3B in ``~/.cache/huggingface`` on 2026-07-29, a byte-for-
#: byte duplicate of the copy already on scratch. Setting it here means importing
#: anything under ``lfvqa`` is enough.
HF_HOME = _env_path("HF_HOME", SCRATCH / "huggingface")
os.environ.setdefault("HF_HOME", str(HF_HOME))

# ---------------------------------------------------------------------------
# LLM response cache
# ---------------------------------------------------------------------------

#: LLM response cache, keyed by prompt content. Defaults to ``.cache/`` at the
#: repo root; set ``LFVQA_CACHE_DIR`` to share it across checkouts.
_DEFAULT_CACHE = REPO_ROOT / ".cache"

#: ``BELIEF_CACHE_DIR`` predates ``LFVQA_CACHE_DIR`` and the A/B gates set it to give
#: each arm its own cache; both are honored, new name first.
CACHE_DIR = Path(
    os.environ.get("LFVQA_CACHE_DIR") or os.environ.get("BELIEF_CACHE_DIR") or _DEFAULT_CACHE
)

# ---------------------------------------------------------------------------
# Per-film accessors
#
# Prefer these over hand-joining: they are the only place that knows a film's
# artifacts are laid out ``<dir>/<film>/<model>/`` rather than ``<dir>/<film>/``.
# ---------------------------------------------------------------------------

#: Every film in the corpus has beliefs under this model; stages that need *an*
#: asset without caring which model produced it default here.
DEFAULT_ASSET_MODEL = os.environ.get("LFVQA_ASSET_MODEL", "qwen3.5-27b")


def script_dir(film: str, model: str = DEFAULT_ASSET_MODEL) -> Path:
    """Parsed-screenplay artifacts for one film under one model."""
    return SCRIPTS_DIR / film / model


def belief_dir(film: str, model: str = DEFAULT_ASSET_MODEL) -> Path:
    """Belief-extraction artifacts for one film under one model."""
    return BELIEFS_DIR / film / model


def subtitle_dir(film: str) -> Path:
    return SUBTITLES_DIR / film


def subtitle_srt(film: str) -> Path:
    """The English subtitle track. Subtitles are model-independent."""
    return SUBTITLES_DIR / film / f"{film}.en.srt"


def character_bank(film: str) -> Path:
    """TMDB-sourced cast list for one film."""
    return CHARACTERS_DIR / f"{film}_characters.json"


def video_file(film: str) -> Path | None:
    """The film's video, whatever container it is in — or None if absent.

    Baselines need media the repo does not ship, so callers must handle None with
    a message that names ``VIDEO_DIR`` rather than crashing on a missing path.
    """
    for ext in (".mp4", ".mkv", ".webm", ".mov"):
        candidate = VIDEO_DIR / f"{film}{ext}"
        if candidate.exists():
            return candidate
    return None


def segments_file(film: str, strategy: str) -> Path:
    """One film's segmentation under one strategy.

    The strategy is in the filename, not a directory, because the baseline's
    whole question is how the two compare — they have to coexist per film.
    """
    return SEGMENTS_DIR / film / f"segments.{strategy}.jsonl"


def media_dir(film: str, strategy: str) -> Path:
    """Per-segment clips / stills for one (film, strategy)."""
    return MEDIA_DIR / film / strategy


def annotated_dir(film: str, strategy: str) -> Path:
    """Name-annotated clips and their track records for one (film, strategy)."""
    return ANNOTATED_DIR / film / strategy


def annotated_clip(film: str, strategy: str, segment_id: str) -> Path:
    """One segment's clip with every recognised face boxed and named."""
    return annotated_dir(film, strategy) / "clips" / f"{segment_id}.mp4"


def annotated_manifest(film: str, strategy: str) -> Path:
    """One row per segment: which names were drawn, and whether the clip is usable.

    Small enough to keep beside the clips rather than in ``data/``, because it is
    meaningless without them — a manifest that outlived its clips would let the
    captioner claim an arm it cannot actually read.
    """
    return annotated_dir(film, strategy) / "manifest.jsonl"


def annotated_tracks(film: str, strategy: str) -> Path:
    """Per-track geometry and identity evidence, one row per (segment, track)."""
    return annotated_dir(film, strategy) / "tracks.jsonl"


def captions_file(film: str, strategy: str, mode: str, model: str,
                  identity: str = "none") -> Path:
    """Captions for one (film, strategy, input mode, captioner, identity tier).

    Every axis that changes the captions is in the name. ``model`` is slugged
    (``qwen3.6-27b``), never the raw ``org/Name`` id.

    ``identity`` is what the captioner was told about *who* is on screen, and it
    changes the artifact completely — a caption naming Tashi and one saying "a
    woman in a white top" answer different questions. It is last and defaults to
    ``"none"``, which keeps the original filename, so every caption already on
    disk stays addressable.
    """
    suffix = "" if identity == "none" else f".{identity}"
    return CAPTIONS_DIR / film / f"captions.{strategy}.{mode}.{model}{suffix}.jsonl"


def identity_file(film: str, strategy: str, mode: str, tier: str) -> Path:
    """Who is on screen in each segment of one (film, strategy, mode), per tier.

    ``tier`` names the recogniser that wrote it — ``faces`` for the face spine,
    or a captioner slug for one of the retired VLM identification arms whose
    files are kept for provenance. It is in the filename because two recognisers
    disagreeing about a film are two results, and one file cannot hold both.

    Built inline in three different modules before this existed, which is how the
    agent index and the captioner briefly disagreed about where the table was.
    """
    return IDENTITY_DIR / film / f"identity.{strategy}.{mode}.{tier}.jsonl"


def faces_dir(film: str, strategy: str) -> Path:
    """The face spine's working tree for one (film, strategy)."""
    return FACES_DIR / film / strategy


def headshots_dir(film: str) -> Path:
    """Downloaded reference photographs of one film's cast.

    Kept under this name because the identity spine has always called them
    headshots and renaming a function to match a directory is churn; the
    directory is ``data/rosters/`` because that is what the corpus calls the
    cast list it draws them from.
    """
    return ROSTERS_DIR / film


def roster_manifest(film: str) -> Path:
    """What was fetched for one film, and which character each picture is of.

    Written beside the images because a directory of ``Tashi Donaldson.jpg`` and
    ``Tashi Donaldson.2.jpg`` records the character but not the actor, the source
    URL, or whether a missing file was never fetched or fetched and rejected.
    """
    return ROSTERS_DIR / film / "roster.json"


def index_dir(film: str) -> Path:
    return INDEX_DIR / film


def run_dir(run_id: str) -> Path:
    """Artifacts for one training / eval run."""
    return RUNS_DIR / run_id


def ensure(path: Path) -> Path:
    """``mkdir -p`` a directory (or a file's parent) and return it unchanged.

    Lets a caller write ``ensure(paths.belief_dir(film)) / "roster.json"`` without
    a separate mkdir statement on every write path.
    """
    target = path.parent if path.suffix else path
    target.mkdir(parents=True, exist_ok=True)
    return path


def films_with(kind: str) -> list[str]:
    """Corpus slugs that have artifacts of ``kind``, sorted.

    ``kind`` is one of ``scripts``, ``beliefs``, ``subtitles``, ``characters``,
    ``segments``, ``captions``. Used by the corpus runners to answer "which films can
    this stage actually process" without every stage reimplementing the scan.
    """
    if kind == "characters":
        if not CHARACTERS_DIR.is_dir():
            return []
        return sorted(p.name[: -len("_characters.json")]
                      for p in CHARACTERS_DIR.glob("*_characters.json"))
    roots = {
        "scripts": SCRIPTS_DIR,
        "beliefs": BELIEFS_DIR,
        "subtitles": SUBTITLES_DIR,
        "segments": SEGMENTS_DIR,
        "captions": CAPTIONS_DIR,
    }
    if kind not in roots:
        raise ValueError(f"unknown artifact kind {kind!r}; expected one of "
                         f"{sorted(list(roots) + ['characters'])}")
    root = roots[kind]
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
