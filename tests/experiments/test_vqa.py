"""``vqa``: the contract, the gold reader path, and the video path."""

from dataclasses import dataclass

import pytest

from lfvqa.experiments.tools import vqa
from lfvqa.experiments.tools.spec import Evidence


def args(t0=100.0, t1=140.0, q="what is on the table?"):
    return vqa.VqaArgs(t_start=t0, t_end=t1, question=q)


# --- contract ----------------------------------------------------------------

def test_span_cap_names_the_fix():
    with pytest.raises(ValueError, match="find_clips"):
        vqa.SPEC.validate(args(0.0, 200.0))
    vqa.SPEC.validate(args(0.0, 90.0))            # at the cap is fine


def test_empty_question_rejected():
    with pytest.raises(ValueError, match="question"):
        vqa.SPEC.validate(args(q="  "))


def test_spec_admits_read_class_with_a_waiver():
    assert vqa.SPEC.reads(Evidence.read) and vqa.SPEC.waiver
    assert vqa.SPEC.text_caps == {"text": vqa.MAX_ANSWER_CHARS}


# --- regular/fast: the video path --------------------------------------------

def test_video_path_passes_the_question_and_budgets():
    seen = {}

    def ask(t0, t1, system, user, *, max_frames, max_fps):
        seen.update(user=user, max_frames=max_frames, max_fps=max_fps)
        return "  A bottle of pickled garlic.  "

    obs = vqa.from_video(ask, args())
    assert obs == {"text": "A bottle of pickled garlic."}
    assert seen["user"] == "what is on the table?"
    assert seen["max_frames"] == vqa.MAX_FRAMES and seen["max_fps"] == vqa.MAX_FPS


# --- fast: the span's captions, no model --------------------------------------

@dataclass
class Cap:
    t_start: float
    t_end: float
    text: str


def test_fast_returns_the_spans_captions_and_says_no_model_watched():
    caps = [Cap(100.0, 110.0, "The video shows a jar on the table."),
            Cap(110.0, 120.0, "A woman opens it.")]
    obs = vqa.from_captions(lambda a, b: caps, 7000.0, args(100.0, 118.0))
    assert obs["text"].startswith("No model watched this clip.")
    assert "100-120s" in obs["text"]                         # the grid windows
    assert "a jar on the table. A woman opens it." in obs["text"]
    assert "The video shows" not in obs["text"]              # preamble stripped


def test_fast_falls_back_to_leading_sentences_when_the_span_is_dense():
    long = "First thing happens here. " + "elaboration " * 60
    caps = [Cap(float(i * 10), float(i * 10 + 10), long) for i in range(9)]
    obs = vqa.from_captions(lambda a, b: caps, 7000.0, args(0.0, 90.0))
    assert obs["text"].count("First thing happens here.") == 9
    assert "elaboration" not in obs["text"]


def test_fast_no_caption_says_so():
    obs = vqa.from_captions(lambda a, b: [], 7000.0, args())
    assert "No description" in obs["text"]


# --- gold: the scene reader --------------------------------------------------

SCENE = {"scene_number": 5, "heading": "INT. JUKE JOINT - NIGHT",
         "t_start": 88.0, "t_end": 150.0}
EVENTS = [
    {"type": "direction", "text": "A jar of pickled garlic sits on the table."},
    {"type": "dialogue", "character": "ANNIE", "text": "What was in the jar?"},
]


def test_gold_reader_sees_unattributed_scene_text_and_the_question():
    seen = {}

    def ask_text(system, user):
        seen.update(system=system, user=user)
        return "A jar of pickled garlic."

    obs = vqa.from_scene(ask_text, lambda a, b: [SCENE], lambda sc: EVENTS, args())
    assert obs == {"text": "A jar of pickled garlic."}
    assert "pickled garlic sits" in seen["user"]          # direction verbatim
    assert '- "What was in the jar?"' in seen["user"]     # dialogue unattributed
    assert "ANNIE" not in seen["user"]                    # label stripped
    assert "Question: what is on the table?" in seen["user"]
    # the D2 surface guard is in the reader's standing instructions
    assert "unspoken thoughts" in seen["system"]
    assert "cannot tell" in seen["system"]


def test_gold_off_script_span_answers_honestly_without_a_model_call():
    def ask_text(system, user):                            # must not be reached
        raise AssertionError("reader called with no scene text")

    obs = vqa.from_scene(ask_text, lambda a, b: [], lambda sc: [], args())
    assert "No scene text" in obs["text"]


def test_gold_context_is_capped():
    huge = [{"type": "direction", "text": "word " * 5000}]
    seen = {}

    def ask_text(system, user):
        seen["user"] = user
        return "ok"

    vqa.from_scene(ask_text, lambda a, b: [SCENE], lambda sc: huge, args())
    assert len(seen["user"]) < vqa.MAX_SCENE_CHARS + 200


# --- fast is text QA over the captions (2026-09-10) ---------------------------

def test_fast_qa_lists_the_captions_and_returns_the_readers_answer():
    class Cap:
        def __init__(self, a, b, t): self.t_start, self.t_end, self.text = a, b, t
    caps = [Cap(100.0, 110.0, "A man reads a letter at a desk."),
            Cap(110.0, 120.0, "He takes off his glasses and smiles.")]
    calls = []
    def ask_text(system, user, max_tokens=None):
        calls.append((system, user)); return "He smiles after reading the letter."
    obs = vqa.from_captions_qa(ask_text, lambda a, b: caps, 7000.0,
                               args(100.0, 118.0, q="What does he do?"))
    assert obs == {"text": "He smiles after reading the letter."}
    system, user = calls[0]
    assert system == vqa.CAPTIONS_SYSTEM and "cannot tell" in system
    assert "[100-110s] A man reads a letter" in user and "Question: What does he do?" in user


def test_fast_qa_with_no_captions_says_so_without_a_call():
    obs = vqa.from_captions_qa(lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")),
                               lambda a, b: [], 7000.0, args())
    assert "No description" in obs["text"]
