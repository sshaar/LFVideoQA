"""Tests for subtitle title-matching and verification.

    pytest tests/test_subtitles.py

No network and no API key: the download path is thin, and everything that decides
*which* subtitle to keep is a pure function tested here. Every case below is a real
wrong-download found in ``data/subtitles/`` — these are regression tests for files
that actually shipped, not hypotheticals.
"""
from __future__ import annotations

import pytest
from lfvqa.dataset.subtitles.match import pick_best, title_overlap, verify_result
from lfvqa.dataset.subtitles.movies import Movie, parse_slug
from lfvqa.dataset.subtitles.verify import release_episode, release_title, srt_words


def film(slug="sinners-2025", title="Sinners", year=2025, imdb_id=None) -> Movie:
    return Movie(slug=slug, title=title, year=year, imdb_id=imdb_id)


def episode(slug="severance-210-cold-harbor-2025", title="severance", year=2025,
            season=2, ep=10, imdb_id=None) -> Movie:
    return Movie(slug=slug, title=title, year=year, imdb_id=imdb_id,
                 season=season, episode=ep, episode_title="cold harbor")


def result(imdb_id=None, feature_type="Movie", movie_name=None, year=None,
           season=None, ep=None, parent_title=None, title=None, hi=False) -> dict:
    return {"attributes": {
        "hearing_impaired": hi,
        "files": [{"file_id": 1}],
        "feature_details": {"imdb_id": imdb_id, "feature_type": feature_type,
                            "movie_name": movie_name, "title": title, "year": year,
                            "season_number": season, "episode_number": ep,
                            "parent_title": parent_title}}}


class TestParseSlug:
    def test_episode_slug_yields_series_season_episode(self):
        # -210- is season 2, episode 10. The catalog's clean_title for this slug is
        # the welded "SeveranceCold Harbor", which is why the slug is parsed instead.
        assert parse_slug("severance-210-cold-harbor-2025", is_series=True) == (
            "severance", 2, 10, "cold harbor")

    def test_two_digit_episode(self):
        assert parse_slug("baby-reindeer-104-episode-4-2024", is_series=True)[1:3] == (1, 4)
        assert parse_slug("succession-403-connors-wedding-2023", is_series=True)[1:3] == (4, 3)

    def test_multiword_series_name(self):
        title, season, ep, _ = parse_slug(
            "queen-charlotte-a-bridgerton-story-106-crown-jewels-2023", is_series=True)
        assert (title, season, ep) == ("queen charlotte a bridgerton story", 1, 6)

    def test_film_is_never_parsed_as_an_episode(self):
        # is_series comes from the catalog: a bare -NNN- in a film slug is just a number.
        assert parse_slug("john-wick-chapter-4-2023", is_series=False) == (
            "john wick chapter 4", None, None, None)

    def test_film_slug_drops_the_year(self):
        assert parse_slug("sinners-2025", is_series=False)[0] == "sinners"

    def test_series_slug_without_episode_code_degrades_to_a_title(self):
        assert parse_slug("some-show-2024", is_series=True) == ("some show", None, None, None)


class TestTitleOverlap:
    def test_ignores_articles(self):
        assert title_overlap("The Holdovers", "Holdovers.2023.1080p") == 1.0

    def test_detects_a_different_title(self):
        assert title_overlap("Severance", "pearl.harbor.through.the.eyes.of.japan") == 0.0

    def test_partial_match_is_partial(self):
        # "Spider-Man Lotus" is a fan film, not "Spider-Man: Across the Spider-Verse".
        assert title_overlap("Spider-Man Across the Spider-Verse", "Spider.Man.Lotus") == 0.5

    def test_apostrophes_fold_away(self):
        # The slug says "the-handmaids-tale"; the real title is "The Handmaid's Tale",
        # which tokenizes to handmaid+s and once made us REJECT the correct file at 50%.
        assert title_overlap("the handmaids tale", "The Handmaid's Tale") == 1.0
        assert title_overlap("dead mans hand", "Dead Man's Hand") == 1.0


class TestVerifyResult:
    def test_imdb_id_match_settles_it(self):
        v = verify_result(film(imdb_id="31193180"), result(imdb_id="tt31193180"))
        assert v.ok and "imdb_id" in v.reason

    def test_imdb_id_mismatch_is_refused(self):
        assert not verify_result(film(imdb_id="111"), result(imdb_id="tt999")).ok

    def test_film_title_mismatch_is_refused(self):
        # The bug that saved a Tom & Jerry cartoon as baby-reindeer-104.
        v = verify_result(film(title="Baby Reindeer"), result(movie_name="Baby Puss", year=1943))
        assert not v.ok and "title mismatch" in v.reason

    def test_film_year_mismatch_is_refused(self):
        v = verify_result(film(title="Sinners", year=2025),
                          result(movie_name="Sinners", year=1990))
        assert not v.ok and "year" in v.reason

    def test_film_year_is_tolerant_by_one(self):
        assert verify_result(film(title="Sinners", year=2025),
                             result(movie_name="Sinners", year=2024)).ok

    def test_episode_requires_matching_season_and_episode(self):
        # nobody-wants-this-101-pilot was satisfied by S01E04 under the old code.
        v = verify_result(episode(title="nobody wants this", season=1, ep=1),
                          result(feature_type="Episode", season=1, ep=4,
                                 parent_title="Nobody Wants This"))
        assert not v.ok and "S01E01" in v.reason and "S01E04" in v.reason

    def test_episode_accepts_the_right_numbers_and_series(self):
        v = verify_result(episode(),
                          result(feature_type="Episode", season=2, ep=10,
                                 parent_title="Severance"))
        assert v.ok

    def test_episode_refuses_a_different_series_with_the_same_numbers(self):
        v = verify_result(episode(),
                          result(feature_type="Episode", season=2, ep=10,
                                 parent_title="Pearl Harbor Through the Eyes of Japan"))
        assert not v.ok and "series title mismatch" in v.reason

    def test_episode_refuses_a_film_result(self):
        # poker-face-101 got the film "Dead Man's Hand" because the episode is titled
        # "Dead Man's Hand".
        v = verify_result(episode(title="poker face", season=1, ep=1),
                          result(feature_type="Movie", movie_name="Dead Mans Hand"))
        assert not v.ok

    def test_film_refuses_an_episode_result(self):
        assert not verify_result(film(), result(feature_type="Episode", season=1, ep=1)).ok

    def test_episode_without_numbers_is_refused(self):
        assert not verify_result(episode(), result(feature_type="Episode",
                                                   parent_title="Severance")).ok


class TestPickBest:
    def test_returns_the_first_verified_result(self):
        results = [result(movie_name="Wrong Film", year=2000),
                   result(movie_name="Sinners", year=2025)]
        best, reason = pick_best(film(), results)
        assert best is results[1]

    def test_refuses_when_nothing_verifies(self):
        # The whole point: no file beats the wrong file.
        best, reason = pick_best(film(title="Baby Reindeer"),
                                 [result(movie_name="Baby Puss", year=1943)])
        assert best is None and "no result verified" in reason

    def test_empty_results(self):
        assert pick_best(film(), []) == (None, "no results")

    def test_prefers_a_non_hearing_impaired_verified_result(self):
        hi = result(movie_name="Sinners", year=2025, hi=True)
        clean = result(movie_name="Sinners", year=2025, hi=False)
        best, _ = pick_best(film(), [hi, clean])
        assert best is clean

    def test_falls_back_to_hearing_impaired_rather_than_nothing(self):
        hi = result(movie_name="Sinners", year=2025, hi=True)
        best, _ = pick_best(film(), [hi])
        assert best is hi


class TestReleaseParsing:
    def test_extracts_the_title_a_release_names(self):
        assert release_title("Christmas.Full.of.Grace.2022.1080p.WEB-DL") == "christmas full of grace"

    def test_encoding_noise_names_no_title(self):
        # Must stay empty: "names a different title" is evidence, "names nothing" is not.
        assert release_title("720p.AMZN.WEB-DL.DDP5.1.Atmos.H.264-FLUX") == ""

    def test_stops_at_an_episode_marker(self):
        assert release_title("Nobody.Wants.This.S01E04.NF.WEBRip") == "nobody wants this"

    def test_year_inside_the_expected_title_is_not_a_delimiter(self):
        # "Argentina, 1985" (2022) — stopping at the first year would read this as
        # "argentina" and condemn a correct file.
        assert release_title("Argentina.1985.2022.SPANISH.WEBRip.x264-RARBG",
                             expected="Argentina 1985") == "argentina 1985"

    def test_year_outside_the_expected_title_still_delimits(self):
        assert release_title("Sinners.2025.1080p.WEB-DL", expected="Sinners") == "sinners"

    @pytest.mark.parametrize("release,want", [
        ("Nobody.Wants.This.S01E04.NF.WEBRip", (1, 4)),
        ("Night.Court.S01E09.WEBRip.x264-XEN0N", (1, 9)),
        ("severance s02e10", (2, 10)),
        ("Sinners.2025.1080p", None),
    ])
    def test_release_episode(self, release, want):
        assert release_episode(release) == want


class TestSrtWords:
    def test_drops_cue_indices_timecodes_and_markup(self, tmp_path):
        srt = tmp_path / "f.en.srt"
        srt.write_text("1\n00:00:01,000 --> 00:00:03,000\n<i>Six months.</i>\n\n"
                       "2\n00:00:03,500 --> 00:00:06,000\nIt had taken me six months.\n",
                       encoding="utf-8")
        # The bare cue index is the trap: leaving "1"/"2" in injects a stray token
        # between every cue and breaks every n-gram spanning a cue boundary, which
        # understated overlap on files that were perfectly fine.
        assert srt_words(srt) == ["six", "months", "it", "had", "taken", "me", "six", "months"]

    def test_keeps_digits_that_are_spoken(self, tmp_path):
        srt = tmp_path / "f.en.srt"
        srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nRoom 237 is locked.\n", encoding="utf-8")
        assert srt_words(srt) == ["room", "237", "is", "locked"]
