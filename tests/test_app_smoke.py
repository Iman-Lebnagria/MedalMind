"""Smoke test: the app builds, and every tab survives the selections that usually break dashboards.

Run from the repo root:   python -m pytest tests/test_app_smoke.py
Importing app.py loads data/processed and builds all tabs, but does NOT start the server
(launch() only runs under `if __name__ == "__main__"`).
"""
import gradio as gr
import pytest

from src.config import MEDAL_ORDER


@pytest.fixture(scope="module")
def app_module():
    import app          # builds the whole interface once for all tests in this file
    return app


def _wired_tabs(app_module):
    """(update_fn, outputs) of every tab that is already wired to the filters (design-only tabs have none)."""
    return [(fn, outs) for fn, outs in app_module.tabs if outs]


def test_app_builds(app_module):
    assert isinstance(app_module.demo, gr.Blocks)


def test_the_core_tabs_are_wired_to_the_filters(app_module):
    assert len(_wired_tabs(app_module)) >= 2          # Overview and Global & Continental


def test_filter_choices_are_not_empty(app_module):
    assert app_module.country_choices and app_module.sport_choices


def _selections(app_module):
    country = app_module.country_choices[0][1]        # a real country code from the data
    sport = app_module.sport_choices[0]
    return {
        "nothing selected":        ([], [], MEDAL_ORDER),
        "none instead of lists":   (None, None, None),
        "one country":             ([country], [], MEDAL_ORDER),
        "one sport":               ([], [sport], MEDAL_ORDER),
        "one medal type":          ([], [], MEDAL_ORDER[:1]),
        "no medal ticked":         ([], [], []),
        "country that is absent":  (["XXX"], [], MEDAL_ORDER),      # zero rows: the classic trap
        "country + sport + medal": ([country], [sport], MEDAL_ORDER[:1]),
    }


def test_every_tab_handles_every_selection(app_module):
    """Each update_fn must return one value per output, whatever the filters select (even zero rows)."""
    for update_fn, outputs in _wired_tabs(app_module):
        for name, (nocs, sports, medals) in _selections(app_module).items():
            result = update_fn(nocs, sports, medals)
            assert len(result) == len(outputs), f"{update_fn.__module__}: wrong output count for '{name}'"