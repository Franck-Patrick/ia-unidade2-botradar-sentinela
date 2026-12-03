"""CloudCast — smoke test da interface Streamlit (sem navegador)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "projeto2_cloud" / "app.py")


def sem_erro(at):
    assert not at.exception, [e.value for e in at.exception]


def test_carrega():
    at = AppTest.from_file(APP, default_timeout=240).run()
    sem_erro(at)
    assert len(at.tabs) == 4


def test_todos_os_botoes_e_sliders():
    at = AppTest.from_file(APP, default_timeout=240).run()
    for i in range(len(at.button)):
        at = at.button[i].click().run()
        sem_erro(at)
    for i in range(len(at.slider)):
        for v in (at.slider[i].min, at.slider[i].max):
            at.slider[i].set_value(v)
            at = at.run()
            sem_erro(at)


@pytest.mark.parametrize("alvo", ["cpu", "mem"])
@pytest.mark.parametrize("h", [1, 3, 6, 12])
def test_horizonte_e_recurso(h, alvo):
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.select_slider[0].set_value(h).run()
    at.radio[0].set_value(alvo)
    sem_erro(at.run())
