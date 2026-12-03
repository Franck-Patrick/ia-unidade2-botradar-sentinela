"""BotRadar — smoke test da interface Streamlit (sem navegador)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "projeto1_bots" / "app.py")


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(APP, default_timeout=240).run()


def sem_erro(at):
    assert not at.exception, [e.value for e in at.exception]


def test_carrega(app):
    sem_erro(app)
    assert len(app.tabs) == 4


def test_todos_os_botoes(app):
    at = app
    for i in range(len(at.button)):
        at = at.button[i].click().run()
        sem_erro(at)


@pytest.mark.parametrize("atributo", ["curtidas", "tweets", "seguidores", "seguindo", "razao_seguidores"])
def test_atributo_do_grafico(atributo):
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.selectbox[0].set_value(atributo)
    sem_erro(at.run())


def test_slider_de_arvores():
    at = AppTest.from_file(APP, default_timeout=240).run()
    for v in (20, 400):
        at.slider[0].set_value(v)
        at = at.run()
        sem_erro(at)
