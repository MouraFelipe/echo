from __future__ import annotations

from tests import tk_stub  # noqa: F401

from types import SimpleNamespace

from main import NONE_MIC_LABEL, TranscriberApp
from tests.conftest import speakers


class FakeCombo:
    """Substitui ttk.Combobox só pro que _refresh_mic_devices usa: get/set/configure."""

    def __init__(self, initial: str = "") -> None:
        self._value = initial
        self.values: list[str] = []

    def get(self) -> str:
        return self._value

    def set(self, value: str) -> None:
        self._value = value

    def configure(self, values=None, **_kwargs) -> None:
        if values is not None:
            self.values = list(values)


def mic_app(*, current: str = NONE_MIC_LABEL, autoselect_done: bool = False) -> SimpleNamespace:
    app = SimpleNamespace()
    app.cmb_mic = FakeCombo(current)
    app._mic_devices = []
    app._mic_autoselect_done = autoselect_done
    return app


def mic1():
    return speakers(index=2, name="Microfone (Realtek)", sample_rate=44100, channels=1)


class TestMicAutoselect:
    def test_preselects_default_mic_on_first_refresh(self, monkeypatch):
        app = mic_app(current=NONE_MIC_LABEL, autoselect_done=False)
        monkeypatch.setattr("main.list_microphone_devices", lambda: [mic1()])
        monkeypatch.setattr("main.default_microphone_device", lambda devices: mic1())

        TranscriberApp._refresh_mic_devices(app)

        assert app.cmb_mic.get() == mic1().label
        assert app._mic_autoselect_done is True

    def test_no_devices_falls_back_to_none_and_retries_later(self, monkeypatch):
        app = mic_app(current=NONE_MIC_LABEL, autoselect_done=False)
        monkeypatch.setattr("main.list_microphone_devices", lambda: [])

        TranscriberApp._refresh_mic_devices(app)

        assert app.cmb_mic.get() == NONE_MIC_LABEL
        # nenhum microfone foi encontrado — ainda não "gastou" a chance de auto-selecionar
        assert app._mic_autoselect_done is False

    def test_does_not_override_explicit_none_after_autoselect_already_happened(self, monkeypatch):
        app = mic_app(current=NONE_MIC_LABEL, autoselect_done=True)
        monkeypatch.setattr("main.list_microphone_devices", lambda: [mic1()])

        TranscriberApp._refresh_mic_devices(app)

        assert app.cmb_mic.get() == NONE_MIC_LABEL

    def test_keeps_users_manual_choice(self, monkeypatch):
        other = speakers(index=3, name="Headset Mic", sample_rate=44100, channels=1)
        app = mic_app(current=other.label, autoselect_done=True)
        monkeypatch.setattr("main.list_microphone_devices", lambda: [mic1(), other])

        TranscriberApp._refresh_mic_devices(app)

        assert app.cmb_mic.get() == other.label

    def test_selection_missing_from_new_list_falls_back_to_none(self, monkeypatch):
        app = mic_app(current="Fone USB desconectado  ·  44100 Hz  ·  1 ch", autoselect_done=True)
        monkeypatch.setattr("main.list_microphone_devices", lambda: [mic1()])

        TranscriberApp._refresh_mic_devices(app)

        assert app.cmb_mic.get() == NONE_MIC_LABEL
