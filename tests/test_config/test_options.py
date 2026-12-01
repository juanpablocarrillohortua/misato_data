"""Behaviour of the options registry and translated text."""

import pytest

from misato import config
from misato._core.i18n import t


def test_option_context_restores_even_after_an_exception() -> None:
    with pytest.raises(RuntimeError), config.option_context(locale="en"):
        assert config.get_option("locale") == "en"
        raise RuntimeError
    assert config.get_option("locale") == "es"


def test_set_and_reset_option() -> None:
    config.set_option("locale", "en")
    assert t("common.count") == "Count"
    config.reset_option("locale")
    assert t("common.count") == "Conteo"


def test_unknown_option_raises_with_the_known_ones() -> None:
    with pytest.raises(KeyError, match="locale"):
        config.get_option("language")


def test_invalid_value_raises() -> None:
    with pytest.raises(ValueError, match="'es' or 'en'"):
        config.set_option("locale", "fr")


def test_unknown_text_key_raises() -> None:
    with pytest.raises(KeyError, match="nothing.here"):
        t("nothing.here")
