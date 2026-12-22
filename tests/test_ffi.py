"""Tests for the lookup of the handlers that `ffi_call` equations call."""

import pytest

from oxijax import _compat, _ffi


def test_find_handler_capsule_returns_the_execute_stage():
    """The lookup returns the capsule of a handler that has more than one stage."""
    assert _ffi.find_handler_capsule("lapack_sgetrf_ffi") is not None


def test_find_handler_capsule_initializes_the_backend(monkeypatch):
    """A target that is missing from the registry is searched again after the initialization."""
    registries = iter([{}, {"target": {"execute": "capsule"}}])
    monkeypatch.setattr(_compat, "read_custom_call_targets", lambda platform: next(registries))
    assert _ffi.find_handler_capsule("target") == "capsule"


def test_find_handler_capsule_rejects_legacy_targets(monkeypatch):
    """A target that is a bare capsule, as the legacy custom call API registers it, raises."""
    monkeypatch.setattr(_compat, "read_custom_call_targets", lambda platform: {"target": "capsule"})
    with pytest.raises(ValueError, match="legacy custom call API"):
        _ffi.find_handler_capsule("target")


def test_find_handler_capsule_rejects_unknown_targets():
    """A target that no library registered raises a `ValueError`."""
    with pytest.raises(ValueError, match="is not registered"):
        _ffi.find_handler_capsule("oxijax_missing_target")
