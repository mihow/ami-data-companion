"""
Tests for the settings module to ensure Pydantic v2 migration is successful.
"""

import os
import pathlib
import tempfile
from unittest import mock

try:
    import pytest
except ImportError:
    pytest = None

from pydantic import ValidationError

from trapdata.settings import (
    KivySettingsSource,
    Settings,
    kivy_settings_path,
    read_settings,
)


def test_settings_basic_instantiation():
    """Test that Settings can be instantiated with default values."""
    settings = Settings()

    assert settings is not None
    assert settings.classification_threshold == 0.6
    assert settings.localization_batch_size == 2
    assert settings.classification_batch_size == 20
    assert settings.num_workers == 1
    assert settings.image_base_path is None


def test_settings_with_custom_values():
    """Test that Settings can be instantiated with custom values."""
    settings = Settings(
        classification_threshold=0.8,
        localization_batch_size=4,
        num_workers=2,
    )

    assert settings.classification_threshold == 0.8
    assert settings.localization_batch_size == 4
    assert settings.num_workers == 2


def test_settings_env_var_override(monkeypatch):
    """Test that environment variables override default values."""
    monkeypatch.setenv("AMI_CLASSIFICATION_THRESHOLD", "0.75")
    monkeypatch.setenv("AMI_LOCALIZATION_BATCH_SIZE", "5")

    # Clear the cache to ensure new settings are read
    read_settings.cache_clear()

    settings = Settings()

    assert settings.classification_threshold == 0.75
    assert settings.localization_batch_size == 5


def test_path_validation():
    """Test that path fields are properly validated and normalized."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test with relative path
        settings = Settings(image_base_path=".")
        assert settings.image_base_path.is_absolute()

        # Test with absolute path
        settings = Settings(image_base_path=tmpdir)
        assert settings.image_base_path == pathlib.Path(tmpdir).resolve()

        # Test with expanduser
        settings = Settings(user_data_path="~/test")
        assert not str(settings.user_data_path).startswith("~")


def test_database_url_validation():
    """Test that database_url is properly validated."""
    settings = Settings(database_url="sqlite:///test.db")

    # Should be converted to SQLAlchemy URL object
    assert hasattr(settings.database_url, "drivername")
    assert settings.database_url.drivername == "sqlite"


def test_model_json_schema():
    """Test that the JSON schema is generated correctly for Kivy UI."""
    schema = Settings.model_json_schema()

    assert "properties" in schema
    assert "$defs" in schema or "definitions" in schema

    # Check that field metadata is preserved
    properties = schema["properties"]

    # Test image_base_path metadata
    assert "image_base_path" in properties
    assert properties["image_base_path"]["title"] == "Trap images"
    assert "kivy_type" in properties["image_base_path"]
    assert properties["image_base_path"]["kivy_type"] == "path"
    assert properties["image_base_path"]["kivy_section"] == "paths"

    # Test classification_threshold metadata
    assert "classification_threshold" in properties
    assert properties["classification_threshold"]["kivy_type"] == "numeric"
    assert properties["classification_threshold"]["kivy_section"] == "models"


def test_kivy_settings_source_nonexistent():
    """Test KivySettingsSource with non-existent config file."""
    with mock.patch("trapdata.settings.kivy_settings_path") as mock_path:
        mock_path.return_value = pathlib.Path("/nonexistent/file.ini")

        source = KivySettingsSource(Settings)
        result = source()

        assert result == {}


def test_kivy_settings_source_with_config():
    """Test KivySettingsSource with a valid config file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ini", delete=False) as f:
        f.write("[paths]\n")
        f.write("image_base_path = /test/path\n")
        f.write("\n")
        f.write("[models]\n")
        f.write("classification_threshold = 0.85\n")
        config_path = f.name

    try:
        with mock.patch("trapdata.settings.kivy_settings_path") as mock_path:
            mock_path.return_value = pathlib.Path(config_path)

            source = KivySettingsSource(Settings)
            result = source()

            assert "image_base_path" in result
            assert result["image_base_path"] == "/test/path"
            assert "classification_threshold" in result
            assert result["classification_threshold"] == "0.85"
    finally:
        os.unlink(config_path)


def test_kivy_settings_source_filters_none_values():
    """Test that KivySettingsSource filters out 'None' string values."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ini", delete=False) as f:
        f.write("[paths]\n")
        f.write("image_base_path = None\n")
        f.write("user_data_path = /valid/path\n")
        config_path = f.name

    try:
        with mock.patch("trapdata.settings.kivy_settings_path") as mock_path:
            mock_path.return_value = pathlib.Path(config_path)

            source = KivySettingsSource(Settings)
            result = source()

            # 'None' values should be filtered out
            assert "image_base_path" not in result
            assert "user_data_path" in result
            assert result["user_data_path"] == "/valid/path"
    finally:
        os.unlink(config_path)


def test_settings_extra_fields_ignored():
    """Test that extra fields are ignored as per model_config."""
    # Should not raise ValidationError due to extra='ignore'
    settings = Settings(unknown_field="value", classification_threshold=0.9)

    assert settings.classification_threshold == 0.9
    assert not hasattr(settings, "unknown_field")


def test_read_settings_cached():
    """Test that read_settings uses caching."""
    read_settings.cache_clear()

    settings1 = read_settings()
    settings2 = read_settings()

    # Should return the same instance due to lru_cache
    assert settings1 is settings2


def test_model_dump():
    """Test that model_dump works correctly (Pydantic v2 API)."""
    settings = Settings(
        classification_threshold=0.7,
        num_workers=4,
    )

    data = settings.model_dump()

    assert isinstance(data, dict)
    assert data["classification_threshold"] == 0.7
    assert data["num_workers"] == 4


def test_model_dump_json():
    """Test that model_dump_json works correctly (Pydantic v2 API)."""
    settings = Settings(classification_threshold=0.7)

    json_str = settings.model_dump_json()

    assert isinstance(json_str, str)
    assert "0.7" in json_str


if __name__ == "__main__":
    # Run basic smoke tests
    test_settings_basic_instantiation()
    test_settings_with_custom_values()
    test_path_validation()
    test_database_url_validation()
    test_model_json_schema()
    test_settings_extra_fields_ignored()
    test_model_dump()
    test_model_dump_json()
    print("All basic tests passed!")
