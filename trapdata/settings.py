import configparser
import pathlib
import sys
from functools import lru_cache
from typing import Any, Optional, Union

import pydantic
import sqlalchemy
from pydantic import Field, ValidationError
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from rich import print as rprint

from trapdata import ml
from trapdata.common.filemanagement import default_database_dsn, get_app_dir
from trapdata.common.schemas import FilePath


def kivy_settings_path() -> pathlib.Path:
    project_root = pathlib.Path(__file__).parent
    return project_root / "ui" / "trapdata.ini"


def read_kivy_settings() -> dict[str, Any]:
    """
    Load settings set by user in the Kivy GUI app.
    """
    path = kivy_settings_path()
    if not path.exists():
        return {}
    config = configparser.ConfigParser()
    config.read(path)
    kivy_settings = [config.items(section) for section in config.sections()]
    kivy_settings_flat = dict([item for section in kivy_settings for item in section])
    null_values = ["None"]
    return {k: v for k, v in kivy_settings_flat.items() if v not in null_values}


class KivySettingsSource(PydanticBaseSettingsSource):
    """
    Settings source that reads values saved by the Kivy GUI settings panel.
    """

    def __init__(self, settings_cls: type[BaseSettings]):
        super().__init__(settings_cls)
        self._settings = read_kivy_settings()

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[Any, str, bool]:
        return self._settings.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return {
            field_name: self._settings[field_name]
            for field_name in self.settings_cls.model_fields
            if self._settings.get(field_name) is not None
        }


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ami_",
        extra="ignore",
        protected_namespaces=(),
    )

    # Can't use PyDantic DSN validator for database_url if sqlite filepath has spaces, see custom validator below
    database_url: Union[str, sqlalchemy.engine.URL] = Field(
        default_factory=default_database_dsn,
        title="Database connection string",
        description="Defaults to a local SQLite database that will automatically be created. Supports PostgreSQL.",
        json_schema_extra={"kivy_type": "string", "kivy_section": "paths"},
    )
    user_data_path: pathlib.Path = Field(
        default_factory=get_app_dir,
        title="Local directory for models, thumbnails & reports",
        description="Model weights are between 100-200Mb and will be downloaded the first time a model is used.",
        json_schema_extra={"kivy_type": "path", "kivy_section": "paths"},
    )
    image_base_path: Optional[pathlib.Path] = Field(
        default=None,
        title="Trap images",
        description=(
            "The root folder containing images from all nights that will be processed. "
            "It is recommended to start with a small sample."
        ),
        json_schema_extra={"kivy_type": "path", "kivy_section": "paths"},
    )
    localization_model: ml.models.ObjectDetectorChoice = Field(  # type: ignore[valid-type]
        default=ml.models.DEFAULT_OBJECT_DETECTOR,
        title="Localization model",
        description="Model & settings to use for object detection in original images from camera trap.",
        json_schema_extra={"kivy_type": "options", "kivy_section": "models"},
    )
    binary_classification_model: ml.models.BinaryClassifierChoice = Field(  # type: ignore[valid-type]
        default=ml.models.DEFAULT_BINARY_CLASSIFIER,
        title="Binary classification model",
        description="Model & settings to use for moth / non-moth classification of cropped images after object detection.",
        json_schema_extra={"kivy_type": "options", "kivy_section": "models"},
    )
    species_classification_model: ml.models.SpeciesClassifierChoice = Field(  # type: ignore[valid-type]
        default=ml.models.DEFAULT_SPECIES_CLASSIFIER,
        title="Species classification model",
        description=(
            "Model & settings to use for fine-grained species or taxon-level classification "
            "of cropped images after moth/non-moth detection."
        ),
        json_schema_extra={"kivy_type": "options", "kivy_section": "models"},
    )
    feature_extractor: ml.models.FeatureExtractorChoice = Field(  # type: ignore[valid-type]
        default=ml.models.DEFAULT_FEATURE_EXTRACTOR,
        title="Feature extractor used for image similarity search and occurrence tracking",
        description="CNN model for extracting the embedded feature vector of an image used for similarity comparisons.",
        json_schema_extra={"kivy_type": "options", "kivy_section": "models"},
    )
    classification_threshold: float = Field(
        default=0.6,
        title="Classification threshold",
        description="Only show results with a confidence score greater or equal to this value.",
        json_schema_extra={"kivy_type": "numeric", "kivy_section": "models"},
    )
    localization_batch_size: int = Field(
        default=8,
        title="Localization batch size",
        description=(
            "Number of images to process per-batch during localization. "
            "These are large images (e.g. 4096x2160px), smaller batch sizes are appropriate (1-10). "
            "Reduce this if you run out of memory."
        ),
        json_schema_extra={"kivy_type": "numeric", "kivy_section": "performance"},
    )
    classification_batch_size: int = Field(
        default=20,
        title="Classification batch size",
        description=(
            "Number of images to process per-batch during classification. "
            "These are small images (e.g. 50x100px), larger batch sizes are appropriate (10-200). "
            "Reduce this if you run out of memory."
        ),
        json_schema_extra={"kivy_type": "numeric", "kivy_section": "performance"},
    )
    num_workers: int = Field(
        default=4,
        title="DataLoader workers",
        description=(
            "Number of parallel subprocesses for the PyTorch DataLoader (image downloading & preprocessing). "
            "See https://pytorch.org/docs/stable/data.html"
        ),
        json_schema_extra={"kivy_type": "numeric", "kivy_section": "performance"},
    )

    # Antenna API worker settings
    antenna_api_base_url: str = Field(
        default="http://localhost:8000/api/v2",
        title="Antenna API Base URL",
        description="URL to the Antenna platform API for worker processing (should include /api/v2)",
        json_schema_extra={"kivy_type": "string", "kivy_section": "antenna"},
    )
    antenna_api_auth_token: str = Field(
        default="",
        title="Antenna API Token",
        description="Authentication token for your Antenna project",
        json_schema_extra={"kivy_type": "string", "kivy_section": "antenna"},
    )
    antenna_service_name: str = Field(
        default="AMI Data Companion",
        title="Antenna Service Name",
        description="Name for the processing service registration (hostname will be added automatically)",
        json_schema_extra={"kivy_type": "string", "kivy_section": "antenna"},
    )
    antenna_api_batch_size: int = Field(
        default=24,
        title="Antenna API Batch Size",
        description="Number of tasks to fetch from Antenna per batch",
        json_schema_extra={"kivy_type": "numeric", "kivy_section": "antenna"},
    )

    @pydantic.field_validator("image_base_path", "user_data_path", mode="before")
    @classmethod
    def validate_path(cls, v):
        """
        Expand relative paths into a normalized path.

        This is important because the `image_base_path` is currently
        stored in the database for objects and must be an exact match.
        """
        if v:
            return pathlib.Path(v).expanduser().resolve()
        else:
            return None

    @pydantic.field_validator("database_url")
    @classmethod
    def validate_database_dsn(cls, v):
        return sqlalchemy.engine.url.make_url(v)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            KivySettingsSource(settings_cls),
            file_secret_settings,
        )


class PipelineSettings(Settings):
    image_base_path: FilePath  # type: ignore[assignment]  # Override default settings to enforce image_base_path


cli_help_message = f"""
    Configuration for the CLI is currently set in the following sources, in order of priority:
        - The system environment (os.environ)
        - ".env" file (see ".env.example"), prefix settings with "AMI_"
        - Kivy settings panel in the GUI app
        - Directly in the Kivy settings file: {kivy_settings_path()}
    """


@lru_cache
def read_settings(*args, **kwargs) -> Settings:
    try:
        return Settings(*args, **kwargs)
    except ValidationError as e:
        # @TODO the validation errors could be printed in a more helpful way:
        rprint(cli_help_message)
        rprint(e)
        sys.exit(1)


if __name__ == "__main__":
    rprint(read_settings())
