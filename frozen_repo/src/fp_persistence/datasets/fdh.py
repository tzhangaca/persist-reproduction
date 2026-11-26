from typing import NoReturn

from ..config import ConfigurationError
from .base import ManifestAdapter


class FraudDetectionHandbookAdapter(ManifestAdapter):
    """Manifest-gated simulator adapter scaffold."""

    environment = "fraud_detection_handbook"
    source_type = "simulator"

    def load_static_csv(self, *_: object, **__: object) -> NoReturn:
        raise ConfigurationError("FDH is a simulator and cannot be loaded as a generic CSV")

    def require_generator_provenance(self) -> None:
        generator = self.settings.get("generator", {})
        required = ("implementation_source", "generator_version", "generator_seed", "generator_parameters")
        if any(generator.get(field) in (None, "UNSET") for field in required):
            raise ConfigurationError("FDH generator provenance and choices remain unresolved")

