"""Shared exceptions for Ironclad."""


class IroncladError(Exception):
    """Base exception for package-specific failures."""


class ConfigError(IroncladError):
    """Raised when config cannot be loaded or validated."""


class MissingDependencyError(IroncladError):
    """Raised when an optional runtime dependency is required but missing."""


class PaperTradingSafetyError(IroncladError):
    """Raised when a command would violate paper-only safety requirements."""
