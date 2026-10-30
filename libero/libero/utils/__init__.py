"""Compatibility entry points for LIBERO's shared benchmark path configuration."""

from libero.libero import (
    config_file,
    get_default_path_dict,
    get_libero_path as _get_libero_path,
    libero_config_path,
    set_libero_default_path as set_libero_path,
)


def get_path_dict(root_location=None):
    """Return default paths for the package or the supplied benchmark root."""
    return get_default_path_dict(root_location)


def get_libero_path(key):
    """Return a named path using the shared defaults and optional YAML overrides."""
    return _get_libero_path(key)
