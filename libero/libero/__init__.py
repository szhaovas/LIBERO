"""Resolve benchmark paths using package defaults and optional YAML overrides."""

import os

import yaml

import libero

# Config files are optional; importing LIBERO never creates directories or files.
libero_config_path = os.environ.get(
    "LIBERO_CONFIG_PATH",
    os.path.join(os.path.dirname(libero.__file__), ".libero"),
)
config_file = os.path.join(libero_config_path, "config.yaml")


def get_default_path_dict(custom_location=None):
    """Return benchmark paths relative to the package or a custom benchmark root."""
    if custom_location is None:
        benchmark_root_path = os.path.dirname(os.path.abspath(__file__))
    else:
        benchmark_root_path = custom_location

    # This is a default path for localizing all the default bddl files
    bddl_files_default_path = os.path.join(benchmark_root_path, "./bddl_files")

    # This is a default path for localizing all the default bddl files
    init_states_default_path = os.path.join(benchmark_root_path, "./init_files")

    # This is a default path for localizing all the default datasets
    dataset_default_path = os.path.join(benchmark_root_path, "../datasets")

    # This is a default path for localizing all the default assets
    assets_default_path = os.path.join(benchmark_root_path, "./assets")

    return {
        "benchmark_root": benchmark_root_path,
        "bddl_files": bddl_files_default_path,
        "init_states": init_states_default_path,
        "datasets": dataset_default_path,
        "assets": assets_default_path,
    }


def get_libero_path(query_key):
    """Return a named benchmark path, applying any configured per-key overrides.

    Missing or empty config files use package-relative defaults. A config file
    in LIBERO_CONFIG_PATH, or the package's .libero directory, may override any
    subset of those paths. Reading paths never writes a config file.
    """
    config = get_default_path_dict()
    try:
        with open(config_file, "r") as f:
            config.update(yaml.safe_load(f) or {})
    except FileNotFoundError:
        pass

    assert (
        query_key in config
    ), f"Key {query_key} not found in config file {config_file}. You need to modify it. Available keys are: {config.keys()}"
    path = config[query_key]
    if not os.path.exists(path):
        print(f"[Warning]: {query_key} path {path} does not exist!")
    return path


def set_libero_default_path(
    custom_location=os.path.dirname(os.path.abspath(__file__)),
):
    """Explicitly save all paths for a benchmark root, creating the config directory."""
    print(
        f"[Warning] You are changing the default path for Libero config. This will affect all the paths in the config file."
    )
    new_config = get_default_path_dict(custom_location)
    os.makedirs(libero_config_path, exist_ok=True)
    with open(config_file, "w") as f:
        yaml.safe_dump(new_config, f)
