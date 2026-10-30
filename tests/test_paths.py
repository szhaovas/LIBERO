"""Check path resolution in fresh interpreters without simulator dependencies."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


REPOSITORY = Path(__file__).resolve().parents[1]


class PathConfigurationTests(unittest.TestCase):
    """Exercise optional configuration through both public path APIs."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config_directory = self.directory / "config"
        self.environment = {
            **os.environ,
            "LIBERO_CONFIG_PATH": str(self.config_directory),
            "PYTHONPATH": str(REPOSITORY),
        }

    def run_code(self, code):
        """Run real imports with closed stdin and isolated configuration."""
        return subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=self.directory,
            env=self.environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
        )

    def test_missing_config_uses_defaults_without_writing(self):
        self.run_code(
            "from pathlib import Path\n"
            "import libero.libero as paths\n"
            "from libero.libero import utils\n"
            "root = Path(paths.__file__).parent\n"
            "for key, suffix in {'benchmark_root': '.', 'bddl_files': 'bddl_files', "
            "'init_states': 'init_files', 'assets': 'assets', 'datasets': '../datasets'}.items():\n"
            "    assert Path(paths.get_libero_path(key)).resolve() == (root / suffix).resolve()\n"
            "    assert utils.get_libero_path(key=key) == paths.get_libero_path(key)\n"
            "assert utils.get_path_dict(root_location=str(root)) == paths.get_default_path_dict()\n"
        )
        self.assertFalse(self.config_directory.exists())

    def test_partial_config_overrides_only_specified_paths(self):
        self.config_directory.mkdir()
        config = self.config_directory / "config.yaml"
        contents = yaml.safe_dump({"datasets": str(self.directory)})
        config.write_text(contents)
        self.run_code(
            "from pathlib import Path\n"
            "import libero.libero as paths\n"
            "from libero.libero import utils\n"
            "assert paths.get_libero_path('datasets') == str(Path.cwd())\n"
            "assert utils.get_libero_path('datasets') == str(Path.cwd())\n"
            "assert paths.get_libero_path('assets') == paths.get_default_path_dict()['assets']\n"
        )
        self.assertEqual(config.read_text(), contents)

    def test_empty_config_uses_defaults(self):
        self.config_directory.mkdir()
        (self.config_directory / "config.yaml").touch()
        self.run_code(
            "from libero.libero import get_default_path_dict, get_libero_path\n"
            "assert get_libero_path('assets') == get_default_path_dict()['assets']\n"
        )

    def test_explicit_setters_create_config_and_preserve_all_paths(self):
        self.run_code(
            "from pathlib import Path\n"
            "import yaml\n"
            "import libero.libero as paths\n"
            "from libero.libero import utils\n"
            "for setter in (paths.set_libero_default_path, utils.set_libero_path):\n"
            "    setter(custom_location=str(Path.cwd()))\n"
            "    expected = paths.get_default_path_dict(str(Path.cwd()))\n"
            "    assert yaml.safe_load(Path(paths.config_file).read_text()) == expected\n"
            "    for key, value in expected.items():\n"
            "        assert paths.get_libero_path(key) == value\n"
            "        assert utils.get_libero_path(key) == value\n"
        )
        self.assertTrue((self.config_directory / "config.yaml").is_file())

    def test_defaults_follow_package_location_without_environment_override(self):
        # A separate package copy simulates moving the checkout and avoids the
        # developer's existing config while exercising the default config path.
        package = self.directory / "libero"
        inner_package = package / "libero"
        inner_package.mkdir(parents=True)
        (package / "__init__.py").touch()
        shutil.copyfile(
            REPOSITORY / "libero/libero/__init__.py",
            inner_package / "__init__.py",
        )
        self.environment.pop("LIBERO_CONFIG_PATH")
        self.environment["PYTHONPATH"] = str(self.directory)
        self.run_code(
            "from pathlib import Path\n"
            "import libero.libero as paths\n"
            "package = Path.cwd() / 'libero'\n"
            "assert Path(paths.config_file) == package / '.libero/config.yaml'\n"
            "assert Path(paths.get_libero_path('assets')).resolve() == package / 'libero/assets'\n"
        )
        self.assertFalse((package / ".libero").exists())


if __name__ == "__main__":
    unittest.main()
