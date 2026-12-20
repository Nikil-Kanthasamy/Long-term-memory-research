import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ltm.config import load_env_file


class EnvironmentFilePermissionTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "POSIX ownership and permissions are required")
    def test_loads_owner_only_environment_file(self):
        key = "LTM_TEST_PRIVATE_ENV_VALUE"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(f"{key}=private-value\n", encoding="utf-8")
            path.chmod(0o600)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(key, None)
                load_env_file(path)
                self.assertEqual(os.environ[key], "private-value")
                os.environ.pop(key, None)

    @unittest.skipUnless(os.name == "posix", "POSIX ownership and permissions are required")
    def test_refuses_group_or_world_accessible_environment_file(self):
        key = "LTM_TEST_UNSAFE_ENV_VALUE"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(f"{key}=must-not-load\n", encoding="utf-8")
            path.chmod(0o644)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(key, None)
                with self.assertRaisesRegex(PermissionError, "chmod 600"):
                    load_env_file(path)
                self.assertNotIn(key, os.environ)

    @unittest.skipUnless(os.name == "posix", "POSIX symbolic-link protections are required")
    def test_refuses_symbolic_link_even_when_target_is_owner_only(self):
        key = "LTM_TEST_SYMLINK_ENV_VALUE"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "private-source"
            link = root / ".env"
            target.write_text(f"{key}=must-not-load\n", encoding="utf-8")
            target.chmod(0o600)
            link.symlink_to(target)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(key, None)
                with self.assertRaises(OSError):
                    load_env_file(link)
                self.assertNotIn(key, os.environ)

    def test_refuses_non_regular_environment_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env-directory"
            path.mkdir()
            with self.assertRaisesRegex(PermissionError, "regular file"):
                load_env_file(path)


if __name__ == "__main__":
    unittest.main()
