"""Environment/config loader with no third-party dependencies."""
import os
import stat


def load_env_file(path=".env"):
    """Load an owner-only dotenv file, refusing symlinks where supported."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if os.name == "posix" and not nofollow:
        try:
            os.lstat(path)
        except FileNotFoundError:
            return
        raise RuntimeError("safe .env loading requires POSIX O_NOFOLLOW support")
    if not nofollow:
        try:
            metadata = os.lstat(path)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(metadata.st_mode):
            raise PermissionError(".env must not be a symbolic link")
    flags |= nofollow
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise PermissionError(".env must be a regular file")
        if os.name == "posix":
            if metadata.st_uid != os.getuid():
                raise PermissionError(".env must be owned by the current user")
            if stat.S_IMODE(metadata.st_mode) & 0o077:
                raise PermissionError(
                    ".env permissions are too broad; restrict the file to owner access (chmod 600)"
                )
        with os.fdopen(descriptor, "r", encoding="utf-8") as env_file:
            descriptor = None
            for raw in env_file:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    finally:
        if descriptor is not None:
            os.close(descriptor)


def setting(name, default):
    return os.getenv(name, default)


def db_path():
    return setting("LTM_DB_PATH", "data/memory.sqlite3")


def top_k():
    try:
        return max(1, int(setting("LTM_TOP_K", "5")))
    except ValueError:
        return 5
