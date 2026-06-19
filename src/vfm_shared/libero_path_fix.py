"""Patch libero's path resolution to use the currently installed package.

The global ``~/.libero/config.yaml`` bakes absolute paths to whichever
virtualenv/conda env first imported libero.  When you switch envs the
paths go stale and ``get_libero_path("init_states")`` points to a
non-existent directory.

Call ``patch_libero_paths()`` before any libero env creation to make
path resolution always derive from the *currently installed* package.
"""

import os


def patch_libero_paths():
    """Override ``get_libero_path`` so it resolves from the installed package."""
    try:
        import libero.libero as libero_mod
    except ImportError:
        return  # libero not installed, nothing to patch

    package_dir = os.path.dirname(os.path.abspath(libero_mod.__file__))
    _path_dict = {
        "benchmark_root": package_dir,
        "bddl_files": os.path.join(package_dir, "bddl_files"),
        "init_states": os.path.join(package_dir, "init_files"),
        "datasets": os.path.join(package_dir, "..", "datasets"),
        "assets": os.path.join(package_dir, "assets"),
    }

    def _get_libero_path(query_key):
        if query_key not in _path_dict:
            raise KeyError(
                f"Key {query_key} not found. Available keys: {list(_path_dict.keys())}"
            )
        return _path_dict[query_key]

    libero_mod.get_libero_path = _get_libero_path

    try:
        import libero.libero.utils as libero_utils
        libero_utils.get_libero_path = _get_libero_path
    except (ImportError, AttributeError):
        pass
