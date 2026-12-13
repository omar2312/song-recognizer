"""Where the program's data files live (works from source and from the .exe)."""
import os
import sys


def base_dir():
    """Folder of the .exe when frozen by PyInstaller, else the project folder."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_path(*parts):
    return os.path.join(base_dir(), *parts)
