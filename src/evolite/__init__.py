"""EvoLite: Automatic neural network compression."""

from importlib.metadata import version

from evolite.model import OnnxModel, load_model

__all__ = ["OnnxModel", "load_model"]

__version__ = version("evolite")
