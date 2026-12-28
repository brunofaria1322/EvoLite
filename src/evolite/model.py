"""Open ONNX models."""

from os import PathLike
from pathlib import Path

import onnx


class OnnxModel:
    """An ONNX model opened by EvoLite."""

    def __init__(self, proto: onnx.ModelProto) -> None:
        # shortcut: only the main graph is read, so refuse models that keep weights
        # elsewhere; read those places too when someone needs such a model.
        graph = proto.graph
        subgraphs = {onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS}
        if any(a.type in subgraphs for node in graph.node for a in node.attribute):
            raise ValueError("EvoLite can't read models with If, Loop or Scan yet")
        if proto.functions:
            raise ValueError("EvoLite can't read models with ONNX functions yet")
        if graph.sparse_initializer:
            raise ValueError("EvoLite can't read models with sparse weights yet")
        self._proto = proto


def load_model(path: str | PathLike[str]) -> OnnxModel:
    """Open an ONNX file.

    Args:
        path: The `.onnx` file.

    Raises:
        FileNotFoundError: There is no file at `path`.
        ValueError: The file is not a valid ONNX model, or EvoLite can't read it.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"no such file: {path}")
    try:
        onnx.checker.check_model(path)
    except onnx.checker.ValidationError as error:
        raise ValueError(f"{path} is not a valid ONNX model: {error}") from error
    # Names and shapes are enough for now, so weights in separate files stay on disk.
    proto = onnx.load(path, load_external_data=False)
    return OnnxModel(proto)
