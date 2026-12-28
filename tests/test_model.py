from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

import evolite


def save(path: Path, text: str) -> Path:
    """Write a small model that turns `x` into `y`, described in ONNX's text format."""
    # The part every test model shares: ONNX versions, input and output.
    header = """
        <ir_version: 10, opset_import: ["" : 20, "other" : 1]>
        test (float[1,2] x) => (float[1,2] y)
    """
    onnx.save(onnx.parser.parse_model(header + text), path)
    return path


def test_open_a_model(tmp_path: Path) -> None:
    """A valid model opens, whether its path is a `Path` or a string."""
    # One layer, with a 2x2 weight called w.
    text = "<float[2,2] w = {1, 2, 3, 4}> { y = MatMul(x, w) }"
    # The accent is on purpose: such paths often break on Windows.
    path = save(tmp_path / "modèle.onnx", text)
    assert isinstance(evolite.load_model(path), evolite.OnnxModel)
    assert isinstance(evolite.load_model(str(path)), evolite.OnnxModel)


def test_missing_file(tmp_path: Path) -> None:
    """A path with no file gives a clear error."""
    with pytest.raises(FileNotFoundError, match="no such file"):
        evolite.load_model(tmp_path / "missing.onnx")


# Runs twice: once with an empty file, once with a file that holds plain text.
@pytest.mark.parametrize("content", [b"", b"this is not a model"])
def test_not_a_model(tmp_path: Path, content: bytes) -> None:
    """A file that isn't a model is refused, even if its name ends in `.onnx`."""
    path = tmp_path / "fake.onnx"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="not a valid ONNX model"):
        evolite.load_model(path)


def test_if_is_refused(tmp_path: Path) -> None:
    """A model with an `If` is refused: its branches can hide weights."""
    # Each branch of an `If` is a small graph of its own. These copy x to z.
    text = """
        <bool c = {1}> {
            y = If (c) <
                then_branch = yes () => (float[1,2] z) { z = Identity(x) },
                else_branch = no () => (float[1,2] z) { z = Identity(x) }
            >
        }
    """
    with pytest.raises(ValueError, match="If, Loop or Scan"):
        evolite.load_model(save(tmp_path / "m.onnx", text))


def test_functions_are_refused(tmp_path: Path) -> None:
    """A model with ONNX functions is refused: they can hide layers."""
    # A function is a reusable block of operations, stored outside the main graph.
    text = """
        { y = Relu(x) }

        <domain: "other", opset_import: ["" : 20]>
        F (a) => (b) { b = Relu(a) }
    """
    with pytest.raises(ValueError, match="functions"):
        evolite.load_model(save(tmp_path / "m.onnx", text))


def test_sparse_weights_are_refused(tmp_path: Path) -> None:
    """A model with sparse weights is refused: they are stored in a separate list."""
    path = save(tmp_path / "m.onnx", "{ y = Relu(x) }")
    # The text format can't describe sparse weights, so add one to the saved model.
    model = onnx.load(path)
    # Sparse means only the non-zero values are stored. This one is [0, 0, 0, 1].
    values = helper.make_tensor("s", TensorProto.FLOAT, [1], [1.0])
    indices = helper.make_tensor("i", TensorProto.INT64, [1], [3])
    sparse = helper.make_sparse_tensor(values, indices, [4])
    model.graph.sparse_initializer.append(sparse)
    onnx.save(model, path)
    with pytest.raises(ValueError, match="sparse"):
        evolite.load_model(path)
