# Open a model

EvoLite works on neural networks saved as [ONNX](https://onnx.ai/) files, a format that most frameworks can export to.

## Export your model to ONNX

Already have an `.onnx` file? Go straight to [opening it](#open-the-file).

=== "PyTorch"

    Install `onnxscript` first; PyTorch needs it to export.

    ```python
    import torch

    model.eval()
    example = torch.randn(1, 3, 32, 32)  # one input, in the shape your model expects
    torch.onnx.export(model, (example,), "model.onnx")
    ```

    More in the [PyTorch documentation](https://docs.pytorch.org/docs/stable/onnx_export.html).

=== "Keras"

    With the TensorFlow backend, install `tf2onnx` first; with JAX, `jax2onnx`. PyTorch needs nothing more.

    ```python
    model.export("model.onnx", format="onnx")
    ```

    If Keras says the model was never called, run it once on any input first.
    This happens when you have just loaded it from a file.

    More in the [Keras documentation](https://keras.io/api/models/model_saving_apis/export/).

=== "scikit-learn"

    For neural networks, such as `MLPClassifier`. Install `skl2onnx` and `packaging` first.

    ```python
    from pathlib import Path

    from skl2onnx import to_onnx

    example = X_train[:1].astype("float32")  # one row of your training data
    Path("model.onnx").write_bytes(to_onnx(model, example).SerializeToString())
    ```

    More in the [skl2onnx documentation](https://onnx.ai/sklearn-onnx/).

!!! note "Two files?"
    Some exporters, such as PyTorch's, save the weights in a second file: `model.onnx.data`.
    Keep both files in the same folder: EvoLite can't open one without the other.

## Open the file

```python
import evolite

model = evolite.load_model("model.onnx")
```

Opening a model never changes the file.

## If it doesn't open

[`load_model`][evolite.load_model] checks the file first, and says what is wrong:

| The error says | What it means |
| --- | --- |
| `no such file` | There is no file at that path. A relative path starts from the folder you run Python in. |
| `is not a valid ONNX model` | The file is damaged, is not an ONNX file, or its second file with the weights is missing. |
| `can't read models with If, Loop or Scan yet` | Parts of the model run only sometimes, or many times. |
| `can't read models with ONNX functions yet` | The model groups operations into reusable blocks. |
| `can't read models with sparse weights yet` | Some weights are stored without their zeros. |

The last three are valid models that EvoLite doesn't support yet.
If you need one of them, please [open an issue](https://github.com/brunofaria1322/EvoLite/issues/new/choose).
