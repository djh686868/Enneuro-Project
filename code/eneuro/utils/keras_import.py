"""Convert built Keras Sequential dense networks into native trainable layers."""
from ..base import functions as F
from ..nn.module import Linear, Sequential
from .model_state import load_model_state_dict


def from_keras(source):
    """Import the forward and weights of a single-input, rank-two Dense MLP."""
    import keras

    if type(source) is not keras.Sequential or not source.built:
        raise ValueError("Expected a built keras.Sequential model")
    if len(source.inputs) != 1 or len(source.inputs[0].shape) != 2:
        raise ValueError("Keras Dense import requires one rank-2 input (batch, features)")
    activations = {
        keras.activations.linear: None,
        keras.activations.relu: F.relu,
        keras.activations.sigmoid: F.sigmoid,
        keras.activations.softmax: F.softmax,
    }
    layers = []
    for layer in source.layers:
        if type(layer) is keras.layers.InputLayer:
            continue
        if type(layer) is keras.layers.Dense:
            arrays = layer.get_weights()
            if len(arrays) != 1 + int(layer.use_bias) or arrays[0].ndim != 2:
                raise ValueError(f"Expected a dense kernel and optional bias at {layer.name!r}")
            kernel = arrays[0]
            if kernel.dtype.name != layer.compute_dtype or kernel.dtype.kind != "f":
                raise ValueError(f"Unsupported Keras dtype policy at {layer.name!r}")
            linear = Linear(layer.units, nobias=not layer.use_bias, dtype=kernel.dtype.name)
            linear.in_size = kernel.shape[0]
            state = {"W": kernel}
            if layer.use_bias:
                state["b"] = arrays[1]
            load_model_state_dict(linear, state)
            for param in linear.params():
                param.requires_grad = bool(source.trainable and layer.trainable)
            layers.append(linear)
        elif type(layer) is not keras.layers.Activation:
            raise ValueError(f"Unsupported Keras layer {type(layer).__name__} at {layer.name!r}")
        if layer.activation not in activations:
            raise ValueError(f"Unsupported Keras activation at {layer.name!r}")
        activation = activations[layer.activation]
        if activation is not None:
            layers.append(activation)
    return Sequential(*layers)
