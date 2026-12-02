import torch
from .gru import GRUClassifier
from .cnn_lstm import CNNLSTMClassifier
from .inception_time import InceptionTimeClassifier
from .transformer import TransformerClassifier


MODEL_REGISTRY = {
    "gru": GRUClassifier,
    "cnn_lstm": CNNLSTMClassifier,
    "inception_time": InceptionTimeClassifier,
    "transformer": TransformerClassifier,
}

def build_model(model_name, model_config):

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(MODEL_REGISTRY)}"
        )

    model_class = MODEL_REGISTRY[model_name]
    return model_class(**model_config)



def save_checkpoint(
    path,
    model,
    model_name,
    model_config,
    epoch,
    val_loss,
    val_metrics,
    features,
    seed,
    threshold=0.5,
):

    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "features": features,
            "seed": seed,
            "epoch": epoch,
            "val_loss": val_loss,
            "val_metrics": val_metrics,
            "threshold": threshold,
        },
        path,
    )


def load_checkpoint(path, device):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )
    model = build_model(
        checkpoint["model_name"],
        checkpoint["model_config"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()
    return model, checkpoint









