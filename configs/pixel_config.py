def get_config():
    return {
        "hidden_dims": (256, 256),
        "cnn_features": (32, 64, 128, 256),
        "cnn_filters": (3, 3, 3, 3),
        "cnn_strides": (2, 2, 2, 2),
        "cnn_padding": "VALID",
        "latent_dim": 50,
        "encoder": "d4pg",
    }
