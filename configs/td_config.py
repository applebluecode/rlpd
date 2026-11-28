def get_config():
    return {
        "actor_lr": 3e-4,
        "critic_lr": 3e-4,
        "hidden_dims": (256, 256),
        "discount": 0.99,
        "num_qs": 2,
        "tau": 0.005,
        "critic_layer_norm": False,
    }
