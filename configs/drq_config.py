from configs import pixel_config


def get_config():
    config = pixel_config.get_config()
    config.update(
        {
            "model_cls": "DrQLearner",
            "actor_lr": 3e-4,
            "critic_lr": 3e-4,
            "temp_lr": 3e-4,
            "discount": 0.99,
            "num_qs": 2,
            "tau": 0.005,
            "init_temperature": 0.1,
            "backup_entropy": True,
            "target_entropy": None,
            "critic_layer_norm": False,
        }
    )
    return config
