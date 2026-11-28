from configs import drq_config


def get_config():
    config = drq_config.get_config()
    config.update(
        {
            "num_qs": 10,
            "num_min_qs": 1,
            "critic_layer_norm": True,
            "backup_entropy": False,
        }
    )
    return config
