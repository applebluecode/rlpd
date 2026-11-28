from configs import sac_config


def get_config():
    config = sac_config.get_config()
    config.update(
        {
            "num_qs": 10,
            "num_min_qs": 2,
            "critic_layer_norm": True,
        }
    )
    return config
