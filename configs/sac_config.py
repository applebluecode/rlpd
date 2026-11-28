from configs import td_config


def get_config():
    config = td_config.get_config()
    config.update(
        {
            "model_cls": "SACLearner",
            "temp_lr": 3e-4,
            "init_temperature": 1.0,
            "target_entropy": None,
            "backup_entropy": True,
            "critic_weight_decay": None,
        }
    )
    return config
