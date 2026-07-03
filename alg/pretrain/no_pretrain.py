class NoPretrain:
    def __init__(self, device):
        self.device = device

    def pretrain(
        self,
        training_alg,
        env,
        agent,
        replay_buffer,
        feedback_collector,
        reward_model,
        logger,
        eval_env=None,
    ):
        return 0
