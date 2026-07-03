class ReplayBuffer(object):
    """Not needed."""

    def __init__(self, env, capacity, device):
        self.env = env
        self.device = device
        self.capacity = capacity

    def __len__(self):
        return 0
