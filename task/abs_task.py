class AbsTask:
    def __init__(self):
        pass

    def reset(self):
        observation, info = self.env.reset()
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward, terminated, truncated, info

    def close(self):
        self.close()

    def random_action(self):
        action = self.env.action_space.sample()
        return action

    def set_seed(self, seed=0):
        self.env.action_space.seed(seed)
        # self.env.set_seed(seed)
