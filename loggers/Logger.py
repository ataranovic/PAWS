from abc import abstractmethod


class Logger:
    def __init__(self, project_cfg) -> None:
        self.project_cfg = project_cfg
        self.phase_name = "general"

    @abstractmethod
    def log(self, parameter: str, value: object, step: int, step_name=None):
        pass

    @abstractmethod
    def finish(self):
        pass

    @abstractmethod
    def log_video(self, video_id, video_frames, video_metrics, step):
        pass

    @abstractmethod
    def log_image(self, image_frame, image_metric, step, format="png"):
        pass

    def set_phase(self, name=""):
        self.phase_name = name
