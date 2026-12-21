from dataclasses import asdict, dataclass, field

CATEGORIES = ["Line", "Point"]
COLORS = {"Line": "#ffb545", "Point": "#22d3ee"}
SIZE = 1600
CENTER = SIZE / 2
RADIUS = SIZE * 0.48


@dataclass
class Settings:
    line_threshold: float = 5.0
    line_low_ratio: float = 0.8
    point_threshold: float = 6.0
    orange_color: str = "#e84032"
    blue_color: str = "#329cb9"
    orange_angle: float = 0
    blue_angle: float = 180
    marker_hue_tolerance: float = 30
    radius_ratio: float = 0.72
    glare_threshold: int = 205
    min_signal: float = 0.0
    filter_point_noise: bool = True
    video_frames: int = 40
    video_marker: str = ""
    colors: dict = field(default_factory=lambda: COLORS.copy())
    overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.video_marker:
            if (
                not isinstance(self.video_marker, str)
                or not self.video_marker.startswith("video-")
                or not self.video_marker[6:].isdigit()
                or "marker2" not in self.overrides.get(self.video_marker, {})
            ):
                raise ValueError("Укажите образец метки на кадре видео")
        if type(self.video_frames) is not int or not 4 <= self.video_frames <= 120:
            raise ValueError("video_frames must be between 4 and 120")
        if not isinstance(self.filter_point_noise, bool):
            raise ValueError("filter_point_noise must be boolean")
        if not 0.5 <= self.line_low_ratio <= 1:
            raise ValueError("line_low_ratio must be between 0.5 and 1")
        for name in ("line_threshold", "point_threshold"):
            if not 1 <= getattr(self, name) <= 30:
                raise ValueError(f"{name} must be between 1 and 30")
        if not 0.35 <= self.radius_ratio <= 0.98:
            raise ValueError("radius_ratio must be between 0.35 and 0.98")
        if not 5 <= self.marker_hue_tolerance <= 70:
            raise ValueError("marker_hue_tolerance must be between 5 and 70")
        if not 100 <= self.glare_threshold <= 255 or not 0 <= self.min_signal <= 40:
            raise ValueError("Invalid glare or minimum signal")
        for color in (self.orange_color, self.blue_color, *self.colors.values()):
            if len(color) != 7 or color[0] != "#":
                raise ValueError("Colors must be #RRGGBB")
            int(color[1:], 16)
        if set(self.colors) != set(CATEGORIES):
            raise ValueError("All categories require colors")

    def to_dict(self):
        return asdict(self)
