"""CARLA 1.0 CityObjectLabel names and RGB bytes in tag order. Wildcard 255 has no palette entry."""

import numpy as np

CARLA_LABELS = {
    tag: dict(name=name, color=color, description=description)
    for tag, (name, color, description) in enumerate(
        [
            ("NONE", (0, 0, 0), "Elements not categorized"),
            ("Roads", (128, 64, 128), "Ground where cars drive"),
            ("Sidewalks", (244, 35, 232), "Pedestrian/cyclist areas"),
            ("Buildings", (70, 70, 70), "Houses, skyscrapers, etc."),
            ("Walls", (102, 102, 156), "Individual standing walls"),
            ("Fences", (190, 153, 153), "Barriers, railings"),
            ("Poles", (153, 153, 153), "Small vertical poles"),
            ("TrafficLight", (250, 170, 30), "Traffic light boxes"),
            ("TrafficSigns", (220, 220, 0), "Regulatory signs"),
            ("Vegetation", (107, 142, 35), "Trees, hedges"),
            ("Terrain", (152, 251, 152), "Ground-level vegetation"),
            ("Sky", (70, 130, 180), "Open sky"),
            ("Pedestrians", (220, 20, 60), "Walking humans"),
            ("Rider", (255, 0, 0), "Humans riding vehicles"),
            ("Car", (0, 0, 142), "Cars, vans"),
            ("Truck", (0, 0, 70), "Trucks"),
            ("Bus", (0, 60, 100), "Buses"),
            ("Train", (0, 80, 100), "Trains"),
            ("Motorcycle", (0, 0, 230), "Motorcycles"),
            ("Bicycle", (119, 11, 32), "Bicycles"),
            ("Static", (110, 190, 160), "Immovable elements"),
            ("Dynamic", (170, 120, 50), "Changeable positions"),
            ("Other", (55, 90, 80), "Unspecified elements"),
            ("Water", (45, 60, 150), "Horizontal water"),
            ("RoadLines", (157, 234, 50), "Road markings"),
            ("Ground", (81, 0, 81), "Ground-level structures"),
            ("Bridge", (150, 100, 100), "Bridge structures"),
            ("RailTrack", (230, 150, 140), "Train/subway tracks"),
            ("GuardRail", (180, 165, 180), "Crash barriers"),
            ("Rock", (180, 130, 70), "Rocks"),
        ]
    )
}
TAG_BY_NAME = {info["name"]: tag for tag, info in CARLA_LABELS.items()}
PALETTE_RGB = np.array(
    [CARLA_LABELS[tag]["color"] for tag in range(len(CARLA_LABELS))], dtype=np.uint8
)
PALETTE_RGB.setflags(write=False)
UNKNOWN_RGB = (128, 128, 128)
