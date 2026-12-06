"""Semantic classes from CARLA 1.0 ObjectLabel.h and CityScapesPalette.h.

Names match carla.CityObjectLabel in Python. RGB values are bytes in sensor
tag order. Any (255) is a query wildcard and has no sensor palette entry.
"""

import numpy as np


CARLA_LABELS = {
    0: {'name': 'NONE', 'color': (0, 0, 0), 'description': 'Elements not categorized'},
    1: {'name': 'Roads', 'color': (128, 64, 128), 'description': 'Ground where cars drive'},
    2: {'name': 'Sidewalks', 'color': (244, 35, 232), 'description': 'Pedestrian/cyclist areas'},
    3: {'name': 'Buildings', 'color': (70, 70, 70), 'description': 'Houses, skyscrapers, etc.'},
    4: {'name': 'Walls', 'color': (102, 102, 156), 'description': 'Individual standing walls'},
    5: {'name': 'Fences', 'color': (190, 153, 153), 'description': 'Barriers, railings'},
    6: {'name': 'Poles', 'color': (153, 153, 153), 'description': 'Small vertical poles'},
    7: {'name': 'TrafficLight', 'color': (250, 170, 30), 'description': 'Traffic light boxes'},
    8: {'name': 'TrafficSigns', 'color': (220, 220, 0), 'description': 'Regulatory signs'},
    9: {'name': 'Vegetation', 'color': (107, 142, 35), 'description': 'Trees, hedges'},
    10: {'name': 'Terrain', 'color': (152, 251, 152), 'description': 'Ground-level vegetation'},
    11: {'name': 'Sky', 'color': (70, 130, 180), 'description': 'Open sky'},
    12: {'name': 'Pedestrians', 'color': (220, 20, 60), 'description': 'Walking humans'},
    13: {'name': 'Rider', 'color': (255, 0, 0), 'description': 'Humans riding vehicles'},
    14: {'name': 'Car', 'color': (0, 0, 142), 'description': 'Cars, vans'},
    15: {'name': 'Truck', 'color': (0, 0, 70), 'description': 'Trucks'},
    16: {'name': 'Bus', 'color': (0, 60, 100), 'description': 'Buses'},
    17: {'name': 'Train', 'color': (0, 80, 100), 'description': 'Trains'},
    18: {'name': 'Motorcycle', 'color': (0, 0, 230), 'description': 'Motorcycles'},
    19: {'name': 'Bicycle', 'color': (119, 11, 32), 'description': 'Bicycles'},
    20: {'name': 'Static', 'color': (110, 190, 160), 'description': 'Immovable elements'},
    21: {'name': 'Dynamic', 'color': (170, 120, 50), 'description': 'Changeable positions'},
    22: {'name': 'Other', 'color': (55, 90, 80), 'description': 'Unspecified elements'},
    23: {'name': 'Water', 'color': (45, 60, 150), 'description': 'Horizontal water'},
    24: {'name': 'RoadLines', 'color': (157, 234, 50), 'description': 'Road markings'},
    25: {'name': 'Ground', 'color': (81, 0, 81), 'description': 'Ground-level structures'},
    26: {'name': 'Bridge', 'color': (150, 100, 100), 'description': 'Bridge structures'},
    27: {'name': 'RailTrack', 'color': (230, 150, 140), 'description': 'Train/subway tracks'},
    28: {'name': 'GuardRail', 'color': (180, 165, 180), 'description': 'Crash barriers'},
    29: {'name': 'Rock', 'color': (180, 130, 70), 'description': 'Rocks'},
}

TAG_BY_NAME = {info['name']: tag for tag, info in CARLA_LABELS.items()}
PALETTE_RGB = np.array([CARLA_LABELS[tag]['color'] for tag in range(len(CARLA_LABELS))], dtype=np.uint8)
PALETTE_RGB.setflags(write=False)
UNKNOWN_RGB = (128, 128, 128)
