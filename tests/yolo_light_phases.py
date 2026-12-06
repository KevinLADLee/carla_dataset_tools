"""Town02_Opt signal fixture, in OpenDRIVE order 477, 465."""

LIGHT_IDS = ('477', '465')
FOUR_STATE_WEATHER = ('ClearNoon', 'ClearNight')
FOUR_STATE_HOLD = 12
FOUR_STATE_PHASES = (
    ('Red', 'Green'), ('Yellow', 'Green'), ('Yellow', 'Off'),
    ('Off', 'Off'), ('Off', 'Yellow'), ('Green', 'Yellow'),
    ('Green', 'Red'), ('Red', 'Red'), ('Red', 'Green'),
)
