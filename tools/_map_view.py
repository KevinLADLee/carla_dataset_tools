"""Map drawing and connection options for the route editor and standalone viewers."""


def server_arguments(parser):
    arg = parser.add_argument
    arg(
        "--host",
        metavar="H",
        default="localhost",
        help="IP of the host CARLA Simulator (default: localhost)",
    )
    arg(
        "-p",
        "--port",
        metavar="P",
        default=2000,
        type=int,
        help="TCP port of CARLA Simulator (default: 2000)",
    )


def current_world(client, map_name, *, announce=False):
    world = client.get_world()
    if map_name and world.get_map().name.split("/")[-1] != map_name:
        if announce:
            print(f"Loading map: {map_name}")
        return client.load_world(map_name)
    return world


def lateral_shift(transform, shift):
    transform.rotation.yaw += 90
    return transform.location + shift * transform.get_forward_vector()


def road_edges(carla_map, shift):
    """Walk each road in 10 cm steps and draw lower roads before bridges."""
    starts = (first for first, _ in carla_map.get_topology())
    for start in sorted(starts, key=lambda wp: wp.transform.location.z):
        lane = [start]
        while following := lane[-1].next(0.1):
            if following[0].road_id != start.road_id:
                break
            lane.append(following[0])
        if len(lane) > 2:
            for side in (-0.5, 0.5):
                yield [shift(wp.transform, wp.lane_width * side) for wp in lane]


def spawn_labels(ax, carla_map, **style):
    font = dict(fontsize=6, color="darkorange", va="center", ha="center", weight="bold")
    for index, point in enumerate(carla_map.get_spawn_points()):
        x, y = point.location.x, -point.location.y
        ax.text(x, y, str(index), **font, **style)


def map_context(args, *, editing=False):
    """The editor announces explicit map changes and keeps the client default timeout."""
    import carla
    import matplotlib.pyplot as plt

    client = carla.Client(args.host, args.port, worker_threads=1)
    if not editing:
        client.set_timeout(30.0)
    world = current_world(client, args.map, announce=editing)
    return plt, client, world, world.get_map()


def coordinates(points):
    """CARLA Y increases down the map."""
    points = list(points)
    return [p.x for p in points], [-p.y for p in points]


def plot_error(parser, exc, operation):
    if exc.name != "matplotlib":
        raise exc
    parser.error(
        f"{operation} requires matplotlib. Install it with pip install matplotlib."
    )
