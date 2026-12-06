"""Town10HD targets shared by the controlled comparison and the multi-route batch."""


def add_targets(config):
    config['actors'].append(dict(
        name='parked_target', type='vehicle.tesla.model3', parked=True, sensors=[],
        spawn_point=dict(x=-24., y=-73.2, z=.86, yaw=0),
    ))
    # Establish identities on the near sidewalk before the van occludes the opposing crossings.
    for name, x, y, speed in [('return_01', -31., -59., 1.45), ('return_02', -29.4, -59.8, 1.8)]:
        config['pedestrians']['crossings'].append(dict(
            name=name, blueprint='walker.pedestrian.0050', start=dict(x=x, y=y, z=1.05),
            goal=dict(x=x, y=-76.8, z=1.05), speed_mps=speed,
        ))


def probe_groups(config):
    ego = next(actor for actor in config['actors'] if actor['name'] == 'ego_vehicle')
    names = [actor['name'] for actor in config['actors'] if actor is not ego]
    names += [person['name'] for person in config['pedestrians']['crossings']]
    return [[f"{ego['name']}/{sensor['name']}", *names] for sensor in ego['sensors']
            if sensor['type'] == 'sensor.camera.instance_segmentation']
