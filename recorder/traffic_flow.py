"""Compose optional traffic features within one recording, without a second clock."""
from config.traffic import pedestrian_population
from recorder.pedestrians import Crossings
from recorder.traffic_lights import TrafficLights


class TrafficFlow:
    def __init__(self, world, config, directory, cleanup, actor_cleanup):
        self.directory = directory
        self.cleanup = cleanup
        self.lights = TrafficLights(world, config['traffic_lights']) if 'traffic_lights' in config else None
        self.crossings = None
        population = pedestrian_population(config)
        if population.requested:
            self.crossings = Crossings(world, config['pedestrians'], directory, cleanup,
                                       actor_cleanup=actor_cleanup, population=population)

    def spawn_walkers(self, publish, *, origin=None):
        """Start the official controllers after vehicles have settled."""
        if self.crossings is not None:
            try:
                self.crossings.spawn(origin=origin)
            finally:
                publish(pedestrians=self.crossings.metadata)

    def begin_sampling(self, publish):
        if self.lights is not None:
            metadata = self.lights.begin(self.directory, self.cleanup)
            if metadata:
                publish(traffic_lights=metadata)

    def observe(self, snapshot, *, save):
        # Handle arrivals even between sampled frames.
        if self.crossings is not None:
            self.crossings.observe(snapshot, save=save)
        if save and self.lights is not None:
            self.lights.observe(snapshot)
