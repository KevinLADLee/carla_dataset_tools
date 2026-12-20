"""Slot selection and timing policy. Completion and durable state belong to the scheduler."""


class DispatchQueue:
    def __init__(self, runtime, jobs, clock):
        self.slots = runtime.instances or [None]
        self.pending = [(spec, job) for spec, job in jobs if job['status'] in ('pending', 'retrying', 'running')]
        self.limits = runtime.limits
        self.retry_after = {job['job_id']: clock + self.limits['retry_delay']
                            for _, job in self.pending if job['status'] == 'retrying'}
        self.unavailable = {}
        self.cooldown = {}
        self.next_start = 0

    def retry(self, spec, job, slot, clock):
        self.pending.insert(0, (spec, job))
        self.retry_after[job['job_id']] = clock + self.limits['retry_delay']
        if len(self.slots) > 1:
            self.cooldown[slot] = clock + 5

    def ready(self, active, clock):
        """Prefer a different world on retry, including after a scheduler restart."""
        previous = None
        if self.pending and self.pending[0][1]['status'] == 'retrying' and len(self.slots) > 1:
            previous = self.pending[0][1]['attempts'][-1]['capture_endpoint']['port']
        order = sorted(range(len(self.slots)), key=lambda i: previous is not None and self.slots[i]['port'] == previous)
        for slot in order:
            if not self.pending or clock < self.next_start:
                return
            if slot in active or clock < max(self.cooldown.get(slot, 0), self.unavailable.get(slot, 0)):
                continue
            # A parallel world can run another task during the retry delay.
            # Serial capture preserves submission order.
            index = next((i for i, (_, job) in enumerate(self.pending)
                          if clock >= self.retry_after.get(job['job_id'], 0)), None)
            if index is None or (index and len(self.slots) == 1):
                return
            yield slot, self.slots[slot], index

    def offline(self, clock):
        return all(self.unavailable.get(i, 0) > clock for i in range(len(self.slots)))

    def required_gib(self, spec, running_seconds):
        seconds = spec['simulation_seconds'] + running_seconds
        return self.limits['min_free_gib'] + self.limits['gib_per_sim_hour'] * seconds / 3600
