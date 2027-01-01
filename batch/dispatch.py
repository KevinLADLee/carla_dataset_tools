"""Slot selection and timing policy. Completion and durable state belong to the scheduler."""


class DispatchQueue:
    def __init__(self, runtime, jobs, clock):
        self.slots = runtime.instances or [None]
        self.pending = [
            (spec, job)
            for spec, job in jobs
            if job["status"] in ("pending", "retrying", "running")
        ]
        self.limits = runtime.limits
        self.retry_after = {
            job["job_id"]: clock + self.limits["retry_delay"]
            for _, job in self.pending
            if job["status"] == "retrying"
        }
        self.unavailable, self.cooldown = {}, {}
        self.next_start = 0

    def retry(self, spec, job, slot, clock):
        self.pending.insert(0, (spec, job))
        self.retry_after[job["job_id"]] = clock + self.limits["retry_delay"]
        if len(self.slots) > 1:
            self.cooldown[slot] = clock + 5

    def ready(self, active, clock):
        """Prefer a different world on retry, including after a scheduler restart."""
        if not self.pending or clock < self.next_start:
            return
        first = self.pending[0][1]
        order = list(range(len(self.slots)))
        if first["status"] == "retrying" and len(order) > 1:
            previous = first["attempts"][-1]["capture_endpoint"]["port"]
            order.sort(key=lambda i: self.slots[i]["port"] == previous)
        for slot in order:
            # The scheduler can start a job between two yields.
            if not self.pending or clock < self.next_start:
                return
            if slot in active or clock < max(
                self.cooldown.get(slot, 0), self.unavailable.get(slot, 0)
            ):
                continue
            # A parallel world can run another task during the retry delay.
            # Serial capture preserves submission order.
            for index, (_, job) in enumerate(self.pending):
                if clock >= self.retry_after.get(job["job_id"], 0):
                    yield slot, self.slots[slot], index
                    break
                if len(self.slots) == 1:
                    return
            else:
                return

    def offline(self, clock):
        return all(self.unavailable.get(i, 0) > clock for i in range(len(self.slots)))

    def required_gib(self, spec, running_seconds):
        seconds = spec["simulation_seconds"] + running_seconds
        return (
            self.limits["min_free_gib"]
            + self.limits["gib_per_sim_hour"] * seconds / 3600
        )
