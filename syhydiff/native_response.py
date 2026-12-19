"""Start queue discharge before the emergency vehicle reaches its service window."""

from dataclasses import replace

from .controller import JointController


class EarlyDischargeController(JointController):
    def decide(self, junction):
        def service_request(request):
            green = junction.greens[junction.current][request.movement] in "Gg"
            clearance = 0 if green else junction.yellow + junction.all_red
            # The total stopped approach is an upper bound on the vehicles ahead.
            # Cap the advance to one short queue, especially for remote anchors.
            advance = min(10.0, 1.8 * junction.queues[request.movement]) + clearance
            return replace(request, eta=max(0.0, request.eta - advance))

        service = replace(
            junction,
            vehicles=tuple(map(service_request, junction.vehicles)),
            priors=tuple(map(service_request, junction.priors)),
        )
        return super().decide(service)
