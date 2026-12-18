"""Default Simcluster scheduler scoring shared by the service and live replay."""

MAX_NODE_SCORE = 100


def default_scores(cpu_fraction: float, memory_fraction: float) -> dict[str, float]:
    least = ((1 - cpu_fraction) + (1 - memory_fraction)) / 2 * MAX_NODE_SCORE
    balanced = (1 - abs(cpu_fraction - memory_fraction)) * MAX_NODE_SCORE
    return {"NodeResourcesFit": round(least, 2), "NodeResourcesBalancedAllocation": round(balanced, 2)}
