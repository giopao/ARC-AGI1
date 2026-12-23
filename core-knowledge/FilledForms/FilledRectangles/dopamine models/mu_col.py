# Auto-generated membership function
def mu_col(x: float):
    """Membership function defined on [0.0, 100.0]."""
    x = float(x)
    if x < 0.0 or x > 100.0:
        raise ValueError(f"Input x={x} is outside the domain [0.0, 100.0].")

    # Exact defined points (respecting active values at discontinuities)
    if abs(x - 0.0) <= 1e-9:
        return 0.0
    if abs(x - 25.0) <= 1e-9:
        return 0.0
    if abs(x - 50.0) <= 1e-9:
        return 0.25
    if abs(x - 75.0) <= 1e-9:
        return 0.75
    if abs(x - 100.0) <= 1e-9:
        return 1.0

    # Interval evaluations
    if 0.0 < x < 25.0:
        return 0.0 + (0.0 - 0.0) * (x - 0.0) / (25.0 - 0.0)
    if 25.0 < x < 50.0:
        return 0.0 + (0.25 - 0.0) * (x - 25.0) / (50.0 - 25.0)
    if 50.0 < x < 75.0:
        return 0.25 + (0.75 - 0.25) * (x - 50.0) / (75.0 - 50.0)
    if 75.0 < x < 100.0:
        return 0.75 + (1.0 - 0.75) * (x - 75.0) / (100.0 - 75.0)

    raise ValueError(f"Function is not defined at x={x}.")
