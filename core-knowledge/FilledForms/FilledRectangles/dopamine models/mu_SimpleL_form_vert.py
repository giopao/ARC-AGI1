# Auto-generated membership function
def mu_SimpleL_form_vert(x: float):
    """Membership function defined on [0.0, 4.0]."""
    points = {
        1.0: 0.0,
        2.0: 0.5,
        3.0: 1.0,
        4.0: 1.0,
        25.0: 0.0,
        50.0: 0.5,
        75.0: 1.0,
    }
    for px, py in points.items():
        if abs(float(x) - px) <= 1e-6:
            return py
    raise ValueError(f"Value x={x} is not defined in this point-based function.")
