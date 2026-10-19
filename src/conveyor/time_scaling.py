"""Time-scaling functions s(u), u in [0, 1], for moving between two configurations."""


def linear(u):
    return u


def quintic(u):
    return u**3 * (10 - 15*u + 6*u**2)
