"""A spike can be found twice, once by each of two units of the same neuron. This must not look like two neurons that fire together."""

import numpy as np

from sorting_repair import cluster as Cl

FS = 30000.0


def train(rng, n=20000, rate=10.0, dead=0.003):
    """Spike times (samples) with a refractory period of `dead` s."""
    return np.cumsum((rng.exponential(1 / rate - dead, n) + dead) * FS).astype("i8")


def test_two_halves_of_a_neuron():
    rng = np.random.default_rng(0)
    t = train(rng)
    first = rng.random(len(t)) < 0.5
    a, b = t[first], t[~first]
    twice = rng.random(len(a)) < 0.025  # as seen in a real recording
    b = np.sort(np.r_[b, a[twice] + rng.integers(-5, 6, twice.sum())])
    ratio, expected = Cl.refractory(a, b, FS)
    assert expected > 20 and ratio < 0.05
    assert Cl.refractory(a, b, FS, dead=0)[0] > 0.2  # without leaving out the pairs that are too close


def test_two_neurons():
    rng = np.random.default_rng(1)
    a, b = train(rng), train(rng)
    ratio, expected = Cl.refractory(a, b, FS)
    assert expected > 20 and 0.8 < ratio < 1.2
