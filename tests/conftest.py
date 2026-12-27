"""A small simulated recording with a moving probe, known neurons, and a sorting with typical errors."""

import numpy as np
import pytest
import spikeinterface.core as sc
from probeinterface import Probe

FS, SECONDS, CHANNELS, UNITS = 30000, 60, 32, 10


def simulate(seed=0, drift=10.0):
    """Returns int16 traces, channel positions, and the true spike times and units."""
    rng = np.random.default_rng(seed)
    i = np.arange(CHANNELS)
    geom = np.stack([np.array([43.0, 11.0, 59.0, 27.0])[i % 4], (i // 2) * 20.0], 1)
    n = FS * SECONDS
    x = rng.standard_normal((n, CHANNELS)).astype("f4") * 8
    t = np.arange(-20, 41) / 30.0  # ms
    times, labels = [], []
    for u in range(UNITS):
        gaps = 0.003 + rng.exponential(1 / rng.uniform(6, 14), SECONDS * 20)
        st = (np.cumsum(gaps) * FS).astype(int)
        st = st[(st > 100) & (st < n - 100)]
        x0, z0 = rng.uniform(5, 60), 20 + u * (geom[:, 1].max() - 40) / (UNITS - 1)
        width, late = rng.uniform(0.1, 0.25), rng.uniform(0.2, 0.6)
        wave = -np.exp(-((t / width) ** 2)) + late * np.exp(-(((t - 0.45) / 0.3) ** 2))
        amp, reach = rng.uniform(110, 200), rng.uniform(18, 30)
        z = z0 + drift * np.sin(2 * np.pi * st / n)  # the whole probe moves slowly
        d2 = (geom[None, :, 0] - x0) ** 2 + (geom[None, :, 1] - z[:, None]) ** 2
        gain = amp * np.exp(-np.sqrt(d2 + 100) / reach) * np.exp(10 / reach)
        for k, s in enumerate(st):
            x[s - 20 : s + 41] += wave[:, None] * gain[k]
        times.append(st)
        labels.append(np.full(len(st), u))
    st, cl = np.concatenate(times), np.concatenate(labels)
    o = np.argsort(st, kind="stable")
    return np.round(x).astype("int16"), geom, st[o], cl[o]


def with_probe(recording, geom):
    p = Probe(ndim=2, si_units="um")
    p.set_contacts(positions=geom, shapes="circle", shape_params={"radius": 5})
    p.set_device_channel_indices(np.arange(len(geom)))
    return recording.set_probe(p) or recording  # newer versions of SpikeInterface return None


@pytest.fixture(scope="session")
def data():
    """Traces, positions, true sorting, and a sorting with errors: neuron 0 divided at random, neurons 1 and 2 mixed, and a tenth of all spikes missing."""
    x, geom, st, cl = simulate()
    rng = np.random.default_rng(0)
    bad = cl.copy()
    bad[(cl == 0) & (rng.random(len(cl)) < 0.5)] = UNITS
    bad[bad == 2] = 1
    k = rng.random(len(st)) > 0.1
    names = np.array([f"unit {u}" for u in range(UNITS + 1)])
    true = sc.NumpySorting.from_samples_and_labels([st], [cl], FS)
    spoiled = sc.NumpySorting.from_samples_and_labels([st[k]], [names[bad[k]]], FS)
    return x, geom, true, spoiled
