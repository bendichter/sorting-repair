"""Contacts that flip between two voltages at random must not add false spikes to units, and must not cost a neuron its spikes."""

import types

import numpy as np
import spikeinterface.core as sc
from conftest import simulate, with_probe

from sorting_repair import contacts, repair_sorting
from sorting_repair.preprocess import Recording
from sorting_repair.repairer import Repairer


def cleaned(units):
    """units: (times, scores) of each unit. Returns for each spike whether it was kept."""
    st = np.concatenate([t for t, _ in units])
    r = dict(
        st=st,
        cl=np.concatenate([np.full(len(t), k) for k, (t, _) in enumerate(units)]),
        gn=np.concatenate([q for _, q in units]) ** 2,
        i=np.arange(len(st)),
    )
    me = types.SimpleNamespace(thr=20.0, TT=np.zeros(len(units)), rec=types.SimpleNamespace(fs=30000.0))
    n = Repairer.purify(me, r)
    keep = np.isin(np.arange(len(st)), r["i"])
    assert n == (~keep).sum() and all(len(v) == keep.sum() for v in r.values())
    return np.split(keep, np.cumsum([len(t) for t, _ in units])[:-1])


def neuron(rng, rate, seconds=300, refractory=0.002):
    t = np.cumsum(refractory + rng.exponential(1 / rate, int(rate * seconds * 1.3)))
    return (t[t < seconds] * 30000).astype("int64")


def noise(rng, rate, seconds=300):
    return np.sort(rng.integers(0, seconds * 30000, int(rate * seconds)))


def test_noise_on_top_of_a_neuron_is_removed():
    rng = np.random.default_rng(0)
    a, b = neuron(rng, 8), noise(rng, 60)
    t, q = np.r_[a, b], np.r_[rng.normal(10, 1, len(a)), 4.5 + rng.exponential(0.5, len(b))]
    o = np.argsort(t)
    (k,) = cleaned([(t[o], q[o])])
    true = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)][o]
    assert k[true].mean() > 0.98
    assert k[~true].mean() < 0.05


def test_a_unit_of_noise_loses_nearly_all_spikes():
    rng = np.random.default_rng(1)
    t = noise(rng, 100)
    (k,) = cleaned([(t, 4.5 + rng.exponential(0.5, len(t)))])
    assert k.mean() < 0.06  # with this few spikes left, a refractory period cannot be seen


def test_a_neuron_close_to_the_threshold_is_left_alone():
    rng = np.random.default_rng(2)
    units = []
    for rate in (0.2, 2, 20, 80):
        t = neuron(rng, rate)
        units.append((t, np.maximum(4.5, rng.normal(5.5, 1, len(t)))))
    assert all(k.all() for k in cleaned(units))


def test_a_few_short_intervals_do_not_cost_a_neuron():
    """In a simulation, a neuron with 1,151 spikes had 3 short intervals where 6 were expected by chance, and lost all of its spikes."""
    rng = np.random.default_rng(4)
    t = neuron(rng, 4)
    t = np.sort(np.r_[t, t[[100, 500, 900]] + 35])
    (k,) = cleaned([(t, rng.normal(9, 1, len(t)))])
    assert k.all()


def flipping(x, channel, rate, rng, height=60):
    """Adds jumps of 1 to 3 samples to one channel."""
    for s in rng.integers(0, len(x) - 3, int(rate * len(x) / 30000)):
        x[s : s + rng.integers(1, 4), channel] += height


def test_channels_that_flip_are_left_out():
    x, geom, st, cl = simulate()
    rng = np.random.default_rng(3)
    for c, rate in ((5, 800), (18, 500), (27, 20)):
        flipping(x, c, rate, rng)
    rec = with_probe(sc.NumpyRecording([x], 30000.0), geom)
    sorting = sc.NumpySorting.from_samples_and_labels([st], [cl], 30000.0)
    new, info = repair_sorting(sorting, rec, extra_outputs=True)
    assert list(info["noisy_channels"]) == [rec.channel_ids[5], rec.channel_ids[18]]
    v = new.to_spike_vector()
    true, near = np.sort(st), np.sort(v["sample_index"])
    i = np.clip(np.searchsorted(true, near), 1, len(true) - 1)
    wrong = np.minimum(abs(near - true[i]), abs(near - true[i - 1])) > 30
    assert wrong.mean() < 0.05
    assert abs(len(near) / len(true) - 1) < 0.1


def test_an_ordinary_recording_keeps_all_channels():
    x, geom, _, _ = simulate(1)
    rec = Recording(x, geom, fs=30000.0)
    assert not len(contacts.flickering(rec))
    assert contacts.flips(rec).max() < 20


def test_bursts_are_not_noise():
    """The later spikes of a burst are smaller, and come 1 to 2 ms after the one before. This is much more often than chance predicts."""
    rng = np.random.default_rng(3)
    first = neuron(rng, 3, refractory=0.01)
    t, q = [first], [rng.normal(9, 0.7, len(first))]
    for size in (7.5, 6.2):
        k = rng.random(len(t[-1])) < 0.6
        t.append(t[-1][k] + rng.normal(42, 5, k.sum()).clip(28, 70).astype("int64"))
        q.append(rng.normal(size, 0.6, k.sum()))
    t, q = np.concatenate(t), np.concatenate(q)
    o = np.argsort(t)
    (k,) = cleaned([(t[o], q[o])])
    assert k.mean() > 0.95
    b = noise(rng, 60)  # and noise is still removed from such a neuron
    far = np.abs(t[o][np.clip(np.searchsorted(t[o], b), 1, len(t) - 1) - np.array([[1], [0]])] - b).min(0) >= 21
    b = b[far]
    x, y = np.r_[t, b], np.r_[q, 4.5 + rng.exponential(0.3, len(b))]
    o = np.argsort(x)
    (k,) = cleaned([(x[o], y[o])])
    true = (np.arange(len(x)) < len(t))[o]
    assert k[true].mean() > 0.9 and k[~true].mean() < 0.3
