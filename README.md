# Sorting repair

Repairs the units of a finished spike sorter. It divides units that contain several neurons, joins the parts of divided neurons, and then finds the spikes of the corrected units again in the recording. It follows the motion of the probe, which causes many of these errors.

It works on [SpikeInterface](https://github.com/SpikeInterface/spikeinterface) objects, so it can follow any sorter that SpikeInterface can run or read. It has been tested on Kilosort4 and Lupin.

> [!WARNING]
> This is a development version. An AI model (Claude) wrote the code and ran the tests. No person has reviewed the code yet. Keep the original sorting, and compare.

## Use

```python
import spikeinterface.full as si
from sorting_repair import repair_sorting

recording = si.read_openephys("recording_folder")
sorting = si.read_kilosort("kilosort4_folder")

repaired = repair_sorting(sorting, recording, verbose=True)
```

The result is a new sorting with new unit ids. The input does not change. With `extra_outputs=True`, a table says what became of each original unit:

```python
repaired, details = repair_sorting(sorting, recording, extra_outputs=True)
pandas.DataFrame(details["original_units"])
```

| Result | Meaning |
|---|---|
| kept | Most of its spikes are in one new unit |
| merged | As kept, together with another original unit |
| split | Two or more new units come mostly from it |
| changed | Anything between these cases |
| left out | No new unit has a fifth of its spikes |
| unchanged | The repair lost it, but its spike times show that it is a neuron, so it was put back |

With `keep_spikes=True`, units are only divided and joined, and spikes are not searched for again.

## Input

- **Preprocessing.** Use the recording before motion correction and whitening. The repair does both itself, and warns if the recording already has them. Filters and a common reference do no harm.
- **Segments.** Several segments are treated as one recording, one after the other. Spike times in the result belong to the segments again.
- **Channels.** The recording needs a probe with 16 channels or more. The repair is weak on tetrodes.
- **Sampling rate.** Near 30 kHz.

## Limits

- Neurons that the sorter missed completely are not searched for.
- A few neurons that were good before can be worse afterwards. In each group of test recordings, these were up to 4 neurons.
- An NVIDIA GPU is used when there is one. This was tested on one machine (A10G, 4 CPU cores) with two short recordings. The results agree with those of an Apple GPU: 45 against 46 of 64 neurons found, and 145 against 145 of 150. In that test, the search for spikes ran on the CPU and needed 98 and 157 seconds, against 19 and 30 seconds on a Mac Studio (M5 Max). The search has since been written for NVIDIA GPUs too. On a Mac it finds exactly the same spikes as the version for Apple GPUs, but it has not been run on an NVIDIA GPU yet.

## Results

Number of known neurons found (score of at least 0.8). "Best merging" is the best of ten versions of `auto_merge_units` in SpikeInterface 0.106.2: five presets, with and without motion correction before. The best version was chosen with the known neurons, separately for each row, which favors it. In the next column, the spikes were then found again with the matching of this package.

| Recordings | Sorter | Neurons | Sorter alone | Best merging | Merging, then matching | Repair |
|---|---|---|---|---|---|---|
| MEArec simulations, moving probe | Kilosort4 | 384 | 172 | 260 | 279 | **326** |
| MEArec simulations, moving probe | Lupin | 384 | 273 | 304 | 307 | **335** |
| MEArec simulations, still probe | Kilosort4 | 192 | 156 | 159 | 169 | **172** |
| MEArec simulations, still probe | Lupin | 192 | 169 | 169 | 166 | **178** |
| Simulations of the Kilosort4 paper | Kilosort4 | 1,800 | 1,434 | 1,456 | 1,570 | **1,732** |
| Real recordings with added neurons | Kilosort4 | 154 | 111 | 111 | 105 | **134** |

On the still probe, the difference between the last two columns is small enough to be chance. In the other rows it is not (sign test, p < 0.0001).

These numbers were measured with an earlier and slower version of the same steps. This package finds as many neurons on five practice recordings (522 of 578, against 523).

## Installation

The package is not published. From this folder:

```
pip install -e ".[test]"
pytest
```

## Origin

The steps were first developed as parts of [tidesort](https://github.com/bendichter/tidesort), a complete spike sorter that was also written by an AI model. Its [description of the algorithm](https://github.com/bendichter/tidesort/blob/main/ALGORITHM.md) covers the steps in detail. The license is MIT.
