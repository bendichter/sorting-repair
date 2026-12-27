# Sorting repair

Repairs the units of a finished spike sorter. It divides units that contain several neurons, joins the parts of divided neurons, and then finds the spikes of the corrected units again in the recording. It follows the motion of the probe, which causes many of these errors.

It works on [SpikeInterface](https://github.com/SpikeInterface/spikeinterface) objects, so it can follow any sorter that SpikeInterface can run or read. It has been tested on Kilosort4 and Lupin. On simulated recordings in which the probe moves, Kilosort4 goes from 172 to 323 of 384 known neurons, and the number of bad units falls from 689 to 63. See [Results](#results).

> [!WARNING]
> This is a development version. An AI model (Claude) wrote the code and ran the tests. No person has reviewed the code yet. Keep the original sorting, and compare.

## Algorithm

<img src="docs/steps.svg" width="100%" alt="The result of the sorter and the recording go in. The motion is measured and templates are made. Five rounds repeat matching, splitting, merging and following the motion. After a final cleaning and a safety check, a new sorting is returned.">

The animation shows a real repair of a Kilosort4 result. Every dot is one spike, and its color shows which unit holds the spike.

<img src="docs/replay.svg" width="100%" alt="Animation of the spikes of six neurons, colored by the unit that holds them. Kilosort4 finds 33 of 64 neurons. After matching there are 37, after splitting 38, after merging 61, and at the end 60.">

[ALGORITHM.md](ALGORITHM.md) explains each step and this example.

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
- An NVIDIA GPU is used when there is one. This was tested on one machine (A10G, 4 CPU cores) with two short recordings. The results agree with those of an Apple GPU: 45 against 46 of 64 neurons found, and 145 against 145 of 150. In that test, the search for spikes ran on the CPU and needed 98 and 157 seconds, against 19 and 30 seconds on a Mac Studio (M5 Max). The search now runs on NVIDIA GPUs too. Its tests pass there, and its speed is being measured.

## Results

<img src="docs/results.png" alt="Six panels, one for each group of recordings and sorter. In each, the curve of the scores after the repair stays high for more neurons than the original result and the best automatic merging. Bars below the curves show fewer bad units after the repair. The tables below give the numbers.">

Each curve shows the scores of all known neurons, sorted from best to worst. The score is 1 minus the share of missed spikes and the share of wrong spikes. A neuron counts as found when its score is at least 0.8. The gray curve is wider, so that it can be seen where the orange one lies on it. There, merging changed nothing or almost nothing.

The bars count the bad units, on their own scale in each panel. The strong part of a bar counts units that match no neuron. The pale part counts pieces of a neuron and mixtures of several.

Number of known neurons found (score of at least 0.8). "Best merging" is the best of ten versions of `auto_merge_units` in SpikeInterface 0.106.2: five presets, with and without motion correction before. The best version was chosen with the known neurons, separately for each row, which favors it. In the next column, the spikes were then found again with the matching of this package.

| Recordings | Sorter | Neurons | Sorter alone | Best merging | Merging, then matching | Repair |
|---|---|---|---|---|---|---|
| MEArec simulations, moving probe | Kilosort4 | 384 | 172 | 260 | 279 | **323** |
| MEArec simulations, moving probe | Lupin | 384 | 273 | 304 | 307 | **337** |
| MEArec simulations, still probe | Kilosort4 | 192 | 156 | 159 | 169 | **173** |
| MEArec simulations, still probe | Lupin | 192 | 169 | 169 | 166 | **182** |
| Simulations of the Kilosort4 paper | Kilosort4 | 1,800 | 1,434 | 1,456 | 1,570 | **1,734** |
| Real recordings with added neurons | Kilosort4 | 154 | 111 | 111 | 105 | **134** |

The repair finds clearly more neurons than the best merging in every row (sign test, p < 0.005), and more than merging and matching in every row except Kilosort4 on the still probe (p = 0.3).

Bad units are units with a score below 0.8 for every known neuron. They can be counted where all neurons are known. In parentheses: units that match no neuron at all (agreement below 0.2).

| Recordings | Sorter | Sorter alone | Best merging | Repair |
|---|---|---|---|---|
| MEArec simulations, moving probe | Kilosort4 | 689 (316) | 310 (169) | **63** (17) |
| MEArec simulations, moving probe | Lupin | 273 (108) | 195 (91) | **60** (10) |
| MEArec simulations, still probe | Kilosort4 | 77 (44) | 69 (42) | **15** (7) |
| MEArec simulations, still probe | Lupin | 46 (27) | 46 (27) | **18** (11) |
| Simulations of the Kilosort4 paper | Kilosort4 | 409 (106) | 365 (106) | **51** (16) |

The simulations of the Kilosort4 paper also contain small background cells. Units that match one of them are not counted as bad. There are 376 of these before the repair and 636 after it.

`bench/known_neurons.py` made these results with this package. It needs the recordings and the scoring code of the benchmark, which are not in this repository.

## Installation

The package is not on PyPI. It needs Python 3.11 or newer.

```
pip install git+https://github.com/bendichter/sorting-repair
```

To run the tests, clone the repository and use `pip install -e ".[test]"` and `pytest`.

## Origin

The steps were first developed as parts of [tidesort](https://github.com/bendichter/tidesort), a complete spike sorter that was also written by an AI model. tidesort was tested on many of the recordings above, so results on new recordings may be lower. Ben Dichter, who asked for this work, is a coauthor of Lupin, one of the two sorters in the tables. The license is MIT.
