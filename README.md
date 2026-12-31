<h1 align="center">
  <img src="docs/logo.svg" alt="sorting-repair" width="420">
</h1>

<p align="center">
  <a href="https://github.com/bendichter/sorting-repair/actions/workflows/tests.yml"><img src="https://github.com/bendichter/sorting-repair/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://codecov.io/gh/bendichter/sorting-repair"><img src="https://codecov.io/gh/bendichter/sorting-repair/graph/badge.svg" alt="Coverage"></a>
  <a href="https://github.com/bendichter/sorting-repair/blob/main/pyproject.toml"><img src="https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fbendichter%2Fsorting-repair%2Fmain%2Fpyproject.toml" alt="Python versions"></a>
  <a href="https://github.com/bendichter/sorting-repair/blob/main/LICENSE"><img src="https://img.shields.io/github/license/bendichter/sorting-repair" alt="License"></a>
</p>

Repairs the units of a finished spike sorter. It divides units that contain several neurons, joins the parts of divided neurons, and then finds the spikes of the corrected units again in the recording. It follows the motion of the probe, which causes many of these errors.

It works on [SpikeInterface](https://github.com/SpikeInterface/spikeinterface) objects, so it can follow any sorter that SpikeInterface can run or read. It has been tested on Kilosort4, Lupin and DARTsort. On simulated recordings in which the probe moves, Kilosort4 goes from 172 to 323 of 384 known neurons, and the number of bad units falls from 689 to 64. See [Results](#results).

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

With `keep_spikes=True`, units are only divided and joined. The result has exactly the spikes of the input, at the same times. Units that are too small to repair stay as they are. A joined unit can contain a spike twice if both of its parts had it.

## Input

- **Preprocessing.** Use the recording before motion correction and whitening. The repair does both itself, and warns if the recording already has them. Filters and a common reference do no harm.
- **Segments.** Several segments are treated as one recording, one after the other. Spike times in the result belong to the segments again. Spikes of different segments are never compared as duplicates. The filters, the waveforms and the statistics of spike intervals do run across the borders, which can affect the few spikes within some milliseconds of a border.
- **Channels.** The recording needs a probe with 16 channels or more. The repair is weak on tetrodes.
- **Sampling rate.** Near 30 kHz.
- **Motion.** The repair measures the motion of the probe itself. If another method has measured it, you can give the result with `motion=`. It is used only if spikes line up better with it.
- **Faulty channels.** Channels that flip between two voltages more than 200 times per second are left out, because these flips look like spikes. `details["noisy_channels"]` lists them. Remove channels with other faults before the repair.

## Limits

- Neurons that the sorter missed completely are not searched for.
- A few neurons that were good before can be worse afterwards. In each group of test recordings, these were up to 4 neurons.
- Movements of the probe are followed up to 100 µm from its usual position. The package warns when the probe moves farther.
- Short recordings give few spikes for each neuron, and the repair needs them to make templates. In a section of 2 minutes with about 170 spikes for each known neuron, it found 77 of 100 known neurons, and Kilosort4 had found 87 (its units came from the whole recording of 45 minutes). On the whole recording, the repair raised this number from 87 to 92.
- Speed depends on the number of units and channels, and on the processor cores as well as the GPU. Three test recordings on two machines:

  | Recording | New units | Mac Studio (M5 Max) | NVIDIA A10G with 4 virtual CPU cores |
  |---|---|---|---|
  | 5 minutes, 64 channels | 50 | 16 s | 50 s |
  | 3 minutes, 96 channels | 207 | 23 s | 77 s |
  | 2 minutes, 384 channels | 600 | 72 s | 255 s |

  Both machines find the same number of known neurons in each recording: 46 of 64, 145 of 150, and 77 of 100. Splitting and merging run on the CPU, so an NVIDIA machine with more cores should be faster. This was not tested.

## Results

<img src="docs/results-52c8da5-corrected.png" alt="Six panels, one for each group of recordings and sorter. In each, the curve of the scores after the repair stays high for more neurons than the original result and the best automatic merging. Bars below the curves show fewer bad units after the repair. The tables below give the numbers.">

Each curve shows the scores of all known neurons, sorted from best to worst. The score is 1 minus the share of missed spikes and the share of wrong spikes. A neuron counts as found when its score is at least 0.8. The gray curve is wider, so that it can be seen where the orange one lies on it. There, merging changed nothing or almost nothing.

The bars count the bad units, on their own scale in each panel. The strong part of a bar counts units that match no neuron. The pale part counts pieces of a neuron and mixtures of several.

Number of known neurons found (score of at least 0.8). "Best merging" is the best of ten versions of `auto_merge_units` in SpikeInterface 0.106.2: five presets, with and without motion correction before. The best version was chosen with the known neurons, separately for each row, which favors it. In the next column, the spikes were then found again with the matching of this package.

| Recordings | Sorter | Neurons | Sorter alone | Best merging | Merging, then matching | Repair |
|---|---|---|---|---|---|---|
| MEArec simulations, moving probe | Kilosort4 | 384 | 172 | 260 | 279 | **323** |
| MEArec simulations, moving probe | Lupin | 384 | 273 | 304 | 307 | **339** |
| MEArec simulations, moving probe | DARTsort | 384 | 197 | 302 | 289 | **344** |
| MEArec simulations, still probe | Kilosort4 | 192 | 156 | 159 | 169 | **173** |
| MEArec simulations, still probe | Lupin | 192 | 169 | 169 | 166 | **182** |
| MEArec simulations, still probe | DARTsort | 192 | 180 | **181** | 157 | **181** |
| Simulations from tidesort's simulator | Kilosort4 | 1,800 | 1,434 | 1,456 | 1,570 | **1,734** |
| Real recordings with added neurons | Kilosort4 | 154 | 111 | 111 | 105 | **134** |

The 1,800 simulated neurons come from twelve recordings made with [the simulator of tidesort](https://github.com/bendichter/tidesort/blob/main/bench/simulate.py). It follows the recipe of the Kilosort4 paper, and it was also used to tune tidesort, where the steps of this package come from. This row is therefore not independent evidence.

**Correction (2026-12-30).** Until this date, this page called these recordings the simulations of the Kilosort4 paper. They are not the published recordings. The numbers were correct.

The repair finds clearly more neurons than the best merging in every row (sign test, p < 0.005), except for DARTsort on the still probe, where both find 181. It finds clearly more than merging and matching in every row except Kilosort4 on the still probe (p = 0.3).

The true times of the MEArec simulations jump by up to about 0.4 ms when the probe moves, which can lower the scores of all methods there (see [Spike times](ALGORITHM.md#spike-times)). With 0.4 ms allowed instead of 0.2 ms, the numbers for the moving probe are:

| Sorter | Sorter alone | Best merging | Merging and matching | Repair |
|---|---|---|---|---|
| Kilosort4 | 173 | 264 | 287 | **336** |
| Lupin | 284 | 315 | 319 | **353** |
| DARTsort | 203 | 311 | 291 | **353** |

DARTsort 0.5.35 ran on a Mac with small changes that its authors have not checked, and they describe this version as not ready for production. Its results here say little about how well it can work.

Bad units are units with a score below 0.8 for every known neuron. They can be counted where all neurons are known. In parentheses: units that match no neuron at all (agreement below 0.2).

| Recordings | Sorter | Sorter alone | Best merging | Repair |
|---|---|---|---|---|
| MEArec simulations, moving probe | Kilosort4 | 689 (316) | 310 (169) | **64** (18) |
| MEArec simulations, moving probe | Lupin | 273 (108) | 195 (91) | **56** (10) |
| MEArec simulations, moving probe | DARTsort | 647 (312) | 312 (193) | **50** (13) |
| MEArec simulations, still probe | Kilosort4 | 77 (44) | 69 (42) | **17** (9) |
| MEArec simulations, still probe | Lupin | 46 (27) | 46 (27) | **18** (11) |
| MEArec simulations, still probe | DARTsort | 145 (136) | 137 (130) | **28** (21) |
| Simulations from tidesort's simulator | Kilosort4 | 409 (106) | 365 (106) | **51** (16) |

The simulations from tidesort's simulator also contain small background cells. Units that match one of them are not counted as bad. There are 376 of these before the repair and 635 after it.

### Large movements

Until 2026-12-30, the repair could not see jumps of the probe over about 50 µm. After such a jump it could be worse than the original sorting, without a warning. This is corrected. The table shows new simulations with 175 neurons each and movements of up to about 130 µm.

| Movement | Recordings | Neurons | Kilosort4 | Repair |
|---|---|---|---|---|
| One or more sudden jumps | 10 | 1,750 | 791 | **1,222** |
| Slow drift over a long distance | 4 | 700 | 430 | **529** |
| Slow waves | 4 | 700 | 10 | **360** |

Six of the recordings with jumps were made after the correction was finished. In these, the repair finds 676 of 1,050 neurons and Kilosort4 finds 365. In all 18 recordings, up to 4 neurons per recording were found by Kilosort4 only.

### Faulty contacts

In a recording from a monkey ([DANDI:000620](https://dandiarchive.org/dandiset/000620)), a third of the contacts flip between two voltages at random, up to 1,700 times per second. Until 2026-12-30, the repair took these flips for spikes and added millions of false ones. It now leaves out the worst channels, and spikes that ignore the refractory period of their unit (see [Faulty contacts](ALGORITHM.md#faulty-contacts)). The table shows 5 minutes of this recording on 384 channels, and two copies with 40 added neurons each.

| | Kilosort4 | Repair before | Repair now |
|---|---|---|---|
| Spikes | 582,341 | 3,298,627 | 967,565 |
| Units with more than 5% of intervals under 1.5 ms | 1 | 51 | **0** |
| Added neurons found, first copy | 34 | 34 | **36** |
| Added neurons found, second copy | 29 | 31 | **32** |

The two copies were also used to choose between versions of the rules, so results on other recordings may be lower.

### Bursts

The versions of 2026-12-30 could delete neurons that fire in bursts. The new step against faulty contacts took intervals of 1 to 2 ms for noise. In a recording of 88 minutes from a mouse (ZFM-01936 of [DANDI:000409](https://dandiarchive.org/dandiset/000409)), a neuron with 19,561 spikes was lost in this way, and another one lost about half of its spikes. This is corrected since 2026-12-31. **If you used a version of 2026-12-30, please run the repair again.**

### Version

The figure and the first tables show version `52c8da5`, on a Mac Studio. The current version was run again on the 35 recordings of Kilosort4 and Lupin. It finds 322 and 338 neurons in the MEArec simulations with a moving probe, 174 and 181 with a still probe, 1,734 in the simulations from tidesort's simulator, and 133 in the real recordings with added neurons. The bad units were not counted again, and DARTsort was not run again. `bench/known_neurons.py` makes the results for Kilosort4 and Lupin. It needs the recordings and the scoring code of the benchmark, which are not in this repository.

## Installation

The package is not on PyPI. It needs Python 3.11 or newer.

```
pip install git+https://github.com/bendichter/sorting-repair
```

To run the tests, clone the repository and use `pip install -e ".[test]"` and `pytest`.

## Origin

The steps were first developed as parts of [tidesort](https://github.com/bendichter/tidesort), a complete spike sorter that was also written by an AI model. tidesort was tested on many of the recordings above, so results on new recordings may be lower. Ben Dichter, who asked for this work, is a coauthor of Lupin, one of the three sorters in the tables. The license is MIT.
