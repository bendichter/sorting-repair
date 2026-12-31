# Algorithm

This document describes how `repair_sorting` corrects the units of a finished spike sorter. The [README](README.md) covers its use and its results.

- [Overview](#overview)
- [Demonstration](#demonstration)
- [Causes of the errors](#causes-of-the-errors)
- [Preparation](#preparation)
- [Templates that move](#templates-that-move)
- [Steps of a round](#steps-of-a-round): [match](#match), [split](#split), [merge](#merge), [follow the motion](#follow-the-motion)
- [Final cleaning](#final-cleaning)
- [Safety check](#safety-check)
- [Contribution of the steps](#contribution-of-the-steps)
- [Computation](#computation)
- [Limits of the method](#limits-of-the-method)

## Overview

<img src="docs/steps.svg" width="100%" alt="The result of the sorter and the recording go in. The motion is measured and templates are made. Five rounds repeat matching, splitting, merging and following the motion. After a final cleaning and a safety check, a new sorting is returned.">

The repair starts from the spike times and units of a sorter, and from the recording. It uses two ideas:

1. **The template of a unit depends on the position of the probe.** When the brain moves against the probe, the package moves the templates and leaves the data as they are.
2. **The steps are repeated.** Better templates find more spikes. More spikes show more clearly which units are mixed or divided. Correct units give better templates. One pass through the data cannot use this, so the repair makes five.

The repair does not search for neurons that the sorter missed completely. Every new unit comes from the units of the sorter.

## Demonstration

<img src="docs/replay.svg" width="100%" alt="Animation of the spikes of six neurons, colored by the unit that holds them. Kilosort4 finds 33 of 64 neurons. After matching there are 37, after splitting 38, after merging 61, and at the end 60.">

The animation shows a real run of the package on a result of Kilosort4. Every dot is one spike of a neuron whose true spike times are known. Its height shows where on the probe the spike was measured, relative to the usual place of the neuron. The color shows which unit holds the spike.

- **Neurons A and B** are divided. Kilosort4 starts another unit where the probe jumps. The merge joins the parts.
- **Neurons C and D** share a unit. The split separates them.
- **Neuron E** misses almost half of its spikes. The match finds them, because the templates follow the probe.
- **Neuron F** is a failure. Its spikes are close to the noise. The final cleaning leaves its unit out, and the safety check puts the original unit of Kilosort4 back.

The number of units falls from 136 to 65. The number of neurons found reaches 62 in the second round, and falls to 60 in the final steps. The two neurons concerned keep more than 99.9% of their spikes in one unit. They fail because the true times of the simulation move by about 0.3 ms when the probe moves, and the score allows 0.2 ms. See [Spike times](#spike-times).

The recording is a MEArec simulation with sudden steps of the probe, 64 neurons, 64 channels and 10 µV of noise. The six neurons were chosen because together they show each type of error and one failure. For each, 420 spikes are drawn. `bench/demo.py` made this picture and the one about [splitting and merging](#split).

## Causes of the errors

- **Divided neurons.** After a movement, the same neuron appears on other channels, with another shape and size. A sorter that groups spikes by shape can take the two shapes for two neurons.
- **Mixed neurons.** Two neurons can look alike, above all when they are small. Their spikes then end up in one unit.
- **Missed spikes.** Both errors make templates worse, and a worse template misses spikes.

## Preparation

**Filters.** The recording is high-pass filtered at 300 Hz, and the median over the channels is subtracted. It is then whitened in time, and in space over the 32 nearest channels of each channel. The noise has a standard deviation of 1 afterwards. All sizes below are in this unit.

**Artifacts.** Where the mean absolute signal of a channel over 5 ms exceeds 15, the channels within 100 µm are left out until the mean falls below 3. Spikes are too short to reach this level.

**Noise level.** The noise is measured again for each channel in short windows. Where it is clearly higher than usual, the threshold for spikes rises with it.

**First estimate of the motion.** Spikes are detected with general shapes. They are used only here, and do not become units. For every 2 seconds, or a little longer in recordings of more than an hour, the package makes a map of their depths and sizes. It compares the maps of all pairs of times in overlapping parts of the probe, and finds the motion that agrees best with all these comparisons. The motion can differ along the probe. Parts with few spikes follow their neighbors, and parts with many spikes are hardly influenced by them.

**Large movements.** These comparisons cover shifts of up to 50 µm. After a sudden jump that is larger, they give a wrong motion without a sign that it is wrong. The package therefore also measures the movement of long parts of the probe, about 1 mm each, with shifts of up to 200 µm. Long parts hold more spikes, so a wide search is reliable there. If a part moves by more than 40 µm, the package makes a second estimate, which starts from this movement and adds the finer comparisons. It uses the second estimate if spikes then line up clearly better over the recording. In recordings with less movement, nothing changes.

You can also give a motion that another method measured, with the argument `motion`. It is treated in the same way: what it leaves over is measured, and it is used only if spikes line up clearly better with it. This is usually not needed.

**First templates.** Waveforms are described by 8 basic shapes on each of the 32 channels around the unit. The first template of a unit comes from up to 300 of its spikes. It is then improved three times. Each time, the size and waveform of every spike are measured with the other spikes subtracted.

## Templates that move

<img src="docs/templates.svg" width="100%" alt="Four panels with the waveform of one neuron on five channels. After the brain moves, the spike lies on other channels. When the data are moved back by interpolation, the spike is smaller than the template. When the template is moved, it fits.">

*A model of a spike, with 20 µm between the channels.*

The usual motion correction moves the data back by interpolation between channels. This changes the shape and size of spikes, most of all when the channels are far apart. Here, the data stay as they are, and each unit has 81 templates: one for each displacement of the probe from −40 to +40 µm, in steps of 1 µm. If the probe moves farther, the range grows to as much as ±100 µm.

These templates come from a Gaussian process. The waveforms of the spikes are averaged at each displacement, and the process fills the gaps. It assumes that 97% of the variance is a pattern that moves along the probe without a change, and that 3% changes with the displacement. A template can therefore be used at positions where the unit fired few spikes. Its size is limited to 4 times the usual size of the unit, so that a wrong extrapolation cannot do harm.

## Steps of a round

### Match

<img src="docs/matching.svg" width="100%" alt="Three traces. The first is a recording with spikes of three neurons, two of which overlap. The second shows the templates of the three units at the times that were found. The third is the recording minus the templates, in which only noise is left.">

*Simulated traces.*

The match finds the spikes of all units again. The old spike times are not used.

1. Each unit takes its template for the current position of the probe. The position is updated for every 2 seconds, or more often when the probe moves more than 1.5 µm in that time.
2. The spike that explains most of the signal is taken first, and its template is subtracted. This repeats until no spike explains enough. The limit is a gain of 20, which is a size of about 4.5 times the noise.
3. Spikes can be larger or smaller than their template. The size is fitted with a penalty for unusual values (standard deviation of 10%).
4. One unit cannot have two spikes within 20 samples, which is 0.7 ms.

Overlapping spikes can be found in this way, because each spike is subtracted before the next one is taken. The waveform of each spike is then measured again with all other spikes subtracted. The next steps use these clean waveforms.

### Split

<img src="docs/split-merge.svg" width="100%" alt="Three panels. The spikes of a mixed unit form two peaks, so it is divided. The spikes of two units of one neuron form one peak, so they are joined. The spike times of two units of one neuron never fall within 1.5 ms of each other, and those of two different neurons do.">

*Units from the first round of the demonstration.*

The template is subtracted from every spike of the unit. If the unit holds one neuron, only noise is left. If it holds two, the rest has a structure.

1. The main directions of the rest are found. Directions that are not stronger than noise are ignored. If none is left, the unit stays whole.
2. The spikes are divided into 8 groups. Groups are joined again when their spikes form one peak along the direction that separates them best.
3. If two or more groups remain, the unit is divided, as in the left panel. A part needs at least 40 spikes.
4. Parts that share a refractory period stay together. They are one neuron with a varying waveform.

### Merge

Pairs of units within 220 µm are compared. Their templates are compared at the positions of the probe where both units have spikes, with time shifts of up to 5 samples. Similar pairs are then tested:

- **Waveforms.** The spikes of both units are placed along the difference between the two templates. One peak means one neuron, as in the middle panel. Two peaks mean two neurons.
- **Spike times.** A neuron does not fire twice within 1.5 ms. If the spikes of two units avoid each other in this way, they come from one neuron, as in the right panel. If they fall together as often as chance predicts, the units stay apart, unless their templates are almost equal. Intervals of up to 0.4 ms do not count here. The match can find one spike twice, once for each half of a divided neuron, and this would look like two neurons that fire together.
- **Activity.** A jump of the probe can divide a neuron into one unit before and one after. Two units with very similar shapes that are active at different times are joined when each is the best partner of the other.

The most similar pairs are joined first. The step repeats until no pair is left, up to 6 times. The thresholds are the same for all recordings and sorters.

### Follow the motion

The spikes now belong to better units, and can measure the motion better than the general shapes at the start. Each spike shows which displacement of its template fits best. The evidence of all spikes is combined for every 0.2 seconds, under the assumption that the change from the previous estimate is smooth in time and along the probe. The motion itself is not made smoother, because this would remove real differences along the probe. The step starts in the second round.

The next match uses the new motion and the new templates.

## Faulty contacts

Some contacts of a probe can flip between two voltages at random, up to a thousand times per second. This is called random telegraph noise. Each flip is 1 to 3 samples long, and the whitening makes it look like a large spike. A template that fits these flips would collect hundreds of thousands of them.

**Channels.** Before anything else, the package counts events in a sample of the recording that are at most 3 samples long and that no neighboring channel sees. Channels with more than 200 of these per second are left out, but never more than a quarter of all channels. Most neurons near such a contact are also seen by its neighbors. With `extra_outputs=True`, `noisy_channels` lists the channels that were left out.

**Spikes.** Contacts that flip less often stay in, and can still add noise to a unit. The refractory period tells such noise from a neuron. A neuron cannot fire twice within about 1.5 ms, but noise can. In the final cleaning, the spikes of a unit are tested from the threshold up. The spikes in one range of sizes are compared with all spikes of the unit that are at least as large. If intervals of 0.8 to 1.6 ms are more than half as common as they would be by chance, the range is mostly noise. It is left out, and the next range is tested. The range is widened until a statistical test is sure of the answer (p < 0.05). If it never is, as in many units with few spikes, the spikes stay.

Many neurons fire in bursts, with intervals of 1 to 2 ms, and these must not be taken for noise. Even in a burst, intervals under 0.9 ms are very rare. Noise has no such gap. A range of sizes is therefore left out only if intervals of 0.7 to 0.9 ms also show that it is noise. (The match allows no intervals under 0.7 ms.)

The spikes are tested, and not the whole unit, because the unit of a true neuron on a faulty contact can hold ten times more noise than spikes. The test waits for the end, because splitting can often tell the neuron from the noise by the waveforms. When the test ran in every round, some of these neurons were lost.

## Final cleaning

The last round is only a match over the whole recording. The result is then cleaned:

- **Small units** with fewer than 40 spikes, or with a template smaller than 4.5 times the noise, are left out. This is also done in every round.
- **Echoes** are left out. Most of their spikes follow those of a larger neighbor at a fixed delay, so they are parts of its waveform. They stay in the model until here, because they are needed to subtract the large spikes completely.
- **Spikes close to the threshold** are left out of a unit where noise is likely to outnumber true spikes. The upper half of the sizes shows how many small spikes to expect.
- **Spikes that ignore the refractory period** are left out (see [Faulty contacts](#faulty-contacts)).
- **Weak units** with a median size below 5.4 times the noise are left out.
- **Spike times** are shifted so that the largest deflection of the template defines the time of a spike. Each unit has one shift. See [Spike times](#spike-times).
- **Remaining parts** are joined when two units have nearly the same waveform at the same place, and never fire within 1.5 ms of each other although chance predicts it.
- **Bursts** are joined. In a burst, later spikes can be so much smaller and wider that they form a unit of their own. The two units are joined when many spikes of one follow the other after 2 to 15 ms, few come in the opposite order, and the two almost never fire within 1 ms.

## Safety check

The cleaning can leave out a true neuron. The spike times of the original units show when this happened. An original unit is put back without changes when all of these are true:

- It has 40 spikes or more.
- No new unit has a fifth of its spikes.
- Its spikes avoid each other: intervals of 0.5 to 2 ms are at least five times rarer than by chance (p < 0.001).

Spikes that one unit has twice within 0.5 ms are removed. With `extra_outputs=True`, a table says what became of every original unit.

## Spike times

The spikes of a unit are timed with one template that follows the probe, and one shift for the whole unit. The times therefore stay at the same point of the waveform when the probe moves.

The true times of the MEArec simulations do not. MEArec places the deepest trough of every probe position at the time of the spike. When the probe moves, this trough can be on another channel with another delay, and the true time then jumps by up to about 0.4 ms relative to the waveform. The spikes of a real neuron do not jump in this way.

This lowers the scores on moving MEArec recordings, because the score allows 0.2 ms. With the three sorters, 36 results of the repair there are too low only because of the times: they reach 0.8 when 0.4 ms are allowed.

| Cause | Results |
|---|---|
| The true times move relative to the waveform (by 2 to 13 samples), and those of the repair by 4 at most | 29 |
| One constant difference for the whole neuron, because another deflection defines the time | 4 |
| The times of the repair move by 3 to 7 samples (0.1 to 0.23 ms) | 2 |
| The original unit was put back, with the times of the sorter | 1 |

A version that uses the deepest trough at every position was tried, and was not kept. It agrees better with MEArec in some neurons, but its times jump relative to the waveform.

## Contribution of the steps

These numbers are neurons found by Kilosort4 in the simulations of its paper, 1,800 in total. They come from an experiment with the same steps, before this package was made. The package finds 1,734.

| Steps | Neurons found |
|---|---|
| Kilosort4 alone | 1,434 |
| Split only | 1,419 |
| Merge only | 1,469 |
| Split and merge | 1,605 |
| Split and merge, then match again | **1,733** |

Splitting alone does not help, because it also divides neurons that were whole. It needs the merge, which joins these parts again and cannot separate mixed units itself.

## Computation

**Long recordings.** Recordings of 30 minutes or more use a part of the data in the first three rounds: 15 to 22 minutes, spread evenly. The last two rounds use everything.

**GPU.** Filters, detection and the comparison of the data with the templates run on an NVIDIA or Apple GPU when there is one. The search for spikes in the match has three versions. The CPU version takes one spike at a time. The two GPU versions take all spikes at once that are the best in their neighborhood, because spikes that share no channels or lie far apart in time do not affect each other. Where the displacement changes, all versions subtract a spike with the templates of both displacements. When equal spikes compete, all versions take the one of the first unit. `metal.py` has the version for Apple GPUs, and `pursuit.py` the one for NVIDIA. The split and the merge run on the CPU.

**Fixed spikes.** With `keep_spikes=True`, three rounds of splitting, merging and following the motion are made, and the spikes are not searched for again. The final cleaning is then limited to joining remaining parts and bursts. The steps shift times to compare waveforms, but the result has the original time of every spike. Spikes of units that the steps leave out stay together in their original unit, and duplicates are not removed.

## Limits of the method

- **Missed neurons.** A neuron without a unit in the original result stays missing.
- **Range of the motion.** Templates cover up to ±100 µm around the usual position of the probe. The package warns when the probe moves farther. Two moments of the recording are compared for shifts of up to 200 µm, so larger jumps are not measured correctly.
- **Spike times.** The time of a unit can differ by a constant of up to 0.3 ms from that of another program, which may use another deflection of the waveform. In rare cases, two parts of a neuron are joined with a wrong delay, and its times then change with the position of the probe.
- **Few channels.** The tests need waveforms on many channels. On tetrodes, the repair is weak.
- **Changes over time.** Waveforms can change with the position of the probe, but a slow change for another reason is not modeled.
- **Thresholds.** They were chosen together, on some of the recordings in the [results](README.md#results).

The steps were first developed for [tidesort](https://github.com/bendichter/tidesort), a complete spike sorter that was also written by an AI model.
