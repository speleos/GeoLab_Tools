# Process-chain examples

One example for every operation a `process_chain` can run: the steps to put in an event, the figure or output they produce, and what to look for. The [README](../README.md#the-process-chain) describes the arguments of each operation.

The figures are made from **synthetic data** by [`examples/make_examples.py`](examples/make_examples.py), which runs exactly the chains shown here through `DASProcessor.run_process_chain`. Run it again after changing the package (`python docs/examples/make_examples.py`, or `... nsd fk` for some examples only). Figures that need real data are marked **Placeholder**.

## Contents

1. [The synthetic event](#the-synthetic-event)
2. [Preparing the data](#preparing-the-data): `decimate_dfdas`, `decimate_channels`, `extract_channel_subset`, `bandpass_filter`, `fk_filter`, `normalize_traces`
3. [Record sections](#record-sections): `plot_seismic_section`, `plot_seismic_2d`, `plot_seismic_zoom`, `plot_seismic_enhanced`, `plot_record_sections`
4. [Spectra](#spectra): `plot_channel_spectrogram`, `plot_channels_spectrogram`, `calculate_nsd`, `plot_nsd`
5. [Coherence and correlation](#coherence-and-correlation): `calculate_coherence_matrix`, `plot_coherence_matrix`, `calculate_coherence_spectrum`, `plot_coherence_spectrum`, `cross_correlate`, `plot_cross_correlation_heatmap`, `plot_cross_correlation_lines`, `calculate_autocorrelation`, `plot_autocorrelation`, `correlate_external`, `plot_external_correlation`
6. [Beamforming](#beamforming): `beamform`, `plot_beamforming`, `plot_beamforming_map`
7. [Envelope and whale calls](#envelope-and-whale-calls): `calculate_hilbert_envelope`, `plot_hilbert_envelope`, `detect_whales`, `plot_whale_envelope`
8. [Output files](#output-files): `dfdas_to_mseed`, `decimate_st`, `dfdas_to_su`, `dfdas_to_csv`, `save_dfdas_file`, `download_waveform_data`

## The synthetic event

60 s of data at 500 Hz on 300 channels, from 30.6 to 36.7 km along the cable. As in a real acquisition, the `dfdas` columns are fibre channel numbers (30000-35980, 1.0213 m apart), every 20th one; with a ROI step of 5, these are ROI channels 6000-7196, the numbers `channel_ranges` uses. The record contains:

| Signal | Where it shows |
|---|---|
| An M 3.1 earthquake at the start of the record, 28-33 km from the channels: P (6 Hz), S (3 Hz) and a hydroacoustic T phase (5 Hz, 1.5 km/s), timed with TauP (iasp91) for each channel | 5, 9 and 19-22 s |
| A slow 3 Hz wave travelling along the fibre at 300 m/s, from the near end | a diagonal line from 5 to 25 s |
| Three fin-whale-like calls (1 s, 23 to 17 Hz) from a source 600 m off the cable at 34.5 km | hyperbolas at 31, 42 and 53 s |
| A 12 Hz tone, the same on every channel of the first 2 km (machinery on shore) | 30.6-32.6 km |
| Random noise, and a different gain on every channel (coupling) | everywhere |

The event, as it would be in `sources.py` (the script builds the processor directly):

```python
"SYNTHETIC": {
    "start_time": "2026-04-13 08:30:00", "window_in": 0, "window_duration": 60,
    "earthquake": {"latitude": 32.40, "longitude": -16.65, "depth": 10.0, "magnitude": 3.1},
    "channel_ranges": "all",
    "process_chain": [ ... ],
},
```

with `channel_ranges` `"all"` (6000-7196, step 4) and `"three_sets"` (6000-6200, 6400-6600, 6800-7000, step 4), `offset_ranges` `"31-33 km"` (31000-33000, step 20), a reference station `SYN1` at the start of the cable (`station_coordinates` and `exec_params["station"]`) and a channel-coordinates file in `coords_path`.

Most examples start by decimating from 500 to 100 Hz:

```python
{"operation": "decimate_dfdas", "params": {"factors": [5]}},
```

## Preparing the data

These steps change `DAS.dfdas` in place, so every later step of the chain sees their result. The before/after figures of this section are drawn by the example script, not by the package.

### `decimate_dfdas`

Anti-aliased decimation by the product of `factors`; without `factors`, `freq_params["decimation_factor"]` is used.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
],
```

```
before: 30000 samples x 300 channels, dt = 0.002 s
after:  6000 samples x 300 channels, dt = 0.01 s
```

### `decimate_channels`

Spatial decimation: keeps one trace (column) in `factor`, starting from the first loaded channel or from the channel number `first`. The column labels (fibre channel numbers) and `meta["dx"]` are kept, so distances stay right, and later steps such as `fk_filter` use the new trace spacing. `meta["channel_decimation"]` records the product of the factors applied.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "decimate_channels", "params": {"factor": 4}},
],
```

![decimate_channels](images/examples/decimate_channels.png)

The 300 channels become 75 (30000, 30080, ... 35920), and the trace spacing goes from 20.4 m to 81.7 m. The traces are only selected, not filtered: a wave whose wavelength is shorter than twice the new spacing is aliased. Here the 300 m/s wave is aliased above about 1.8 Hz (300 m/s / (2 × 81.7 m)), which is why it looks blocky; the earthquake and the whale calls cross the cable fast and are not affected. To avoid aliasing, remove the slow waves first with `fk_filter`, or lower the frequencies with `bandpass_filter`.

### `extract_channel_subset`

Keeps the channels of an entry of `offset_ranges`, given in the `dfdas` column numbers.

```python
"process_chain": [
    {"operation": "extract_channel_subset", "params": {"offset_range_key": "31-33 km"}},
],
```

```
before: 300 channels, 30000-35980
after:  101 channels, 31000-33000 (31.66-33.70 km)
```

When some requested channels are not loaded, the step logs them and shows a map of the requested and loaded channels (`plot_channel_map`). Here the range `"every 10"` asks for every 10th channel from 31000 to 32000, but only every 20th is loaded:

![plot_channel_map](images/examples/plot_channel_map.png)

Each row starts at the channel on the left axis. Green: requested and loaded; red: requested but missing; blue: loaded but not requested. File: `<figures_path>/<event>_<offset_range_key>_channel_map.png` and `.pdf` (spaces become underscores).

### `bandpass_filter`

Zero-phase Butterworth band-pass; with only `freqmin` a high-pass, with only `freqmax` a low-pass.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "bandpass_filter", "params": {"freqmin": 2, "freqmax": 10, "order": 4, "taper": 0.05}},
],
```

![bandpass_filter](images/examples/bandpass_filter.png)

The 2-10 Hz band keeps the earthquake and the slow wave; the 20 Hz whale calls, the 12 Hz tone and most of the noise go. The filter is recorded in `dfdas.meta["filters"]`.

### `fk_filter`

Keeps the energy with an apparent velocity along the cable between `vmin` and `vmax` (m/s).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
],
```

![fk_filter](images/examples/fk_filter.png)

The 300 m/s wave is removed. The earthquake and the apex of each whale call stay: they cross the cable fast. The flanks of the hyperbolas, where the call moves along the cable at close to 1500 m/s, are weakened by the smooth edge of the filter (`sigma`). The 12 Hz tone is the same on every channel (zero wavenumber, an infinite apparent velocity), so it passes. `taper` (a Tukey window on both axes) reduces the ringing from the edges of the record, at the cost of the first and last few seconds.

### `normalize_traces`

Divides every channel by its own RMS (or standard deviation, `"std"`).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "normalize_traces", "params": {"normalization_strategy": "rms"}},
],
```

![normalize_traces](images/examples/normalize_traces.png)

The vertical stripes before normalisation are the different gains of the channels. Afterwards, all channels have the same RMS. The data become dimensionless (`dfdas.meta["normalization"]`), so export float, not int32, MiniSEED after this step.

## Record sections

These plots expect an earthquake: the event's `earthquake` dict gives the source, and the P, S and T arrival times are computed with TauP for the reference station (`station`, default the first of `station_coordinates`). With `start_time` the origin time, the marks are times after the origin.

### `plot_seismic_section`

Wiggle section, with automatic gain control (`use_agc`) and the P, S and T times.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "plot_seismic_section", "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "channel_step": 3,
                                                     "max_time_s": 40, "station": "SYN1"}},
],
```

![plot_seismic_section](images/examples/plot_seismic_section.png)

File: `<figures_path>/Seismic_Plots/<event>_record_section.png`.

### `plot_seismic_2d`

The same section as an image, band-passed 0.5-20 Hz, each channel divided by its standard deviation.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "plot_seismic_2d", "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "max_time_s": 40,
                                                "station": "SYN1"}},
],
```

![plot_seismic_2d](images/examples/plot_seismic_2d.png)

The earthquake arrives first at the far end (the epicentre is closer to it) and the T phase last. The slow wave crosses the section in 20 s. File: `<figures_path>/Seismic_Plots/<event>_record_section_2d.png`.

### `plot_seismic_zoom`

A time window of the image (`t_min` to `t_max`), with the mean of all channels beside it.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "plot_seismic_zoom", "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "t_min": 5, "t_max": 30}},
],
```

![plot_seismic_zoom](images/examples/plot_seismic_zoom.png)

The stacked trace adds the channels without moveout correction, so arrivals that are nearly flat along the cable (here P and S) stack best. File: `<figures_path>/Seismic_Plots/<event>_record_section_zoom.png`.

### `plot_seismic_enhanced`

Three panels: AGC wiggles, an AGC image and the stacked trace, band-passed 0.5-20 Hz, with the P, S and T times.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "plot_seismic_enhanced", "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "channel_step": 3,
                                                      "max_time_s": 40, "station": "SYN1"}},
],
```

![plot_seismic_enhanced](images/examples/plot_seismic_enhanced.png)

AGC divides each trace by its running RMS, so the noise between arrivals is as loud as the arrivals. That brings out weak arrivals on real data, but makes the stack of this synthetic noisy. File: `<figures_path>/Seismic_Plots/<event>_enhanced_section.png`.

### `plot_record_sections`

The full record section from the MiniSEED stream (made from `dfdas` when there is none), with TauP phase curves for every trace. See [Record section options](../README.md#record-section-options).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "plot_record_sections", "params": {"agc": True, "t_phase": True, "freqmin": 0.5, "freqmax": 20}},
],
```

![plot_record_sections](images/examples/plot_record_sections.png)

Files: `<figures_path>/<event>_record-section.pdf` and `.eps`. It needs `exec_params["station"]` (the cable's reference station) in `station_coordinates`. `exec_params["land_station"]` is optional: when it is given, the time window starts `window_in` before the first P at the land station, otherwise at the cable station.

With `exec_params["plot_land_station"]` the land station's three components are drawn beside the cable, and with `plot_stack` four stacks of cable traces. The land-station data come from the event's `MSEED_file` (in `MSEED_path`) or from `path_params["mseed_land_stations"]`, and are downloaded with `download_waveform_data` when neither has them:

![plot_record_sections with a land station](images/examples/plot_record_sections_land.png)

**Placeholder.**

The same step draws a map of the event and the cable with cartopy ([Event map](../README.md#event-map)), as `<figures_path>/<event>_map.pdf` and `.png`. The synthetic event has no coastline or bathymetry worth showing:

![Event map](images/examples/event_map.png)

**Placeholder.**

## Spectra

### `plot_channel_spectrogram`

The spectrogram of one channel under its waveform.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "plot_channel_spectrogram", "params": {"channel": 34500, "fmax": 50, "segment_s": 1}},
],
```

![plot_channel_spectrogram](images/examples/plot_channel_spectrogram.png)

Channel 34500 is near the whale: the three calls are the short 17-23 Hz marks at 31, 42 and 53 s, below the earthquake's P, S and T. File: `<figures_path>/<event>_spectrogram_ch34500.png` and `.pdf`. With `stream="mseed"` the channel is taken from the MiniSEED stream instead.

### `plot_channels_spectrogram`

Spectrograms of several channels in one figure, on one colour scale (`common_scale`), with their waveforms (`waveforms`).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "plot_channels_spectrogram", "params": {"channels": [30600, 32600, 34500, 35900], "fmax": 50,
                                                          "segment_s": 1, "waveforms": True}},
],
```

![plot_channels_spectrogram](images/examples/plot_channels_spectrogram.png)

The 12 Hz tone shows only on the first channel; the whale calls are strongest at 34500; the T phase spreads in time as the channels get farther apart. Without `channels`, `n_channels` (4) evenly spaced channels are used. File: `<figures_path>/<event>_spectrogram_ch30600-ch35900.png` and `.pdf`.

### `calculate_nsd` and `plot_nsd`

Noise spectral density of each set of a `channel_ranges` entry (Welch, `segment_s` segments), then all sets in one figure.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "calculate_nsd", "params": {"channel_range": "three_sets", "segment_s": 5}},
    {"operation": "plot_nsd", "params": {}},
],
```

![plot_nsd](images/examples/plot_nsd.png)

The lines are the median NSD of each set and the shading the 10th-90th percentiles across its channels. The 12 Hz tone is only in the first set, and the whale calls (20 Hz) grow towards the third set, which is closest to the whale. Files: one CSV per set, `<nsd_path>/<event>_NSD_three_sets_6000-6200.csv`, ..., and `<figures_path>/<event>_NSD.png` and `.pdf`.

## Coherence and correlation

### `calculate_coherence_matrix` and `plot_coherence_matrix`

Magnitude-squared coherence between every pair of channels, averaged over `freqmin`-`freqmax`.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "calculate_coherence_matrix", "params": {"freqmin": 10, "freqmax": 14, "segment_s": 5,
                                                           "channel_step": 2}},
    {"operation": "plot_coherence_matrix", "params": {}},
],
```

![plot_coherence_matrix](images/examples/plot_coherence_matrix.png)

In the 10-14 Hz band, the channels of the first 2 km are coherent with each other (the 12 Hz tone) and with no others. Averaged over 4 Hz, the 0.2 Hz-wide tone gives a coherence of about 0.2; a band closer to the tone gives more. Files: `<coherence_path>/<event>_coherence_10-14Hz.csv` and `<figures_path>/<event>_coherence.png` and `.pdf`.

### `calculate_coherence_spectrum` and `plot_coherence_spectrum`

Coherence between two channels against frequency, with its phase and the significance level.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "calculate_coherence_spectrum", "params": {"channel_a": 30600, "channel_b": 30800, "segment_s": 5}},
    {"operation": "plot_coherence_spectrum", "params": {}},
],
```

![plot_coherence_spectrum](images/examples/plot_coherence_spectrum.png)

Two channels 204 m apart are coherent where the earthquake and the slow wave have energy (2-8 Hz), at the tone (12 Hz, phase 0: the same signal on both) and partly at 20 Hz (the whale). Above the dashed line the coherence is significant at 95%. Files: `<coherence_path>/<event>_coherence_ch30600-ch30800.csv` and `<figures_path>/<event>_coherence_spectrum.png` and `.pdf`.

### `cross_correlate`, `plot_cross_correlation_heatmap` and `plot_cross_correlation_lines`

Cross-correlation of every channel with a reference channel, up to `max_lag_seconds`. `reference` is the reference's position along the cable as a fibre channel number, the number in the `dfdas` column labels (at `reference × dx` metres); these numbers stay with the data through channel subsets, decimation and the filters. A channel that is not loaded is replaced by the nearest one; with no `reference`, or one outside the loaded channels, the middle channel is used.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "bandpass_filter", "params": {"freqmin": 2, "freqmax": 10}},
    {"operation": "cross_correlate", "params": {"max_lag_seconds": 5}},
    {"operation": "plot_cross_correlation_heatmap", "params": {}},
    {"operation": "plot_cross_correlation_lines", "params": {}},
],
```

![plot_cross_correlation_heatmap](images/examples/plot_cross_correlation_heatmap.png)

![plot_cross_correlation_lines](images/examples/plot_cross_correlation_lines.png)

The steep band through zero lag is the earthquake, which crosses the cable fast; the shallow lines are the slow wave, whose lag grows by 1 s every 300 m. The line plot shows three channels (first, middle, last; `channels_to_plot` picks others). The results stay in `DAS.cross_correlation_results`. Files: `<figures_path>/<event><suffix>_crosscorr.png` and `_crosscorr_lines.png`, each with a `.pdf`.

### `calculate_autocorrelation` and `plot_autocorrelation`

The autocorrelation of each channel, up to `max_lag_s`.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "calculate_autocorrelation", "params": {"max_lag_s": 3, "freqmin": 2, "freqmax": 10, "channel_step": 2}},
    {"operation": "plot_autocorrelation", "params": {}},
],
```

![plot_autocorrelation](images/examples/plot_autocorrelation.png)

The bands at fixed lags are the dominant periods of the earthquake (3 Hz S, 5 Hz T); the pattern on the first 2 km is where the tone leaks into the band. On real data, a repeated arrival (a reverberation in the water layer, a multiple) appears as a band at its delay. Files: `<correlation_path>/<event>_autocorr_all_channels.csv` and `<figures_path>/<event>_autocorr.png` and `.pdf`.

### `correlate_external` and `plot_external_correlation`

Correlates the channels around `channel` with an external record (a hydrophone, a seismometer) and finds the channel that matches it best.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "correlate_external", "params": {"signal": "EXTERNAL/hydrophone.mseed", "channel": 33000,
                                                   "n_neighbours": 20, "max_lag_s": 2, "freqmin": 2, "freqmax": 10}},
    {"operation": "plot_external_correlation", "params": {}},
],
```

![plot_external_correlation](images/examples/plot_external_correlation.png)

The synthetic "hydrophone" is channel 33000 recorded 0.3 s later, at 100 Hz, with its own noise. The best channel is 33000, with r = 0.98 at a lag of -0.3 s (the DAS channel is earlier). Top: the peak correlation of each channel tried (the alternating sign is the 2-10 Hz waveform shifting by half a period from channel to channel); middle: the correlation of the best channel against lag; bottom: both records aligned. Files: `<correlation_path>/<event>_xcorr_XX.HYD..HDH_ch33000.csv` and `<figures_path>/<event>_xcorr_33000.png` and `.pdf`.

## Beamforming

### `beamform`, `plot_beamforming` and `plot_beamforming_map`

Sliding-window f-k beamforming (ObsPy `array_processing`). With `geometry="line"` the channels are placed on a straight line by their cable distance, and the slowness is along the cable; `"coords"` uses the channel coordinates file and gives a 2-D slowness and back azimuth.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "beamform", "params": {"freqmin": 2, "freqmax": 10, "win_len_s": 2, "channel_step": 2,
                                         "geometry": "line", "slowness_max": 1.0}},
    {"operation": "plot_beamforming", "params": {}},
    {"operation": "plot_beamforming_map", "params": {}},
],
```

![plot_beamforming](images/examples/plot_beamforming.png)

![plot_beamforming_map](images/examples/plot_beamforming_map.png)

Negative slowness: the waves travel towards the near end. P arrives at 5 s with about 10 km/s along the cable, S at 9 s with 5.5 km/s and the T phase at 17-23 s with 2.2 km/s, all apparent velocities of waves reaching the cable at an angle. The slow wave (3.3 s/km) is outside `slowness_max`. Files: `<beamforming_path>/<event>_beam_bartlett_2-10Hz.csv` and `.npz` (the power maps), `<figures_path>/<event>_beam.png` and `_beam_map.png` (and `.pdf`).

## Envelope and whale calls

### `calculate_hilbert_envelope` and `plot_hilbert_envelope`

The envelope of every channel (the amplitude of the analytic signal), divided by the channel's median. See [Envelope](../README.md#envelope).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
    {"operation": "bandpass_filter", "params": {"freqmin": 2, "freqmax": 10}},
    {"operation": "calculate_hilbert_envelope", "params": {}},
    {"operation": "plot_hilbert_envelope", "params": {"vmin": 1, "vmax": 50}},
],
```

![plot_hilbert_envelope](images/examples/plot_hilbert_envelope.png)

The P, S and T phases stand out after the slow wave has been removed. Their envelopes are up to 50 times the channel median, so this example uses a wider colour range than the default 0.7-2, which suits weaker signals such as whale calls. The grey patches rising from 5 s at 31 km to 25 s at 36.5 km are what is left of the slow wave: with 20.4 m between traces it is spatially aliased above about 7 Hz (300 m/s / (2 × 20.4 m)), and its aliased energy has a high apparent velocity, which the filter keeps. Keeping fewer traces (`decimate_channels`) lowers that limit further. File: `<figures_path>/Envelopes/env_<event>.png` and `.pdf`.

### `detect_whales`

Finds baleen whale calls: peaks of the band-passed amplitude, each confirmed by correlation with a call template. See [Whale call detection](../README.md#whale-call-detection).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "detect_whales", "params": {"species": "fin", "detection_mode": "auto",
                                              "detection": {"band_detect": [15, 25]},
                                              "spectrogram": {"fmin": 10, "fmax": 40, "nperseg": 256,
                                                              "noverlap": 224, "nfft": 512}}},
],
```

![detect_whales](images/examples/detect_whales.png)

`"auto"` picks the channel with the strongest 15-25 Hz signal, here the one nearest the whale. The three calls cross the threshold and correlate with the fin-whale template:

```
station 34560 (34.56 km)  08:30:30.61  corr 0.61  SNR 7.8
station 34560 (34.56 km)  08:30:41.61  corr 0.61  SNR 7.7
station 34560 (34.56 km)  08:30:52.61  corr 0.62  SNR 7.8
```

(The station code of a trace from `dfdas_to_mseed` is its distance along the cable in metres.) The default `spectrogram` settings (`nperseg` 1042) suit long records; this 60 s example uses shorter windows. Files: `<figures_path>/<event>_whale-detections.png` and `<csv_out_path>/<event>_whale-detections.csv`.

### `plot_whale_envelope`

The envelope beside the spectrogram of the detection channel, with the detections across both. See [Detections on the envelope](../README.md#detections-on-the-envelope).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "detect_whales", "params": {"species": "fin", "detection_mode": "auto",
                                              "detection": {"band_detect": [15, 25]},
                                              "spectrogram": {"fmin": 10, "fmax": 40, "nperseg": 256,
                                                              "noverlap": 224, "nfft": 512}}},
    {"operation": "bandpass_filter", "params": {"freqmin": 10, "freqmax": 40}},
    {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
    {"operation": "calculate_hilbert_envelope", "params": {}},
    {"operation": "plot_whale_envelope", "params": {"vmin": 0.7, "vmax": 2}},
],
```

![plot_whale_envelope](images/examples/plot_whale_envelope.png)

The detections are made on the decimated data; the band-pass and the f-k filter then prepare the envelope. Each call is a dark patch at 34.5 km, where the whale is closest to the cable. The f-k filter keeps the whole hyperbola: the whale is 600 m off the cable, so its call crosses the channels shown at more than 1500 m/s. The red lines mark the start of each call, so they sit at the lower edge of the patches. File: `<figures_path>/Envelopes/env_whales_<event>.png` and `.pdf`.

## Output files

### `dfdas_to_mseed`

Converts `dfdas` to an ObsPy `Stream`, kept in `DAS.mseed_stream`, and with `write=True` writes it as MiniSEED.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "dfdas_to_mseed", "params": {"write": True}},
],
```

```
300 Trace(s) in Stream:
XX.30639..HSF | 2026-04-13T08:30:00.000000Z - 2026-04-13T08:30:59.990000Z | 100.0 Hz, 6000 samples
...
(298 other traces)
...
XX.36746..HSF | 2026-04-13T08:30:00.000000Z - 2026-04-13T08:30:59.990000Z | 100.0 Hz, 6000 samples
```

File: `<MSEED_path>/<event>_100.0Hz.mseed` (14.7 MB); `MSEED_path` is created when it does not exist, and the step stops with an error when it cannot be. The network, channel and location come from `trace_header`; each station code is the channel's distance along the cable in metres. `dType="int"` scales the data to int32 counts.

### `decimate_st`

Decimates the stream (not `dfdas`) by `freq_params["decimation_factor"]`.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "dfdas_to_mseed", "params": {"write": False}},
    {"operation": "decimate_st", "params": {}},
],
```

With `decimation_factor` `[5]`:

```
300 Trace(s) in Stream:
XX.30639..HSF | 2026-04-13T08:30:00.000000Z - 2026-04-13T08:30:59.950000Z | 20.0 Hz, 1200 samples
...
```

### `dfdas_to_su`

Seismic Unix, or SEG-Y with `segy=True`, with the cable distance and the channel coordinates in the trace headers. See [Seismic Unix and SEG-Y output](../README.md#seismic-unix-and-seg-y-output).

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "dfdas_to_su", "params": {}},
    {"operation": "dfdas_to_su", "params": {"segy": True}},
],
```

Files: `<SGY_path>/<event>.su` and `<event>.sgy` (7.3 MB each).

### `dfdas_to_csv`

The whole `dfdas` as a CSV table: one row per sample, one column per channel.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "dfdas_to_csv", "params": {}},
],
```

File: `<csv_out_path>/<event>.csv` (35.6 MB: CSV is large; prefer MiniSEED, SU or HDF5 for more than a few channels).

### `save_dfdas_file`

Saves `dfdas` to HDF5 in the layout of the original files, so it can be loaded again like raw data.

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "save_dfdas_file", "params": {}},
],
```

File: `<events_path>/<event>.hdf5`, or `params["filename"]`. The header is copied from the first file that was loaded, so this step needs data loaded from files. **No example yet: to be run on real data.**

### `download_waveform_data`

Downloads land-station waveforms from an EIDA node (FDSN web services; `eida_url`, default `https://webdc.eu`).

```python
"process_chain": [
    {"operation": "download_waveform_data", "params": {"station_code": "PMAR", "network": "PM", "channel": "HH?",
                                                       "starttime": "2026-04-13T08:30:00",
                                                       "endtime": "2026-04-13T08:31:00"}},
],
```

Give `station_code`, `network`, `starttime` and `endtime` in a chain: the step asks for any of them that is missing at the terminal, which stops a batch run. The stream is returned and, with `save_stream=True`, kept in `DAS.station_streams[<station_code>]`; it is not written to a file. **No example yet: it needs network access and a real event.**
