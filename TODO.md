# TODO

Open problems in das-processor and the examples that still need real data.

## Real data for docs/examples.md

The examples page ([docs/examples.md](docs/examples.md)) is made from synthetic data by
`docs/examples/make_examples.py`. These parts need a real event:

- [ ] **Event map** (`docs/images/examples/event_map.png`, placeholder). It is drawn by
  `plot_record_sections` with cartopy (`pip install "das-processor[maps]"`), ideally with
  `path_params["bathymetry_grid"]`. The synthetic event has no coastline worth showing.
- [ ] **Record section with the land-station panel**
  (`docs/images/examples/plot_record_sections_land.png`, placeholder). It needs
  `exec_params["plot_land_station"]` (and `plot_stack`), a land station in
  `station_coordinates` and its MiniSEED data.
- [ ] **`save_dfdas_file`**: no example output yet. It copies the header of the original HDF5
  file, so it needs data loaded from files.
- [ ] **`download_waveform_data`**: no example output yet. It needs network access and a real
  event; give `station_code`, `network`, `channel`, `starttime` and `endtime`.

## Open problems

- [ ] **Terminal prompts in `download_waveform_data`.** It asks at the terminal (`input()`)
  for anything it is not given, which stops a batch run that nobody is watching. It should
  raise an error, or log and return None, when run from a process chain.
- [ ] **The land-station download fallback in `plot_record_sections`.** When the land-station
  data are not in the event's `MSEED_file` or in `path_params["mseed_land_stations"]`,
  `_load_land_station` calls `download_waveform_data` with only the station code and the
  window. Without `network` (and `channel`) it prompts, as above. It should pass
  `exec_params["network"]` or the station's network and the channels from
  `station_coordinates`, or skip the panel.
- [ ] **The `cross_correlation` template's `reference`.** Since 0.4.33, `reference` is a fibre
  channel number (a `dfdas` column). The template gives 35000, which assumes a `roi_step`
  of 5 for its data (ROI channel 7000). Check this against the files in
  `./DATA2/DATA_dphi`: with another `roi_step` the reference falls outside the loaded
  channels and the middle channel is used, with a warning.
