# Events to process. The key is the event name (used in output file names).
#
# Fields (see the README for all of them):
#   start_time       window start; for an earthquake, the origin time
#   end_time / window_duration
#                    window end, or its length in seconds (one of the two is required)
#   window_in        seconds before start_time (or before the P arrival) to include (default 0)
#   channel_ranges   name of a channel range in defaults.py
#   GPS              True if the interrogator clock was GPS-locked (else clock_offset is applied)
#   earthquake       optional: makes the event an earthquake, cut around the P arrival at
#                    exec_params["station"]. A dict with latitude, longitude, depth (km),
#                    magnitude and optionally local (True/False: overrides the 100 km test
#                    the record-section plots use)
#   mode             optional: "load" (default), "time_lapse", "s3_download" or "delete_data"
#   process_chain    optional list of {"operation": <DASProcessor method>, "params": {...}}
#
# An older sources.py ("type": "seismic" with the earthquake fields at the top level,
# "mode": "seismic") is converted with:  das-processor convert-sources sources.py

sources={
"EQ_20260413": # an earthquake: the window starts window_in seconds before the P arrival at exec_params["station"]
	{"start_time": '2026-04-13 08:30:00.0',  # origin time
	"earthquake": {"latitude": 31.51, "longitude": -16.21, "depth": 0.0, "magnitude": 2.3},
	"window_in": 5, "window_duration": 60, "GPS": True, "channel_ranges": 'mseed_A',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [2]}},
		{"operation":'plot_seismic_section', "params":{}},
		{"operation":'dfdas_to_su', "params":{}},  # Seismic Unix file: cable distance, receiver coordinates
		                                          # and the epicentre in the trace headers
		{"operation":'dfdas_to_su', "params":{"segy": True}},  # the same as SEG-Y rev 1
		{"operation":'plot_channel_spectrogram', "params":{"fmax": 50}},  # first loaded channel, or "channel": N
		{"operation":'plot_channels_spectrogram', "params":{"n_channels": 4,  # evenly spaced along the cable,
		                                                    "fmax": 50, "waveforms": True}},  # or "channels": [...]
		{"operation":'calculate_coherence_spectrum', "params":{"channel_a": 1000, "channel_b": 1100,  # nearest loaded ones
		                                                       "segment_s": 5}},  # at least 2 segments in the window
		{"operation":'plot_coherence_spectrum', "params":{}},  # the spectrum just calculated
		{"operation":'calculate_coherence_matrix', "params":{"freqmin": 2, "freqmax": 10,  # every pair of loaded channels,
		                                                     "segment_s": 5, "channel_step": 2}},  # every 2nd one
		{"operation":'plot_coherence_matrix', "params":{}},  # the matrix just calculated, against distance (km)
		{"operation":'calculate_autocorrelation', "params":{"max_lag_s": 5,  # lags 0-5 s, each loaded channel,
		                                                    "freqmin": 2, "freqmax": 10}},  # band-passed first
		{"operation":'plot_autocorrelation', "params":{}},  # the autocorrelations just calculated
		{"operation":'beamform', "params":{"freqmin": 2, "freqmax": 10, "win_len_s": 2,  # 2 s windows, Bartlett
		                                   "channel_step": 2,  # every 2nd loaded channel
		                                   "geometry": 'line'}},  # slowness along the cable; 'coords' gives 2-D
		                                                          # slowness and back azimuth, but needs the
		                                                          # coordinates CSV of path_params
		{"operation":'plot_beamforming', "params":{}},      # power, slowness and velocity against time
		{"operation":'plot_beamforming_map', "params":{}},  # power against time and slowness along the cable
		]
	},

"NOISE": # ambient noise: noise spectral density, then normalised traces
	{"start_time": '2026-04-13 03:00:00.0',
	"window_in": 0, "window_duration": 600, "GPS": True, "channel_ranges": 'mseed_A',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [5]}},
		{"operation":'calculate_nsd', "params":{"segment_s": 10}},  # one set per triplet of the event's
		                                                           # channel_ranges (or "channel_range": ...)
		{"operation":'plot_nsd', "params":{}},  # median and 10-90 percentiles of each set
		{"operation":'normalize_traces', "params":{"normalization_strategy": 'rms'}},  # or 'std'; changes the data,
		                                                                               # so it comes after the NSD
		{"operation":'plot_channels_spectrogram', "params":{"n_channels": 4}},  # normalised levels, comparable
		]
	},

"WHALES": # baleen whale calls: band-passed envelope peaks confirmed against a call template
          # the template (FIN_100Hz.txt for "fin") must be in the folder you run from: init_whale_templates()
          # copies the bundled ones (a first run without it copies them too, then stops with an error)
	{"start_time": '2026-04-13 06:00:00.0', "type": 'whales',
	"window_in": 0, "window_duration": 600, "GPS": True, "channel_ranges": 'mseed_A',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [10]}},  # keep the rate well above 2 x 40 Hz
		{"operation":'detect_whales', "params":{"species": 'fin',  # or 'blue', 'humpback', 'sei', 'minke'
		                                        "detection_mode": 'auto',  # strongest channel; 'single' with
		                                                                   # "channel_idx", or 'all' (slow)
		                                        "detection": {"band_detect": [15, 25], "thresh": 4.5,
		                                                      "corr_thresh": 0.15},
		                                        "spectrogram": {"fmin": 10, "fmax": 40}}},
		# figure in figures_path, detections in csv_out_path/<event>_whale-detections.csv
		]
	},

"WHALES_ENVELOPE": # whale calls on the envelope: detections beside the spectrogram of the detection channel
                   # needs the call template in the folder you run from, as WHALES
	{"start_time": '2026-04-13 06:00:00.0', "type": 'whales',
	"window_in": 0, "window_duration": 120, "GPS": True, "channel_ranges": 'mseed_A',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [10]}},
		{"operation":'detect_whales', "params":{"species": 'fin', "detection_mode": 'auto',  # on the
		                                        "detection": {"band_detect": [15, 25]},     # unfiltered data
		                                        "spectrogram": {"fmin": 10, "fmax": 40}}},
		{"operation":'bandpass_filter', "params":{"freqmin": 10, "freqmax": 40}},  # then the envelope
		{"operation":'fk_filter', "params":{"vmin": 1400, "taper": 0.1}},          # of the calls only
		{"operation":'calculate_hilbert_envelope', "params":{}},
		{"operation":'plot_whale_envelope', "params":{"vmin": 0.7, "vmax": 2, "cmap": 'Greys'}},
		# figure: <figures_path>/Envelopes/env_whales_WHALES_ENVELOPE.png and .pdf
		]
	},

"EXTERNAL_CORRELATION": # correlates DAS channels with an external record (hydrophone, seismometer, ...)
                        # and finds the channel that matches it best; the external file must cover the window
	{"start_time": '2026-04-13 08:30:00.0',
	"window_in": 0, "window_duration": 300, "GPS": True, "channel_ranges": 'mseed_A',
	'process_chain':[
		{"operation":'correlate_external', "params":{"signal": './EXTERNAL/hydrophone.mseed',  # any file ObsPy reads
		                                             "trace_id": None,  # e.g. 'XX.HYD..HDH' (default: the first trace)
		                                             "channel": 1000, "n_neighbours": 20,  # and 20 loaded channels on each side
		                                             "max_lag_s": 2, "freqmin": 2, "freqmax": 10}},
		{"operation":'plot_external_correlation', "params":{}},  # best channel, correlation and lag along the cable
		]
	},

"EQ_RECORD_SECTION": # an earthquake plotted as a record section, with the location map (cartopy and ./plot_GMTmap.sh)
	{"start_time": '2026-04-13 08:30:00.0',  # origin time
	"end_time": '2026-04-13 08:32:00.0',
	"earthquake": {"latitude": 31.51, "longitude": -16.21, "depth": 10.0, "magnitude": 2.7,
	               "local": True},  # local: treat as a local earthquake in the plots, whatever the distance
	"window_in": 10, "GPS": True, "channel_ranges": 'seismic10',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [5]}},
		{"operation":'plot_record_sections', "params":{"agc": True, "t_phase": True,   # AGC and T phase,
		                                               "freqmin": 0.5, "freqmax": 20}},  # as plot_seismic_enhanced
		# the other section plots, between start_offset_km and end_offset_km along the cable
		{"operation":'plot_seismic_enhanced', "params":{"start_offset_km": 30.8, "end_offset_km": 50.0,  # wiggles,
		                                                "channel_step": 8, "max_time_s": 40}},  # heatmap and stack
		{"operation":'plot_seismic_zoom', "params":{"start_offset_km": 30.8, "end_offset_km": 50.0,
		                                            "t_min": 5, "t_max": 30}},  # zoom on the P and S arrivals
		{"operation":'plot_seismic_2d', "params":{"start_offset_km": 30.8, "end_offset_km": 50.0,
		                                          "max_time_s": 45}},  # the section as an image
		# last, as it changes the data in place: keep apparent velocities above 1400 m/s, then plot again
		{"operation":'fk_filter', "params":{"vmin": 1400, "taper": 0.1}},
		{"operation":'plot_seismic_section', "params":{"start_offset_km": 30.8}},  # the f-k filtered section
		]
	},

"EQ_FK_ENVELOPE": # an earthquake: f-k filtered, then the envelope of every channel as an image
	{"start_time": '2026-04-13 08:30:00.0',  # origin time
	"earthquake": {"latitude": 31.51, "longitude": -16.21, "depth": 10.0, "magnitude": 2.7},
	"window_in": 10, "window_duration": 120, "GPS": True, "channel_ranges": 'seismic10',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [5]}},
		{"operation":'fk_filter', "params":{"vmin": 1400,  # keep apparent velocities above 1400 m/s,
		                                    "taper": 0.1}},  # removing slow waves along the cable
		{"operation":'calculate_hilbert_envelope', "params":{}},  # |Hilbert| of each channel / its median
		{"operation":'plot_hilbert_envelope', "params":{"vmin": 0.7, "vmax": 2,  # log scale; 1 = the
		                                                "cmap": 'Greys'}},  # channel's typical level
		# figure: <figures_path>/Envelopes/env_EQ_FK_ENVELOPE.png and .pdf
		]
	},

"EQ_BANDPASS_ENVELOPE": # an earthquake: band-passed, then the envelope of every channel as an image
	{"start_time": '2026-04-13 08:30:00.0',  # origin time
	"earthquake": {"latitude": 31.51, "longitude": -16.21, "depth": 10.0, "magnitude": 2.7},
	"window_in": 10, "window_duration": 120, "GPS": True, "channel_ranges": 'seismic10',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [5]}},
		{"operation":'bandpass_filter', "params":{"freqmin": 2, "freqmax": 10,  # zero-phase Butterworth;
		                                          "order": 4, "taper": 0.05}},  # one corner: high/low-pass
		{"operation":'calculate_hilbert_envelope', "params":{}},  # |Hilbert| of each channel / its median
		{"operation":'plot_hilbert_envelope', "params":{"vmin": 0.7, "vmax": 2, "cmap": 'Greys'}},
		# figure: <figures_path>/Envelopes/env_EQ_BANDPASS_ENVELOPE.png and .pdf
		]
	},

"EQ_FK_BANDPASS_ENVELOPE": # an earthquake: f-k filtered and band-passed, then the envelope of every channel
	{"start_time": '2026-04-13 08:30:00.0',  # origin time
	"earthquake": {"latitude": 31.51, "longitude": -16.21, "depth": 10.0, "magnitude": 2.7},
	"window_in": 10, "window_duration": 120, "GPS": True, "channel_ranges": 'seismic10',
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [5]}},
		{"operation":'fk_filter', "params":{"vmin": 1400, "taper": 0.1}},  # removes the slow waves,
		{"operation":'bandpass_filter', "params":{"freqmin": 2, "freqmax": 10,  # then keeps one band
		                                          "order": 4, "taper": 0.05}},  # of the fast ones
		{"operation":'calculate_hilbert_envelope', "params":{}},  # |Hilbert| of each channel / its median
		{"operation":'plot_hilbert_envelope', "params":{"vmin": 0.7, "vmax": 2, "cmap": 'Greys'}},
		# figure: <figures_path>/Envelopes/env_EQ_FK_BANDPASS_ENVELOPE.png and .pdf
		]
	},

"cross_correlation": # performs cross-correlation between traces
	{"start_time":'2026-04-12 08:30:00.0',
	"window_in": 0, "GPS": True, "channel_ranges": 'cross_correlation',
	"DAS_data_path": './DATA2/DATA_dphi' , # overrides the default path for DAS data
	"save_DAS_event": False,
	"end_time":'2026-04-13 00:00:00.0',
	"window_duration": 14400,
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [10,10]}}, # decimating 100 times, in two steps
		{"operation":'cross_correlate', "params":{"reference": 35000, "max_lag_seconds": 1}},  # reference: fibre channel
		                                                     # number (dfdas column), here ROI channel 7000 x roi_step 5
		{"operation":'plot_cross_correlation_heatmap', "params":{}},  # every channel against lag
		{"operation":'plot_cross_correlation_lines', "params":{}},  # 3 evenly spaced channels, or
		                                                           # "channels_to_plot": [...]
		]
	},

"DECIMATE_MSEED": # loads a day of data at a time, decimates it, saves individual channels as separate miniSEED files
                  # each day is exported to EVENTS/DECIMATE_MSEED_<YYYYmmdd_HHMM>.hdf5 when save_DFDAS is on,
                  # and loaded from there on later runs
	{"start_time":'2024-08-03 08:30:00.0',
	"window_in": 0, "GPS": True, "channel_ranges": 'mseed_A',
	"DAS_data_path": './DATA2/DATA_dphi' , # overrides the default path for DAS data
	"mseed_output_path": './02_MSEED/daily_mseed' , # overrides the default output path for mseed files
	"mode": 'time_lapse' ,
	"end_time":'2024-08-16 00:00:00.0',
	"window_duration": 86400,
	'process_chain':[
		{"operation":'decimate_dfdas', "params":{"factors": [2]}},
		{"operation":'dfdas_to_mseed', "params":{"write": 'channels'}},
		]
	},

"S3 download": # downloads data from remote S3 storage
	{"start_time": "2023-10-29 19:09:25" ,
	"end_time": "2023-10-29 19:09:45" ,
	"mode": 's3_download' ,
	"DAS_data_path": './S3-DATA/', # overrides the default path for DAS data
	"s3_bucket": 'gc.3x2023', "endpoint_url": 'https://s3.gfz-potsdam.de/',"unsigned": True,} ,

"DECIMATE-MSEED-MSEED":  # saves individual channels as separate miniSEED files and a single file with all traces, will also create a stationXML file
	{"start_time": "2023-10-29 19:09:25" ,
	"end_time": "2023-10-29 19:09:45" ,
	"window_in": 0, "GPS": True, "channel_ranges": 'mseed_A',
	"DAS_data_path": '/tmp/S3-test/', "mseed_output_path": '/tmp/S3-test/',
	'process_chain':[
		{"operation":'dfdas_to_mseed', "params":{"write": 'channels'}},
		{"operation":'dfdas_to_mseed', "params":{"write": 'stream', "stationXML": True}},
		]
	} ,

"DELETE_RAW": # lists the raw files of the interval; process_events only does a dry run (nothing is deleted)
	{"start_time": "2023-10-29 00:00:00" ,
	"end_time": "2023-10-30 00:00:00" ,
	"mode": 'delete_data' ,
	"DAS_data_path": './S3-DATA/'} ,

"SUBSET": # if event data has already been saved with this name, it will load it and extract a subset of offsets
		  # if not, it will load the data according to the supplied channel ranges and then extract the subset
	{"start_time": "2026-04-13T00:00:00" ,
	"window_in": 0, "GPS": True, "channel_ranges": 'mseed_IRIS_ALL',
	"end_time":'2026-04-13 00:00:30.0',
	"window_duration": 30,
	'process_chain':[
		{"operation":'extract_channel_subset', "params":{"offset_range_key": "test"}},
		{"operation":'save_dfdas_file', "params":{}},  # the subset as HDF5 in events_path
		{"operation":'dfdas_to_csv', "params":{}},     # and as CSV in csv_out_path
		]
	},
}
