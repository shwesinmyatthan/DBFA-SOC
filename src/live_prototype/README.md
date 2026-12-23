# Live Edge-to-SOC prototype

Security and scope note: all sockets bind to 127.0.0.1 (localhost only) with no
external authentication. This prototype is intended solely for controlled
defensive benchmarking on an isolated host.

The full two process live prototype requires downloading and extracting the
frozen CICIDS2017 31 file bundle from Zenodo (DOI 10.5281/zenodo.25412139).
Place the extracted `tier1_dbfa_edge` and `tier2_dbfa_soc` directories next to
these scripts, then run `python3 dbfa_soc_server.py` and
`python3 dbfa_edge_sensor.py --source replay --data-dir data`.

Replay features are supplied through `--data-dir`; no raw captures are shipped.
