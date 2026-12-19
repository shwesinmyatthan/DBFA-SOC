# Live Edge-to-SOC prototype

Run the sensor and server in separate terminals with `python3 dbfa_soc_server.py`
and `python3 dbfa_edge_sensor.py --source replay --data-dir data`. Supply replay
features through `--data-dir`; no raw captures are distributed.
