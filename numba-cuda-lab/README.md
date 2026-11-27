
## Occupancy


## RootLine

```bash
ncu --section SpeedOfLight_RooflineChart -o multi_point_report python multi_point_roofline.py
```

```bash
ncu --section SpeedOfLight_RooflineChart -o multi_point_report_v2 python multi_point_roofline_v2.py
```


## AOS和SOA

```bash
NUMBA_CUDA_DEBUGINFO=1 NUMBA_OPT=0 uv run ncu --set full -o aos -f python aos.py
```

```bash
NUMBA_CUDA_DEBUGINFO=1 NUMBA_OPT=0 uv run ncu --set full -o soa -f python soa.py
```

## CUDA Stream

```bash
nsys profile -o ip_stream python image_processing_streaming_v2.py --num_images 20
```