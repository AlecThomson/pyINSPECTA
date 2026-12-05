# Test files

Real Murriyang (Parkes) UWL observations from the
[Australia Telescope Online Archive](https://atoa.atnf.csiro.au) (ATOA), all
public (not restricted in ATOA, and past the 18-month proprietary period).

| File | ATOA source file | Project | Observed |
|---|---|---|---|
| `sdhdf_v1.9.3.hdf` | `uwl_210407_184904.hdf` | P1117 | 2021-04-07 |
| `sdhdf_v2.0.hdf` | `uwl_210407_184311_0.hdf` | P1117 | 2021-04-07 |
| `sdhdf_v2.1.hdf` | `uwl_210926_184523.hdf` | P1117 | 2021-09-26 |
| `sdhdf_v2.2.hdf` | `uwl_211014_092125.hdf` | P1117 | 2021-10-14 |
| `sdhdf_v3.0.hdf` | `uwl_220511_081646.hdf` | P960 | 2022-05-11 |
| `sdhdf_v4.0.hdf` | `uwl_230104_001649.hdf`, converted to SDHDF 4.0 | P456 | 2023-01-04 |
| `uwl_230407_091401.join.hdf` | the same name | P1123 (PEGASUS) | 2023-04-07 |
| `uwl_230407_091401.zoom.hdf` | the same name | P1123 (PEGASUS) | 2023-04-07 |
| `uwl_250104_134956.join.hdf` | the same name | P1123 (PEGASUS) | 2025-01-04 |

The PEGASUS files are SDHDF 3.0 as processed by the C INSPECTA tools (the
`.join` files are flagged and averaged in frequency). They are cut down with
their layout unchanged: two bands each (one for the zoom file), 32 channels
from the middle of each band with the calibrator channels covering them, and
the first two calibrator integrations with the astronomy integrations within
them. The last history row of each file records the cut. In the 2023 `.join`
file, `band_006` is the 0.49 kHz zoom band, the same channels as `band_000` of
the zoom file.
