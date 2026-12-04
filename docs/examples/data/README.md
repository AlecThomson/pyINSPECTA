# Example data

Public Murriyang (Parkes) UWL observations from PEGASUS (project P1123) on
3 January 2024, from the [Australia Telescope Online Archive](https://atoa.atnf.csiro.au) (ATOA).

| File | Source |
|---|---|
| `uwl_240103_084042.hdf` | PKS 0407-658 cross scan, first arm |
| `uwl_240103_084334.hdf` | PKS 0407-658 cross scan, second arm |
| `uwl_240103_084632.hdf` | Off-source pointing with the noise diode on |
| `uwl_240103_094343.hdf` | Science target scan |

To keep them small, only bands `band_001` (832-960 MHz) and `band_005`
(1344-1472 MHz) are kept and averaged to 2 MHz channels, with the original
`.join.hdf` files reduced like this:

```python
from dataclasses import replace

from sdhdf import SDHDF

obs = SDHDF.from_file("uwl_240103_094343.join.hdf")
beams = [
    replace(b, subbands=[s for s in b.subbands if s.label in ("band_001", "band_005")])
    for b in obs.beams
]
replace(obs, beams=beams).average(frequency=4, time=2).write("uwl_240103_094343.hdf")
```

The science target scan is averaged over 2 integrations and the off-source pointing
over 8. The scans are not averaged in time.

`calibrators.toml` holds the most recent ATCA calibrator database model of
PKS 0407-658.
