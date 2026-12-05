# Example data

Public Murriyang (Parkes) UWL observations from PEGASUS (project P1123) on
3 January 2024, from the [Australia Telescope Online Archive](https://atoa.atnf.csiro.au) (ATOA).

| File | Source |
|---|---|
| `uwl_240103_084042.hdf` | PKS 0407-658 cross scan, first arm |
| `uwl_240103_084334.hdf` | PKS 0407-658 cross scan, second arm |
| `uwl_240103_084632.hdf` | Off-source pointing with the noise diode on |
| `uwl_240103_085444.hdf` | PKS 0043-424 cross scan, first arm |
| `uwl_240103_085749.hdf` | PKS 0043-424 cross scan, second arm |
| `uwl_240103_094343.hdf` | Science target scan |

The files keep all seven bands in the archive files (704-1472 MHz and
1600-1728 MHz; there is no 1472-1600 MHz band). To keep them small they are averaged to
4 MHz channels. The science target scan was first flagged with AOFlagger
(`pip install sdhdf[aoflagger]`) at native resolution:

```python
from sdhdf import SDHDF

obs = SDHDF.from_file("uwl_240103_094343.join.hdf")
obs.flag_aoflagger().average(frequency=8, time=2).write("uwl_240103_094343.hdf")
```

The other files are only averaged. The science target scan is averaged over 2
integrations and the off-source pointing over 8. The calibrator scans are not
averaged in time.

Averaging first has costs: the XY delays (21 and -14 ns in the two lowest bands)
lose up to about 1% of the cross-hand signal across 4 MHz channels, and 4 MHz
channels are too coarse for the flaggers. Process native-resolution data
before averaging.

`calibrators.toml` holds the most recent ATCA calibrator database model and
position of PKS 0407-658, and the SPICE-RACS polarisation of PKS 0043-424 corrected to
local north and summed over the Parkes beam. SPICE-RACS gives peak-pixel
polarisation and its lobe components are several ASKAP beams across, so the
model's 15% fraction is an upper bound (Parkes measures about 9.5%). Its angle
is what calibrates. `spice_racs_model.py` makes this entry: it needs internet
access for VizieR and Sesame, and measures the beam from the PKS 0407-658 scan.

`ionex/` holds the UQRG IONEX maps for 3 and 4 January 2024 used by spinifex for
the ionospheric rotation measure.
