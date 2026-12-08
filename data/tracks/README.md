# Circuit data

These files are unmodified copies of the circuit centerlines and side widths
from the Technical University of Munich's [racetrack database](https://github.com/TUMFTM/racetrack-database).
TUM smoothed the centerlines from [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright)
and estimated the side widths from satellite imagery.

| Circuit | Local file | Upstream file | Git blob SHA |
| --- | --- | --- | --- |
| Interlagos, São Paulo, Brazil | `sao_paulo.csv` | [SaoPaulo.csv](https://github.com/TUMFTM/racetrack-database/blob/master/tracks/SaoPaulo.csv) | `4abe7ed043f78a621279a3cceb5dfb2d196332dc` |
| Red Bull Ring, Spielberg, Austria | `spielberg.csv` | [Spielberg.csv](https://github.com/TUMFTM/racetrack-database/blob/master/tracks/Spielberg.csv) | `2142560d8be62ef4cb2c358d182f866a283f3529` |

The upstream [LGPL-3.0 license](LICENSE) and the [GPL-3.0 text](COPYING)
it incorporates are included here.

Coordinates and widths are in meters. The project uses the first row as its
start/finish reference and derives planar boundaries from the side widths.
The resulting geometry and lap distances are approximations.

## Minimum-curvature racing lines

The files in `racelines/` are unmodified XY paths from the same TUM database
and use the licenses above. The playback script fits a periodic spline to
each path and supplies a constant target speed.

| Local file | Upstream file | Git blob SHA |
| --- | --- | --- |
| `racelines/sao_paulo.csv` | [SaoPaulo.csv](https://github.com/TUMFTM/racetrack-database/blob/master/racelines/SaoPaulo.csv) | `01e129c29c031610ade27bb7c4c227d800f42d4c` |
| `racelines/spielberg.csv` | [Spielberg.csv](https://github.com/TUMFTM/racetrack-database/blob/master/racelines/Spielberg.csv) | `7f8a6fe720a02cb170d514b3e7fd5abab29184b0` |
