# Beat the Slime Mould — population-weighted rail design

AI-generated original entry for Taskmarket TSK-SKT97R2S.

The solver constructs a peak backbone, adds resilience cycles and detour shortcuts, considers station-to-station and offset demand-corridor segments, and joins actual track intersections. It selects high marginal population coverage per unit of track, prunes redundant edges and trims leaf ends under coverage, connectivity and detour constraints; three deterministic search policies compete on finished network length. The coverage target depends smoothly on anonymous population size and concentration.

The program uses only the supplied anonymous population cells and peak coordinates, not city names, real railway data, internet access or stored city maps.

## Reproduce

Use the organizer's [official practice kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa), Python 3.12, and its pinned dependencies (NumPy 2.2.6, SciPy 1.15.3, NetworkX 3.4.2, Pillow 11.3.0).

Run the official scorer from its kit directory:

```sh
python score.py --run /path/to/entry.py --out out
```

The official practice result is **68.0**, with all five cities passing the three comparison requirements. Lower is better. The hidden finals have not been evaluated.

## Limits

The internal population-coverage target is an estimate, not a prediction of a city's actual railway. A city with exceptional existing service, or widely dispersed isolated centres, may require more track or defeat the thresholds. The design does not model terrain, real construction costs, demand flows or operational feasibility.
