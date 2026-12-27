# When peak and average feedback limits conflict in adaptive sampling

Replication data and code for the adaptive sampling study. The aggregate results and exact rational certificates are available here. You can check the bounds and regenerate all four figures offline. Replaying the measurement experiments also requires six archives from the UCI Machine Learning Repository.

## Where to find the results

| Result | Files |
| --- | --- |
| Inputs for Figures 1–4 | [Plot data](paper/figure_data.json) and [plotting code](paper/figures.py) |
| Peak limits, weighted losses, delay and unbiasedness | [Risk tables and certificates](redesign/ins/next/results/) and [boundary calculations](redesign/ins/results/boundary.csv) |
| Joint peak and average limits | [Frontier](redesign/ins/next/joint/frontier.csv), [risk certificates](redesign/ins/next/joint/certificates.json) and [conflict cases](redesign/ins/next/joint/conflict.json) |
| Seven measurement settings | [Summary files](redesign/ins/next/test/) and [paired block comparisons](redesign/ins/next/test/comparisons.csv) |
| Five streaming evaluations | [Four cities and SML2010](redesign/ins/next/stream/) |

## Verify the files

Work in a fresh, writable copy. Run the following command from its root before generating any outputs. It checks every entry in [SHA256SUMS.txt](SHA256SUMS.txt). The manifest excludes itself and the repository's Git settings and license.

```sh
sha256sum -c SHA256SUMS.txt
```

With Python 3.12, the following command also works in PowerShell and on systems without `sha256sum`.

```sh
python -c "import hashlib, pathlib, sys; P=pathlib.Path; bad=[f for h,f in (s.split('  ',1) for s in P('SHA256SUMS.txt').read_text().splitlines()) if hashlib.sha256(P(f).read_bytes()).hexdigest()!=h]; print('Mismatches',bad); sys.exit(bool(bad))"
```

## Rebuild the figures and check the bounds

Use a separate Python 3.12 environment. Matplotlib 3.9.2 was used for the figures. The numerical solvers and measurement analysis use the [pinned dependencies](redesign/ins/next/requirements.txt).

```sh
python -m pip install -r redesign/ins/next/requirements.txt matplotlib==3.9.2
mkdir paper/source
python paper/figures.py
python paper/audit/hull.py
python redesign/ins/next/audit/check_scaling.py
python redesign/ins/next/audit/check_weighted.py
python redesign/ins/next/audit/check_delay.py
python redesign/ins/next/audit/check_joint.py
python redesign/ins/next/audit/check_conflict.py
python redesign/ins/next/audit/check_joint_tree.py
python redesign/ins/next/audit/check_unbiased.py
python redesign/ins/next/audit/check_small.py
```

The plotting script writes four PDFs to `paper/source/`. Use `python paper/figures.py --refresh` to extract the plot inputs from the included tables before rendering. Some checks overwrite their own audit summaries, so keep an unchanged copy for comparison.

## Obtain the original measurements

Download each UCI archive without unpacking it and save it under the name below. Each linked catalog lists the authors, source URL, DOI, license label, byte count and SHA-256 digest. Follow the terms on the original data pages. The repository license covers the project code. The original measurements remain with UCI and are subject to their own terms.

| UCI dataset | Save as | Catalog |
| --- | --- | --- |
| [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) | `uci501.zip` | [Main](redesign/ins/next/sources.json) |
| [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) | `uci374.zip` | [Main](redesign/ins/next/sources.json) |
| [Air Quality](https://doi.org/10.24432/C59K5F) | `uci360.zip` | [Additional](redesign/ins/next/extra_sources.json) |
| [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54) | `uci235.zip` | [Additional](redesign/ins/next/extra_sources.json) |
| [PM2.5 Data of Five Chinese Cities](https://doi.org/10.24432/C52K58) | `uci394.zip` | [Streaming](redesign/ins/next/stream_sources.json) |
| [SML2010](https://doi.org/10.24432/C5RS3S) | `uci274.zip` | [Streaming](redesign/ins/next/stream_sources.json) |

- The [Air Quality record](https://archive.ics.uci.edu/dataset/360/air+quality) specifies research use only and requests citation of [De Vito et al. (2008)](https://doi.org/10.1016/j.snb.2007.09.060).
- The PM2.5 archive contains a RAR file. The supplied reader needs a RAR-capable `tar.exe` on `PATH`.
- SML2010 channels 15–17 measure facade illuminance in lux. Channel 18 is excluded.

## Replay the measurements

Pass the directory containing the six archives to the replay script.

```sh
python redesign/ins/next/replay_copy.py /path/to/archive-directory
```

The script checks the six archive digests and the [code and catalog hashes](redesign/ins/next/replay_code_sha256.json). It then uses a temporary directory to recompute the seven measurement settings, the paired comparisons and five streaming summaries. The numerical tolerance is `1e-8 * max(1, |a|, |b|)`. The comparison skips the byte hashes of generated NPZ files. Check for 13 compared summaries, zero differences and a successful exit code.

The replay uses the study implementation. Its temporary files, including individual predictions, are removed when the replay finishes. Only aggregate measurement results are distributed here.
