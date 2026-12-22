# SAR matching experiments

Reproducible Python code for six experiments on satellite image matching, airborne radar coverage and consistency under changes in viewing direction. The outputs describe image or grid agreement. They do not measure navigation accuracy or reconstruct a GNSS-denied trajectory.

## Results at a glance

| Experiment | Design | Main observation |
|---|---|---|
| 1 | Sentinel-1 VH queries against VV, 1,344 locations | Increasing the side from 32 to 64 pixels raised the fraction within two pixels from 48.6% to 78.6%. Coarse-to-fine search at 64 pixels yielded 75.7%. |
| 2 | Peak-gap selection at radius 5 with a gap of at least 0.05 | 873 of 887 retained matches were correct. The rule also discarded 183 correct matches. |
| 3 | Joint rotation and rescaling of VH, then a separate B8 against VV test | Transformed VH yielded 28.3% for ZNCC. On B8, mutual information yielded 35.8% and ZNCC yielded 25.1%. |
| 4 | Parameter selection on 1,280 queries from 80 separate validation tiles | Radius 10, threshold 0.04. Of the accepted matches, 959/1,002 agreed on the main split and 61/69 agreed in Bolivia. |
| 5 | Two MultiFly flights projected onto Sentinel-1 RTC using the recorded poses | Median coverage increased from 7.03% to 13.28% and from 7.52% to 14.84% after accumulating 25 frames. |
| 6 | Eight airborne SAR viewing directions over one site, projected onto a local plane | A reverse check reduced accepted cross-view matches outside nominal tolerance from 106 to 5. All 168 same-view controls remained within tolerance. No accepted cross-view match met tolerance. |

## Running the analysis

Use a clean working copy, Python 3.12 and curl. Run the commands from the repository root. They write generated files under this folder. Use a separate working copy for each run if you want to retain earlier output. Assertions are part of the checks, so leave Python optimizations disabled.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py satellite
~~~

The satellite run automatically retrieves the listed Sen1Floods11 tiles and byte ranges from WorldCover. The three split manifests and checksums pin the inputs. It also runs the supplementary pyramid, joint radius calibration and surface grouping analyses.

~~~sh
python -m pip install -r requirements-flight.txt
python reproduce.py multifly
~~~

The flight run uses curl and HTTP range requests against public MultiFly and Microsoft Planetary Computer assets. It processes two flights at 50 m. The directories scene_3_prior and scene_4 correspond to satellite acquisitions before the flights. The additional scene_3 pairing reuses the first flight with a later acquisition. Scripts verify the input segments and compare occupancy statistics and Spearman correlations. No personal access token is required by the scripts.

~~~sh
python reproduce.py air /path/to/SARMV3D-Imaging-2.0
python reproduce.py verify
~~~

Obtain the two archive volumes for [SARMV3D-Imaging-2.0 from Journal of Radars](https://www.radars.ac.cn/web/data/getData?newsColumnId=7d86a06c-140b-40f1-ac5d-6ef3d9fbac87&pageType=en) under the provider's conditions. Registration may be required. Place both parts together and extract the split archive. Supply the folder that contains SARData and LaserPointCloudData. No source imagery, point clouds, radar recordings or login details are included here. The final verification command requires all three runs and compares generated tables with the expected CSV summaries.

## Reading the outputs

- experiment.py, extend.py and analyse.py implement full-window normalized cross-correlation, eight-bin mutual information, geometric resampling, peak gaps, event-wise validation and uncertainty estimates. The tolerance is a Euclidean distance of two pixels on the common grid. Satellite grid distances are distinct from trajectory errors.
- calibrate.py and cover.py add a three-level search, calibration on distinct tiles and grouping by dominant land cover. The event regions overlap between the validation and main splits, while individual tiles do not. The transfer analysis is retrospective. WorldCover 2020 postdates the acquisitions from 2016 to 2019. Only five queries have predominantly built-up cover.
- run.py manages the MultiFly pairings. coverage_test.py uses the provided GNSS-RTK and inertial poses, so the measured grid occupancy and rank correlations cannot establish autonomous localization accuracy.
- height.py, air.py and check.py implement the local projection, relative image comparisons and numerical checks. The fields accepted and reciprocal refer to the peak-gap test alone and both tests combined. See [additional protocol in Ukrainian](PROTOCOL.md) for the geometry, shifts and sampling assumptions.
- Files prefixed with expected_ contain reference totals. The two peak-gap thresholds 0.03 and 0.05 for a fixed radius of 5 serve different purposes from the joint validation procedure. The latter maximizes retention subject to at least 95% agreement on the validation split. It tests three radii and 21 thresholds.
- In expected_air_totals.csv select series air, height 11. Rows with groups 45, 90, 135 and 180 correspond to the plot of accepted cross-view matches. Divide accepted and reciprocal by n. Repeated comparisons of the same seven areas are dependent. The two cross-view maxima within nominal tolerance failed the initial gap test. The reverse check was explored after inspecting baseline results.

## Data sources and attribution

- [Sen1Floods11 v1.1](https://github.com/cloudtostreet/Sen1Floods11) by Cloud to Street, [Bonafilia et al.](https://doi.org/10.1109/CVPRW50498.2020.00113). Input filenames and event dates refer to the published split lists and event metadata.
- [ESA WorldCover 10 m 2020 v100](https://doi.org/10.5281/zenodo.5571936) by Zanaga et al. © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium. Land-cover codes are regrouped and aggregated. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [MultiFly](https://huggingface.co/datasets/Fraunhofer-IVI-Ingolstadt/MultiFly) by Gross et al. Original flight data are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The analysis selects and aggregates radar detections using the recorded poses.
- [Sentinel-1 RTC](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc). Contains modified Copernicus Sentinel data (2026).
- Journal of Radars. [MV3DSAR system](https://doi.org/10.12000/JR22027) and [earlier dataset description](https://doi.org/10.12000/JR21112) by Qiu et al. Experiment 6 uses release 2.0, including the geometry described in the accompanying manual.
