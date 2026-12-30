# Data provenance and reuse
Private candidate • 30 December 2026

Bogdan Marian Diaconu created the study-specific software and curated the derived dataset. Cite the project output and the underlying products separately. Source data retain their terms. No project license supersedes third-party rights.

## NASA LP DAAC
The [LP DAAC redistribution FAQ](https://forum.earthdata.nasa.gov/viewtopic.php?t=6891) permits reuse and redistribution and requests data citations. The companion includes the following processed inputs.

- 82 cropped [ECOSTRESS L2T LSTE version 2](https://doi.org/10.5067/ECOSTRESS/ECO_L2T_LSTE.002) arrays. The fields array contains five channels. The signature identifies the processing settings.
- 58 derived [HLS Sentinel-2 S30 version 2](https://doi.org/10.5067/HLS/HLSS30.002) arrays with metrics, coverage and processing signatures. Contains modified Copernicus Sentinel data (2022–2026) in the HLS-linked records.

## Terrain
The file inputs/04/rasters/static_DSM_and_slope.tif contains elevation and slope computed from Copernicus DEM GLO-30. It is governed separately by the [GLO-30 license, especially Article 6](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf). Retain these notices and require downstream recipients to retain the obligations when redistributing the original or modified terrain data.

[Source credit](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM)

> produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

Article 6 liability notice in Romanian

> Organizațiile însărcinate prin lege sau prin delegare cu programul Copernicus nu își asumă nicio răspundere pentru utilizarea în orice mod a Copernicus WorldDEM-30.

## Other upstream products
- Landsat Collection 2 Level 2 imagery courtesy of the U.S. Geological Survey. Processing includes masking, sampling and thermal contrasts.
- [Copernicus Sentinel data terms](https://cds.climate.copernicus.eu/licences/ec-sentinel). Contains modified Copernicus Sentinel data (2017–2026 study window for Sentinel-2 and 2018–2023 for Sentinel-1). The analysis includes QA screening and spatial aggregation. Microsoft Planetary Computer and Element 84 Earth Search provided catalog access.
- Historical weather data from [Open-Meteo](https://open-meteo.com/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study matched hourly reanalysis to overpasses and aggregated weather windows. Credit Copernicus Climate Change Service (C3S), ECMWF, [ERA5](https://doi.org/10.24381/cds.adbb2d47) and [ERA5-Land](https://doi.org/10.24381/cds.e2161bac). The investigators are responsible for the analysis.

No provider endorses this study. Redistribution of the terrain layer requires compliance with the linked Article 6, including passing those obligations to subsequent distributors.
