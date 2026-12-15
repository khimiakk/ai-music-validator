# SunoCaps data

This project uses [SunoCaps on Kaggle](https://www.kaggle.com/datasets/miguelcivit/sunocaps)
([dataset DOI](https://doi.org/10.34740/kaggle/ds/4891165)). The release contains 256
Suno-generated tracks derived from 64 MusicCaps source examples. Each source has
two generations from a caption and two from an aspect list. SunoCaps supplies MP3s,
prompts, expert alignment comments and emotion labels.

## Local files

Download the original release using the [repository setup instructions](../README.md#setup).
Put the metadata in `data/raw/SunoCaps_dataset.csv` and the MP3s under
`data/raw/audio/`. The dashboard matches MP3 filenames to track IDs. The raw dataset
is downloaded separately. The pipeline regenerates local tables and audio features
under `data/processed/`.

## Evaluation scope

The project evaluates pretrained models zero-shot. The main category-level comparison
uses 183 tracks with expert comments. The track-level comparison also reports results
on all 256 tracks, treating a track with no expert comment as having no annotated
mismatch. For grouped evaluation, the four versions from each MusicCaps source stay
together. The repository contains project-created evaluation summaries and manual labels.
Expert comments were converted into structured mismatch records, and listening labels
were collected for selected tracks and requirements.

## License and attribution

The project proposal records the dataset license as
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Confirm the current
license for the specific dataset release on Kaggle before redistributing or reusing
its files. Under CC BY-SA 4.0, sharing and adaptation, including commercial use, are
permitted subject to attribution, a license link, an indication of changes, and
ShareAlike for shared adaptations. The license on the accompanying article applies to
the publication. Consult the dataset record for the terms on the downloadable material.

## Citation

Civit, M., Drai-Zerbib, V., Lizcano, D., & Escalona, M. J. (2024).
*SunoCaps: A novel dataset of text-prompt based AI-generated music with emotion
annotations*. Data in Brief, 55, 110743. [doi:10.1016/j.dib.2024.110743](https://doi.org/10.1016/j.dib.2024.110743).
