# Data

## Source

- Official page: https://iplab.dmi.unict.it/MECCANO/ (the HyperAI listing cited in the proposal mirrors the same files)
- RGB videos: `https://iplab.dmi.unict.it/sharing/MECCANO/MECCANO_RGB_Videos.zip` (one zip, 11,920,575,383 bytes, DEFLATE members, HTTP range requests supported)
- Action annotations: `https://iplab.dmi.unict.it/sharing/MECCANO/MECCANO_action_annotations.zip` (64,921 bytes)
- Download: `scripts/download_meccano.py` (see the README). It records what it fetched in `data/download_manifest.json`.

## What we use

| Used | Not used |
|---|---|
| RGB videos (1920×1080, 12 fps), action temporal annotations (61 classes) | gaze, depth, active-object / hand / next-active-object boxes, verb-only annotations |

## Terms

Checked 2026-11-21: the official page, the annotation README and the authors' GitHub repository state no explicit licence; the page asks users to cite the paper. We download from the official server, keep all dataset files out of git (`data/` is ignored), share only code, derived numbers and figures, and cite:

> F. Ragusa, A. Furnari, G. M. Farinella. MECCANO: A multimodal egocentric dataset for humans behavior understanding in the industrial-like domain. *Computer Vision and Image Understanding*, 2023. doi:10.1016/j.cviu.2023.103764

## Annotation format

`MECCANO_{train,val,test}_actions.csv`: `video_id, action_id, action_name, start_frame, end_frame`. Frames are 1-indexed JPEG names at 12 fps (`00001.jpg` = first decoded frame). One video = one participant.

## Videos (sizes and CRC-32 from the official zip)

| Video | Split | Bytes | CRC-32 |
|---|---|---|---|
| 0001 | train | 527,041,467 | `2cdef01f` |
| 0002 | train | 867,123,258 | `c1aeff95` |
| 0003 | train | 874,023,471 | `3b44770d` |
| 0004 | train | 588,493,879 | `be995cfe` |
| 0005 | train | 332,605,729 | `9abe03cd` |
| 0006 | train | 321,133,865 | `497da832` |
| 0007 | val | 670,024,724 | `b55901b4` |
| 0008 | test | 329,925,880 | `bda06861` |
| 0009 | test | 295,391,308 | `cd3f4e77` |
| 0010 | test | 608,993,093 | `9e5ed8f0` |
| 0011 | test | 580,614,956 | `92a849b7` |
| 0012 | test | 484,229,387 | `1e72d5b2` |
| 0013 | train | 472,259,465 | `b226a965` |
| 0014 | train | 492,627,296 | `edd387d3` |
| 0015 | train | 536,078,656 | `87019567` |
| 0016 | train | 770,911,365 | `cc2ec799` |
| 0017 | val | 660,195,154 | `98367461` |
| 0018 | train | 1,106,646,501 | `b8018ced` |
| 0019 | test | 573,836,546 | `6915fd6a` |
| 0020 | test | 828,572,844 | `4b0a3db7` |
