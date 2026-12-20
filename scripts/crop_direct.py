"""Copies of direct exposures with every row outside [ylo, yhi) flagged
DO_NOT_USE, for the cropped-catalogue test of the padded frame (issue #15).

    python scripts/crop_direct.py 400 2988 data_crop/imaging data/L2/imaging/*_cal.asdf

Put the grism exposures (or links to them) beside the cropped copies, then
compare

    grism_extract.py detect -i data_crop -o out_crop --pad none
    grism_extract.py detect -i data_crop -o out_ctx --context data/L2/imaging

(and the later steps) with a run on the uncropped data, in rows ylo..yhi.
"""
import argparse
import os

import asdf
import numpy as np
from roman_datamodels.dqflags import pixel as DQ


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("ylo", type=int)
    ap.add_argument("yhi", type=int)
    ap.add_argument("outdir")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for f in a.files:
        with asdf.open(f) as af:
            dq = np.array(af.tree["roman"]["dq"])
            dq[:a.ylo] |= np.uint32(DQ.DO_NOT_USE)
            dq[a.yhi:] |= np.uint32(DQ.DO_NOT_USE)
            af.tree["roman"]["dq"] = dq
            af.write_to(os.path.join(a.outdir, os.path.basename(f)))
        print("cropped", os.path.basename(f))


if __name__ == "__main__":
    main()
