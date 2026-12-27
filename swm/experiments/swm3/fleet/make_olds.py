"""The mature recipients of the lineages (two per lineage), made once. python make_olds.py FAMILY"""
import sys

from prepare import olds

if __name__ == "__main__":
    for tag in ("old", "old b", "old dev"):
        print(tag, tuple(olds(sys.argv[1], 24, tag).shape), flush=True)
