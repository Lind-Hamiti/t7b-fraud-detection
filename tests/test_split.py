import pytest

from fraud.config import load_config
from fraud.dataset import check_split


@pytest.mark.parametrize("cfg_file", ["config/paysim.yaml", "config/paysim_sample.yaml", "config/synthetic.yaml"])
def test_configured_splits_are_valid(cfg_file):
    check_split(load_config(cfg_file))   # ordered, disjoint, gap >= max label delay


def test_gap_shorter_than_label_delay_is_rejected():
    cfg = load_config("config/paysim.yaml")
    cfg["split"]["val_days"] = [11, 15]          # gap of 1 day < 3 days of label delay
    with pytest.raises(ValueError):
        check_split(cfg)


def test_overlapping_split_is_rejected():
    cfg = load_config("config/paysim.yaml")
    cfg["split"]["test_days"] = [14, 17]
    with pytest.raises(ValueError):
        check_split(cfg)
