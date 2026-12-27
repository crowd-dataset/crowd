"""Populations in the mapping are whole people, also after an update from the World Bank."""
import pandas as pd
import pytest

helper_script = pytest.importorskip("helper_script")


def test_new_population_is_whole_people():
    df = pd.DataFrame({"iso3": ["NLD", "XKX", "ATA"], "population_country": [1, 1_527_324, None]})
    new = helper_script.Youtube_Helper._new_population(df, {"NLD": 17_994_237.0})
    assert new.dtype == "Int64"
    assert new[0] == 17_994_237  # people, not thousands
    assert new[1] == 1_527_324  # not in the World Bank's answer: kept
    assert df.assign(population_country=new).to_csv(index=False).split()[1:] == ["NLD,17994237", "XKX,1527324", "ATA,"]
