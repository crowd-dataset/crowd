"""The spelling with accents a new row gets for a town written in plain letters (add_video.accented_names)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import add_video  # noqa: E402


def names(locality, code, toponym, at=(45.0, 20.0), name=None):
    place = {'toponymName': toponym, 'name': name or toponym, 'countryCode': code, 'lat': '45.01', 'lng': '20.01'}
    return add_video.accented_names(locality, code, {'geonames': [place]}, *at)


def test_accents_found():
    assert names('Montreal', 'CA', 'Montréal', name='Montreal') == ['Montréal']
    assert names('Dong Ha', 'VN', 'Ðông Hà') == ['Đông Hà']  # GeoNames' Icelandic Ð
    assert names('Mihailesti', 'RO', 'Mihăileşti') == ['Mihăilești']  # its cedilla
    assert names('Saint-Benoit', 'RE', 'Saint-Benoît') == ['Saint-Benoît']


def test_nothing_added():
    assert names('Karachi', 'PK', 'Karāchi') == []  # a transliteration
    assert names('Leeds', 'GB', 'Leeds') == []
    assert names('Phu Tho', 'VN', 'Việt Trì') == []  # another town
    assert names('Montreal', 'CA', 'Montréal', at=(46.0, 20.0)) == []  # a namesake 110 km away
    assert names('Montréal', 'CA', 'Montréal') == []
    assert add_video.accented_names('Montreal', 'CA', None, 45.0, 20.0) == []
    assert add_video.accented_names('Montreal', 'CA', {'geonames': []}, None, None) == []
