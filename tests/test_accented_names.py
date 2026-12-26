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


def test_other_names_in_latin_letters_only():
    """Samyang got its Korean spelling as another name (jRBjhOzxo-0; user, 2026-12-26: only names in Latin letters)."""
    assert add_video.plain_names('Samyang', ['\uc0bc\uc591\ub3d9', 'Samyang-dong']) == [
        'Samyang-dong', 'Samyang dong']
    assert add_video.plain_names('Tafraoute', ['Tafraoute \u062a\u0627\u0641\u0631\u0627\u0648\u062a']) == []
    assert add_video.plain_names('Munich', [
        'M\u00fcnchen', '\u041c\u044e\u043d\u0445\u0435\u043d']) == ['M\u00fcnchen']
    assert add_video.plain_names('Hawaii Kai', ['Hawai\u02bbi Kai']) == ['Hawai\u02bbi Kai']


def test_other_names_without_the_locality_itself():
    """A name is not in both cells (user, 2026-12-26); other spellings and an empty field stay."""
    assert add_video.aka_without_name('[Khiva,Xiva, Xiva]', 'Khiva') == '[Xiva]'
    assert add_video.aka_without_name('[Khiva]', 'Khiva') == '[]'
    for cell in ('[Montréal]', '[]', '', None):
        assert add_video.aka_without_name(cell, 'Montreal') == cell
