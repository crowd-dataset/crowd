"""A push from the review hub names the reviewer who pushed as co-author, and Pavlo's account stays the author (the
credits read it)."""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import review_hub  # noqa: E402
from utils.analytics import contributors  # noqa: E402


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A checkout with its own bare origin, in place of the mapping's."""
    for k, v in {'GIT_AUTHOR_NAME': 'Pavlo', 'GIT_AUTHOR_EMAIL': 'p@example.org', 'GIT_COMMITTER_NAME': 'Pavlo',
                 'GIT_COMMITTER_EMAIL': 'p@example.org'}.items():
        monkeypatch.setenv(k, v)
    here = tmp_path / 'here'

    def git(*args):
        return subprocess.run(['git', *args], cwd=here, check=True, capture_output=True, text=True).stdout.strip()

    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'main', str(tmp_path / 'origin.git')], check=True)
    subprocess.run(['git', 'init', '-q', '-b', 'main', str(here)], check=True)
    (here / 'notes.txt').write_text('old\n')
    git('remote', 'add', 'origin', str(tmp_path / 'origin.git'))
    git('add', 'notes.txt')
    git('commit', '-q', '-m', 'first')
    git('push', '-q', 'origin', 'main')
    git('fetch', '-q', 'origin')
    monkeypatch.setattr(review_hub.add_video, 'FILE_PATH', str(here / 'mapping.csv'))
    (here / 'notes.txt').write_text('new\n')
    return git


def pushed(git, commit):
    git('fetch', '-q', 'origin')
    assert git('rev-parse', 'origin/main') == commit
    return git('log', '-1', '--format=%an', commit), git('log', '-1', '--format=%(trailers:key=Co-authored-by)', commit)


@pytest.mark.parametrize('cookie, named', [('Shadab', True), ('Olena', False), ('Nobody', False), (None, False)])
def test_push_from_the_hub(checkout, cookie, named):
    headers = {'Cookie': f'reviewer={cookie}'} if cookie else {}
    with review_hub.app.test_request_context('/push_mapping', method='POST', headers=headers):
        commit = review_hub.commit_to_github(['notes.txt'], 'Update\n\n- a channel: 1 added')
    author, trailer = pushed(checkout, commit)
    assert author == 'Pavlo'
    assert trailer == (f"Co-authored-by: {contributors.CO_AUTHORS['Shadab']}" if named else '')


def test_push_by_a_job(checkout):
    assert pushed(checkout, review_hub.commit_to_github(['notes.txt'], 'Update')) == ('Pavlo', '')
