"""A push from the review hub by another reviewer than Pavlo is that reviewer's commit alone, and the credits of its
videos do not follow its author."""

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
    """(author, committer, owner by the credits, message) of the commit, once it is on origin's main."""
    git('fetch', '-q', 'origin')
    assert git('rev-parse', 'origin/main') == commit
    return (git('log', '-1', '--format=%an <%ae>', commit), git('log', '-1', '--format=%cn <%ce>', commit),
            contributors.account_owner(git('log', '-1', f'--format={contributors.AUTHOR}', commit)),
            git('log', '-1', '--format=%B', commit))


PAVLO = 'Pavlo <p@example.org>'
SHADAB = '{} <{}>'.format(*contributors.HUB_AUTHORS['Shadab'])


@pytest.mark.parametrize('cookie, person', [('Shadab', SHADAB), ('Olena', PAVLO), ('Nobody', PAVLO), (None, PAVLO)])
def test_push_from_the_hub(checkout, cookie, person):
    headers = {'Cookie': f'reviewer={cookie}'} if cookie else {}
    with review_hub.app.test_request_context('/push_mapping', method='POST', headers=headers):
        commit = review_hub.commit_to_github(['notes.txt'], 'Update\n\n- a channel: 1 added')
    author, committer, owner, message = pushed(checkout, commit)
    assert (author, committer, owner) == (person, person, 'Pavlo')
    assert 'Pavlo' not in message and (contributors.HUB_TRAILER in message) == (person == SHADAB)


def test_push_by_a_job(checkout):
    assert pushed(checkout, review_hub.commit_to_github(['notes.txt'], 'Update')) == (PAVLO, PAVLO, 'Pavlo', 'Update')


def test_own_commit_still_credits_its_author(checkout):
    checkout('commit', '-q', '-am', 'by hand', '--author', SHADAB)
    assert contributors.account_owner(checkout('log', '-1', f'--format={contributors.AUTHOR}')) == 'Shadab'
