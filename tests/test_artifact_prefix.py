import pytest

from imagined_future.artifact_verification import scoped_remote_files, validate_repository_prefix


def test_campaign_namespace_cannot_reuse_a_neighboring_or_old_file():
    files = {'manifest.json': 1, 'campaign/manifest.json': 2, 'campaign-old/manifest.json': 3,
             'campaign/episodes/a.tar': 4}
    assert scoped_remote_files(files, 'campaign') == {'manifest.json': 2, 'episodes/a.tar': 4}
    assert scoped_remote_files(files, '') == files


@pytest.mark.parametrize('prefix', ['/campaign', '../campaign', 'a/../b', 'a//b', 'a/', './a', 'a\\b'])
def test_unsafe_or_ambiguous_repository_prefixes_are_rejected(prefix):
    with pytest.raises(ValueError):
        validate_repository_prefix(prefix)
